"""Final one-shot locked-test evaluation.  Retrains the best dev pipeline on the
full dev 80% and evaluates ONCE on the held-out 57-row test set.  Also scores a
composition-only baseline (GBM on set A) for reference.  Reports bootstrap 95%
CIs and per-family MAE.  Writes cache/final_test_predictions.csv.

This is the ONLY place the locked test split is touched."""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from evaluate import load_electrodes, locked_split, TARGET
from features_lib import cached, comp_features, oxi_features, struct_features, rich_features, chgnet_energy_features

sys.path.insert(0, os.path.join(ROOT, "experiments"))
from importlib import import_module
best_mod = import_module("009_ensemble")   # historical model factory

df, docs = load_electrodes()
A, _ = cached("A_comp", lambda: comp_features(df))
B, _ = cached("B_oxi", lambda: oxi_features(docs))
C, _ = cached("C_struct", lambda: struct_features(docs))
R, _ = cached("R_rich", lambda: rich_features(docs, df))
V, _ = cached("V_phys", lambda: chgnet_energy_features(docs))
X = np.hstack([A, B, C, R, V])

lock = locked_split(df)
dev = df[~lock].reset_index(drop=True)
test = df[lock].reset_index(drop=True)
Xtr, ytr = X[~lock], dev[TARGET].values.astype(float)
Xte, yte = X[lock], test[TARGET].values.astype(float)
print(f"dev {len(dev)} | locked test {len(test)} rows, {test.chemsys.nunique()} chemsys")


def bootstrap_mae(err, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.abs(err)
    bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def report(name, factory):
    model = factory(Xtr, ytr)
    p = model.predict(Xte)
    mae = mean_absolute_error(yte, p)
    r2 = r2_score(yte, p)
    lo, hi = bootstrap_mae(p - yte)
    fam = {}
    for f in sorted(test.family.unique()):
        m = test.family.values == f
        if m.sum() >= 3:
            fam[f] = (int(m.sum()), round(float(mean_absolute_error(yte[m], p[m])), 3))
    print(f"\n[{name}] test MAE {mae:.4f} V  95% CI [{lo:.3f}, {hi:.3f}]  R2 {r2:.3f}")
    print("  per-family:", fam)
    return p, mae, r2, (lo, hi), fam


# best model (009 ensemble) and composition baseline (GBM on A)
p_best, mae_b, r2_b, ci_b, fam_b = report("BEST 009_abcrv_vote", best_mod.make_model)

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor


def comp_baseline(Xt, yt):
    return make_pipeline(SimpleImputer(strategy="median"),
                         GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                   learning_rate=0.05, subsample=0.8,
                                                   random_state=0)).fit(Xt, yt)


# baseline uses only set A
Xb_tr, Xb_te = A[~lock], A[lock]
m = comp_baseline(Xb_tr, ytr)
pb = m.predict(Xb_te)
mae_base = mean_absolute_error(yte, pb)
lo_b, hi_b = bootstrap_mae(pb - yte)
print(f"\n[baseline GBM-A] test MAE {mae_base:.4f} V  95% CI [{lo_b:.3f}, {hi_b:.3f}]  R2 {r2_score(yte, pb):.3f}")
print(f"\nBEST improvement over composition baseline: {mae_base - mae_b:+.4f} V")

out = test[["battery_formula", "chemsys", "family", TARGET]].copy()
out["pred_best"] = p_best
out["pred_baseline"] = pb
out["abs_err_best"] = np.abs(p_best - yte)
out["abs_err_base"] = np.abs(pb - yte)
out.to_csv(os.path.join(ROOT, "cache/final_test_predictions.csv"), index=False)
summary = dict(best="009_abcrv_vote", n_test=len(test),
               best_mae=float(mae_b), best_ci=[float(ci_b[0]), float(ci_b[1])], best_r2=float(r2_b),
               baseline_mae=float(mae_base), baseline_ci=[float(lo_b), float(hi_b)],
               per_family={k: v for k, v in fam_b.items()})
json.dump(summary, open(os.path.join(ROOT, "cache/final_test_summary.json"), "w"), indent=2)
print("\nwrote cache/final_test_predictions.csv and cache/final_test_summary.json")
