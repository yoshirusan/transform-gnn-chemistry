import numpy as np, pandas as pd
from pymatgen.core import Composition, Element
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

TARGET = "average_voltage"      # try "capacity_grav" too
N_REPEATS, N_FOLDS = 10, 5

df = pd.read_csv("clean_data/na_electrodes_clean.csv").dropna(subset=[TARGET]).reset_index(drop=True)
print(f"{len(df)} electrodes | {df.framework.nunique()} frameworks | {df.chemsys.nunique()} chemical systems")

# ---------- composition features (framework only; no computed stability or voltage info) ----------
PROPS = ["X", "atomic_radius", "Z", "row", "group", "atomic_mass"]
elems = sorted({el.symbol for f in df.framework for el in Composition(f).elements})

def featurize(formula):
    fr = Composition(formula).fractional_composition
    frac = [fr[Element(e)] if Element(e) in fr else 0.0 for e in elems]
    stats = []
    for p in PROPS:
        vals = np.array([float(getattr(el, p) or 0) for el in fr.elements])
        w = np.array([fr[el] for el in fr.elements])
        stats += [float((w * vals).sum()), float(vals.max() - vals.min())]
    return frac + stats + [len(fr.elements)]

X = np.array([featurize(f) for f in df.framework])
y = df[TARGET].values

MODELS = {
    "Predict mean":    lambda: DummyRegressor(strategy="mean"),
    "Ridge":           lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "Random forest":   lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1),
    "Gradient boost":  lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0),
}

def grouped_folds(groups, seed):
    """Shuffled group k-fold: every chemical system lands entirely in one fold."""
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    fold_of = {g: i % N_FOLDS for i, g in enumerate(uniq)}
    ids = np.array([fold_of[g] for g in groups])
    return [(np.where(ids != k)[0], np.where(ids == k)[0]) for k in range(N_FOLDS)]

# ---------- 1) repeated grouped CV (groups = chemical system) ----------
print(f"\n=== Repeated grouped CV on '{TARGET}' ({N_REPEATS} x {N_FOLDS}-fold, grouped by chemsys) ===")
oof_store = {}
for name, make in MODELS.items():
    maes, r2s, oof_all = [], [], np.zeros((N_REPEATS, len(y)))
    for r in range(N_REPEATS):
        pred = np.zeros_like(y)
        for tr, te in grouped_folds(df.chemsys.values, seed=r):
            pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
        maes.append(mean_absolute_error(y, pred)); r2s.append(r2_score(y, pred)); oof_all[r] = pred
    oof_store[name] = oof_all.mean(axis=0)
    print(f"{name:15s} MAE {np.mean(maes):.3f} +/- {np.std(maes):.3f}   R2 {np.mean(r2s):.3f} +/- {np.std(r2s):.3f}")

# ---------- 2) leave-one-family-out (harder: new anion family) ----------
print("\n=== Leave-one-family-out (train on other families, test on the held-out one) ===")
print(f"{'family':18s}{'n':>5s}{'mean-baseline MAE':>20s}{'GBM MAE':>10s}")
for fam in df.family.value_counts().index:
    te = np.where(df.family == fam)[0]; tr = np.where(df.family != fam)[0]
    if len(te) < 8 or len(tr) < 30:
        continue
    base = mean_absolute_error(y[te], DummyRegressor().fit(X[tr], y[tr]).predict(X[te]))
    gbm = mean_absolute_error(y[te], MODELS["Gradient boost"]().fit(X[tr], y[tr]).predict(X[te]))
    print(f"{fam:18s}{len(te):5d}{base:20.3f}{gbm:10.3f}")

# ---------- 3) save out-of-fold predictions and the worst misses ----------
out = df[["battery_formula", "framework", "chemsys", "family", TARGET]].copy()
for name, p in oof_store.items():
    out[name] = p
out["abs_err_GBM"] = (out["Gradient boost"] - out[TARGET]).abs()
out.to_csv("clean_data/baseline_predictions.csv", index=False)
print("\nWorst 8 misses (Gradient boost):")
print(out.sort_values("abs_err_GBM", ascending=False)
        [["battery_formula", TARGET, "Gradient boost", "abs_err_GBM"]].head(8).round(2).to_string(index=False))
print("\nSaved clean_data/baseline_predictions.csv")
