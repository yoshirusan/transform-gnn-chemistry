import json, warnings
import numpy as np, pandas as pd
from pymatgen.core import Composition, Element, Structure
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score
warnings.filterwarnings("ignore")

TARGET = "average_voltage"
N_REPEATS, N_FOLDS = 10, 5
TMSET = {"Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Mo","Nb","W","Zr","Ru","Rh","Ir","Re"}
ANIONS = {"O","S","Se","F","Cl","Br","N","P"}

df = pd.read_csv("clean_data/na_electrodes_clean.csv").reset_index(drop=True)
docs = json.load(open("clean_data/na_electrodes_clean.json"))
assert len(docs) == len(df), "csv/json length mismatch: rerun make_clean_data.py"
for d, bf, v in zip(docs, df.battery_formula, df[TARGET]):
    assert d["battery_formula"] == bf and abs(d["average_voltage"] - v) < 1e-6, "csv/json order mismatch"
y = df[TARGET].values
print(f"{len(df)} electrodes | {df.chemsys.nunique()} chemical systems")

# ---------------- Set A: composition features (same as before) ----------------
PROPS = ["X", "atomic_radius", "Z", "row", "group", "atomic_mass"]
elems = sorted({el.symbol for f in df.framework for el in Composition(f).elements})
def comp_feats(formula):
    fr = Composition(formula).fractional_composition
    frac = [fr[Element(e)] if Element(e) in fr else 0.0 for e in elems]
    stats = []
    for p in PROPS:
        vals = np.array([float(getattr(el, p) or 0) for el in fr.elements])
        w = np.array([fr[el] for el in fr.elements])
        stats += [float((w * vals).sum()), float(vals.max() - vals.min())]
    return frac + stats + [len(fr.elements)]
A_names = [f"frac_{e}" for e in elems] + [f"{p}_{k}" for p in PROPS for k in ("mean", "range")] + ["n_elements"]
A = np.array([comp_feats(f) for f in df.framework])

# ---------------- Set B: oxidation-state features ----------------
_cache = {}
def guess(formula):
    if formula not in _cache:
        try:
            g = Composition(formula).oxi_state_guesses(max_sites=-1)
            _cache[formula] = dict(g[0]) if g else None
        except Exception:
            _cache[formula] = None
    return _cache[formula]

def tm_stats(formula):
    g = guess(formula)
    if g is None: return [np.nan] * 4
    comp = Composition(formula)
    tms = [el for el in comp.elements if el.symbol in TMSET and el.symbol in g]
    if not tms: return [np.nan] * 4
    w = np.array([comp[el] for el in tms], float)
    ox = np.array([g[el.symbol] for el in tms], float)
    d = np.array([float(el.group) - o for el, o in zip(tms, ox)])   # approx. d-electron count
    return [float((w * ox).sum() / w.sum()), ox.max(), ox.min(), float((w * d).sum() / w.sum())]

B_names = [f"{s}_{n}" for s in ("chg", "dis") for n in ("tm_ox_mean", "tm_ox_max", "tm_ox_min", "tm_d_mean")] \
          + ["d_tm_ox_mean", "d_tm_d_mean"]
rows = []
for d in docs:
    c, s = tm_stats(d["formula_charge"]), tm_stats(d["formula_discharge"])
    rows.append(c + s + [s[0] - c[0], s[3] - c[3]])
B = np.array(rows, float)
print(f"oxidation states guessed for {np.mean(~np.isnan(B[:, 0])) * 100:.0f}% of charged formulas")

# ---------------- Set C: structure features from host_structure ----------------
def struct_feats(sd):
    try:
        s = Structure.from_dict(sd)
        n = len(s)
        pf = sum(4 / 3 * np.pi * float(site.specie.atomic_radius or 0) ** 3 for site in s) / s.volume
        cn, bl = [], []
        for site in s:
            if site.specie.symbol in TMSET:
                nb = [x for x in s.get_neighbors(site, 3.2) if x.specie.symbol in ANIONS]
                if nb:
                    dmin = min(x.nn_distance for x in nb)
                    shell = [x.nn_distance for x in nb if x.nn_distance <= dmin * 1.25]
                    cn.append(len(shell)); bl.append(np.mean(shell))
        return [s.volume / n, s.density, n, pf,
                np.mean(cn) if cn else np.nan, np.std(cn) if cn else np.nan,
                np.mean(bl) if bl else np.nan, np.min(bl) if bl else np.nan]
    except Exception:
        return [np.nan] * 8
C_names = ["vol_per_atom", "density", "n_sites", "packing_frac", "tm_cn_mean", "tm_cn_std", "tm_bond_mean", "tm_bond_min"]
print("computing structure features ...")
C = np.array([struct_feats(d["host_structure"]) for d in docs], float)
print(f"structure features OK for {np.mean(~np.isnan(C[:, 0])) * 100:.0f}% of rows")

FEATURES = {
    "A composition":        (np.hstack([A]),          A_names),
    "B +oxidation":         (np.hstack([A, B]),       A_names + B_names),
    "C +structure":         (np.hstack([A, C]),       A_names + C_names),
    "D +oxidation+struct":  (np.hstack([A, B, C]),    A_names + B_names + C_names),
}
pd.DataFrame(FEATURES["D +oxidation+struct"][0], columns=FEATURES["D +oxidation+struct"][1]).assign(
    battery_formula=df.battery_formula, chemsys=df.chemsys, family=df.family, **{TARGET: y}
).to_csv("clean_data/features.csv", index=False)

# ---------------- evaluation (identical folds/seeds to baseline_clean.py) ----------------
MODELS = {
    "Predict mean":   lambda: DummyRegressor(strategy="mean"),
    "Random forest":  lambda: make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)),
    "Gradient boost": lambda: make_pipeline(SimpleImputer(strategy="median"),
                          GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)),
}
def grouped_folds(groups, seed):
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    fold_of = {g: i % N_FOLDS for i, g in enumerate(uniq)}
    ids = np.array([fold_of[g] for g in groups])
    return [(np.where(ids != k)[0], np.where(ids == k)[0]) for k in range(N_FOLDS)]

folds = [grouped_folds(df.chemsys.values, seed=r) for r in range(N_REPEATS)]
print(f"\n=== Repeated grouped CV on '{TARGET}' ({N_REPEATS} x {N_FOLDS}-fold, grouped by chemsys) ===")
res, oof = {}, {}
for fname, (X, _) in FEATURES.items():
    for mname, make in MODELS.items():
        if mname == "Predict mean" and fname != "A composition":
            continue
        maes, r2s, store = [], [], np.zeros((N_REPEATS, len(y)))
        for r in range(N_REPEATS):
            pred = np.zeros_like(y)
            for tr, te in folds[r]:
                pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
            maes.append(mean_absolute_error(y, pred)); r2s.append(r2_score(y, pred)); store[r] = pred
        res[(fname, mname)] = np.array(maes); oof[(fname, mname)] = store.mean(axis=0)
        print(f"{fname:22s}{mname:16s} MAE {np.mean(maes):.3f} +/- {np.std(maes):.3f}   R2 {np.mean(r2s):.3f} +/- {np.std(r2s):.3f}")

base = res[("A composition", "Gradient boost")]
print("\nPaired difference vs composition-only GBM (negative = better; same folds):")
for fname in list(FEATURES)[1:]:
    diff = res[(fname, "Gradient boost")] - base
    print(f"{fname:22s} dMAE {diff.mean():+.3f} V  (std over repeats {diff.std():.3f})")

# ---------------- leave-one-family-out ----------------
print("\n=== Leave-one-family-out MAE (Gradient boost) ===")
print(f"{'family':18s}{'n':>5s}{'mean':>8s}" + "".join(f"{k.split()[0]:>6s}" for k in FEATURES))
for fam in df.family.value_counts().index:
    te = np.where(df.family == fam)[0]; tr = np.where(df.family != fam)[0]
    if len(te) < 8 or len(tr) < 30: continue
    line = f"{fam:18s}{len(te):5d}{mean_absolute_error(y[te], DummyRegressor().fit(A[tr], y[tr]).predict(A[te])):8.3f}"
    for fname, (X, _) in FEATURES.items():
        line += f"{mean_absolute_error(y[te], MODELS['Gradient boost']().fit(X[tr], y[tr]).predict(X[te])):6.3f}"
    print(line)

# ---------------- diagnostics ----------------
best = min([k for k in res if k[1] == "Gradient boost"], key=lambda k: res[k].mean())
print(f"\nBest feature set by GBM MAE: {best[0]}")
X, names = FEATURES[best[0]]
gbm = MODELS["Gradient boost"]().fit(X, y)
imp = pd.Series(gbm[-1].feature_importances_, index=names).sort_values(ascending=False).head(12)
print("Top GBM feature importances (descriptive only, fitted on all data):\n", imp.round(3).to_string())

out = df[["battery_formula", "framework", "chemsys", "family", TARGET]].copy()
out["pred_A"] = oof[("A composition", "Gradient boost")]
out["pred_best"] = oof[best]
out["abs_err_best"] = (out.pred_best - out[TARGET]).abs()
out.to_csv("clean_data/baseline_features_predictions.csv", index=False)
print("\nWorst 8 misses with the best set:")
print(out.sort_values("abs_err_best", ascending=False)[["battery_formula", TARGET, "pred_A", "pred_best"]].head(8).round(2).to_string(index=False))
print("\nSaved clean_data/features.csv and clean_data/baseline_features_predictions.csv")
