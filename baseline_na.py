import json, numpy as np, pandas as pd
from pymatgen.core import Composition, Element
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score

with open("mp_data_na/na_electrodes.json") as f:
    docs = json.load(f)
print("Loaded", len(docs), "electrodes; keys:", list(docs[0].keys())[:8])

rows = []
for d in docs:
    try:
        comp = Composition(d["framework_formula"])
        rows.append(dict(
            framework=d["framework_formula"],
            comp=comp,
            voltage=d["average_voltage"],
            cap=d["capacity_grav"],
            dvol=d["max_delta_volume"],
        ))
    except Exception:
        pass
df = pd.DataFrame(rows).dropna(subset=["voltage"])
print(df[["voltage", "cap", "dvol"]].describe().round(2))

# Features: element fractions + a few weighted elemental properties
elems = sorted({el.symbol for c in df.comp for el in c.elements})
def feats(c):
    fr = c.fractional_composition
    v = [fr[Element(e)] if Element(e) in fr else 0.0 for e in elems]
    props = []
    for p in ("X", "atomic_radius", "Z"):
        vals = [(fr[el], getattr(el, p) or 0) for el in fr.elements]
        props.append(sum(w * float(x) for w, x in vals))
    return v + props

X = np.array([feats(c) for c in df.comp])
y = df.voltage.values
groups = df.framework.values   # same framework never in both train and test

preds = np.zeros_like(y)
for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
    m = GradientBoostingRegressor(random_state=0).fit(X[tr], y[tr])
    preds[te] = m.predict(X[te])

print(f"\nBaseline (group 5-fold) voltage MAE: {mean_absolute_error(y, preds):.3f} V, "
      f"R2: {r2_score(y, preds):.3f}")
print("Predict-the-mean MAE:", round(mean_absolute_error(y, np.full_like(y, y.mean())), 3), "V")
