"""Exp 008: uncertainty / conformal calibration for the best model (007a).
Cross-conformal: for each chemsys holdout, take absolute-residual quantiles from
the other chemsys to build intervals, then measure empirical coverage.  This is
an analysis over cached OOF predictions; it does not change the point model."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd

best = open(os.path.join(ROOT, "cache/best.txt")).read().strip()
oof = pd.read_csv(os.path.join(ROOT, "cache/oof", f"{best}.csv"))
y = oof.average_voltage.values
pred = oof.pred.values
res = np.abs(pred - y)
groups = oof.chemsys.values

print(f"conformal calibration for {best}  (n={len(oof)} dev, {len(np.unique(groups))} chemsys)")
print(f"point MAE {res.mean():.4f}  median |err| {np.median(res):.4f}  p90 {np.quantile(res,0.9):.3f}")

for level in (0.80, 0.90):
    cov, widths = [], []
    for g in np.unique(groups):
        cal = res[groups != g]
        te = res[groups == g]
        if len(cal) < 10:
            continue
        q = np.quantile(cal, level)          # absolute-residual quantile -> half width
        cov.append(np.mean(te <= q))
        widths.append(2 * q)
    print(f"  nominal {level:.0%}: empirical coverage {np.mean(cov):.3f} +/- {np.std(cov):.3f}"
          f"  mean interval width {np.mean(widths):.3f} V  (per-chemsys cross-conformal)")

# sanity: in-sample (optimistic) coverage for comparison
for level in (0.80, 0.90):
    q = np.quantile(res, level)
    print(f"  [in-sample] nominal {level:.0%}: coverage {np.mean(res <= q):.3f}, half-width {q:.3f} V")
