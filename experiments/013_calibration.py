"""Exploratory single-metal calibration after the frozen experiment 012.

The mixed-metal DFT targets are never passed to the prediction function.
No model choice or hyperparameter search is performed here.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/013"
MODELS = ("chgnet", "mace", "mean", "chgnet_generated", "mace_generated", "mean_generated")


def estimate(metal_a, metal_b, raw, corrections):
    """Predict a binary 1:1 oxide from single-metal DFT minus model residuals."""
    if metal_a == metal_b or not {metal_a, metal_b}.issubset(corrections):
        raise ValueError("Expected two distinct metals with single-metal references")
    unrelated = [v for m, v in corrections.items() if m not in (metal_a, metal_b)]
    if not unrelated or not np.isfinite([raw, *corrections.values()]).all():
        raise ValueError("Need finite energies and at least one other calibrant")
    return {
        "raw": raw,
        "global": raw + np.mean(list(corrections.values())),
        "parents": raw + (corrections[metal_a] + corrections[metal_b]) / 2,
        "other_metals": raw + np.mean(unrelated),
    }


def predict_mixtures(singles, mixtures):
    if "dft" in mixtures:
        raise ValueError("Keep mixture labels separate from the predictor")
    if not singles.index.is_unique or any("_" in metal for metal in singles.index):
        raise ValueError("Only unique single-metal calibrants are allowed")
    rows = []
    for name, row in mixtures.iterrows():
        a, b = name.split("_")
        pred = {"system": name, "linear_mixing": singles.loc[[a, b], "dft"].mean()}
        for model in MODELS:
            residuals = (singles.dft - singles[model]).to_dict()
            values = estimate(a, b, row[model], residuals)
            pred.update({f"{model}_{k}": v for k, v in values.items()})
        rows.append(pred)
    return pd.DataFrame(rows).set_index("system")


def main():
    frame = pd.read_csv(ROOT / "reports/012/external_full.csv").set_index("system")
    mixed = frame.loc[frame.index.str.contains("_")]
    metals = sorted({m for pair in mixed.index for m in pair.split("_")})
    singles = frame.loc[metals]
    out = predict_mixtures(singles, mixed[list(MODELS)])
    metrics = {}
    for name in out:
        errors = out[name] - mixed.dft
        # Sensitivity to omitting every oxide containing one metal. Pairs share parents.
        dropped = {m: errors[[m not in pair.split("_") for pair in errors.index]].abs().mean()
                   for m in metals}
        metrics[name] = dict(mae=errors.abs().mean(), rmse=np.sqrt((errors**2).mean()),
                             bias=errors.mean(), worst_abs=errors.abs().max(),
                             mae_excluding_mixtures_with=dropped)
    out.insert(0, "dft", mixed.dft)
    OUT.mkdir(exist_ok=True, parents=True)
    out.to_csv(OUT / "mixed_predictions.csv")
    metadata = dict(status="post hoc, exploratory", calibrants=metals, n_mixed=len(mixed),
                    offsets={m: (singles.dft-singles[m]).mean() for m in MODELS},
                    metrics=metrics)
    (OUT / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(pd.DataFrame(metrics).T[["mae", "bias", "worst_abs"]])


if __name__ == "__main__":
    main()
