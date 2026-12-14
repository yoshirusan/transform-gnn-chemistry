"""Independently verify the exported results without retraining the models."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluate import TARGET, all_folds, dev_frame, load_electrodes

OUT = Path(__file__).resolve().parents[1] / "reports/011"


def test_report_agrees_with_predictions():
    report = json.loads((OUT / "summary.json").read_text())
    rows = pd.read_csv(OUT / "dev_oof.csv")
    dev, _ = dev_frame(load_electrodes()[0])
    for key in ("id_charge", "id_discharge", "chemsys", TARGET):
        pd.testing.assert_series_equal(dev[key], rows[key])
    for r, folds in enumerate(all_folds(dev.chemsys)):
        for k, (_, te) in enumerate(folds):
            assert (rows.loc[te, f"fold_{r}"] == k).all()
    proxy = rows.negative_insertion_eV_Na
    paired = proxy.notna()
    assert paired.sum() == report["paired_rows"] == 160
    for name, summary in report["scores"].items():
        pred = rows[[f"{name}_r{r}" for r in range(10)]].to_numpy()
        assert np.isfinite(pred).all()
        err = np.abs(pred - rows[TARGET].to_numpy()[:, None])
        assert summary["mae_V"] == pytest.approx(err.mean())
        np.testing.assert_allclose(summary["mae_per_repeat_V"], err.mean(axis=0))
        assert summary["paired_mae_V"] == pytest.approx(err[paired].mean())
        assert summary["missing_mae_V"] == pytest.approx(err[~paired].mean())
    for r in range(10):
        balanced = rows[f"balanced_r{r}"]
        np.testing.assert_allclose(balanced[paired], proxy[paired] + report["bcc_sodium"]["energy_eV_atom"])
        np.testing.assert_allclose(balanced[~paired], rows.loc[~paired, f"host_r{r}"])
