"""Offline checks of the external study, including exported predictions."""
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from experiments.geometry_012 import same_cell
from experiments.oxide_models import prototype

study = import_module("experiments.012_transfer")
calibration = import_module("experiments.013_calibration")
OUT = Path(__file__).resolve().parents[1] / "reports/012"


def test_voltage_sign_and_invalid_order():
    assert study.voltage(.25, .75, -9, -11, -1) == 3
    with pytest.raises(ValueError):
        study.voltage(.25, .25, -9, -11, -1)


def test_geometry_is_periodic_and_element_specific():
    s = Structure(Lattice.cubic(5), ["Na", "O"], [[0, 0, 0], [.5, .5, .5]])
    xyz = [[2.5, 2.5, 2.5], [0, 0, 5]]
    assert same_cell(s, s.lattice.matrix, [8, 11], xyz)
    assert not same_cell(s, s.lattice.matrix, [11, 8], xyz)
    assert not same_cell(s, s.lattice.matrix, [8, 11], [[2.5]*3, [0, .05, 5]])


def test_blind_prototype_stoichiometry():
    a = prototype("Fe_Ni", False)
    b = prototype("Fe_Ni", True)
    assert a.symbols.formula.count() == {"Fe": 3, "Ni": 3, "O": 12, "Na": 6}
    np.testing.assert_array_equal(a.numbers, b.numbers)
    assert not np.allclose(a.positions, b.positions)
    np.testing.assert_allclose(b.positions, prototype("Fe_Ni", True).positions)


def test_profile_integrates_to_full_voltage():
    full = pd.read_csv(OUT / "external_full.csv").set_index("system")
    steps = pd.read_csv(OUT / "external_steps.csv")
    assert len(full) == 17 and len(steps) == 100
    for system, group in steps.groupby("system"):
        dx = group.x1 - group.x0
        assert (dx > 0).all() and dx.sum() == pytest.approx(1)
        for key in ("dft", "chgnet", "mace", "mean"):
            assert np.dot(dx, group[key]) == pytest.approx(full.loc[system, key])


def test_coverage_and_archive_checks():
    geometry = pd.read_csv(OUT / "geometry.csv").set_index("key")
    dev = pd.read_csv(OUT / "dev_pairs.csv")
    assert len(dev) == 160 and len(geometry) == 437
    assert not geometry.loc[~geometry.index.str.startswith("dev_")].same_cell.any()
    assert dev.geometry_hits.value_counts().to_dict() == {0: 9, 1: 52, 2: 99}
    assert dev.geometry_hits.sum() == geometry.same_cell.sum()
    np.testing.assert_allclose(dev.chgnet, dev.chgnet_011, atol=.0001)
    old = pd.read_csv(OUT.parent / "011/dev_oof.csv")
    expected = old.index[old.negative_insertion_eV_Na.notna()]
    assert dev.start.tolist() == [f"dev_{i}_charge" for i in expected]


def test_metrics_and_relaxed_energy_reconstruction():
    info = json.loads((OUT / "summary.json").read_text())
    for dataset, scores in info["metrics"].items():
        frame = pd.read_csv(OUT / f"{dataset}.csv")
        np.testing.assert_allclose(frame["mean"], (frame.chgnet + frame.mace)/2)
        for name, metrics in scores.items():
            err = frame[name] - frame.dft
            assert metrics["n"] == err.count()
            assert metrics["mae"] == pytest.approx(err.abs().mean())
            assert metrics["bias"] == pytest.approx(err.mean())
            assert metrics["rmse"] == pytest.approx(np.sqrt((err**2).mean()))
    full = pd.read_csv(OUT / "external_full.csv")
    states = pd.read_csv(OUT / "ground_states.csv").set_index("key")
    relaxed = json.loads((OUT / "relaxations.json").read_text())
    for name in study.MODELS:
        ref = info["references"][name]["eV_atom"]
        for _, r in full.iterrows():
            candidates = relaxed[name][r.system]
            energy = min(v["final_eV_atom"] for v in candidates if v["converged"])
            assert r[name+"_generated"] == pytest.approx(ref + states.loc[r.start, name] - 4*energy)


def test_cross_metal_control_excludes_both_parents():
    residuals = {"Fe": 1., "Ti": 3., "Mn": .3, "Co": .7, "Ni": .5}
    pred = calibration.estimate("Ti", "Fe", 2, residuals)
    assert pred["other_metals"] == pytest.approx(2.5)
    assert pred["parents"] == 4.
    assert pred["global"] == pytest.approx(3.1)
    with pytest.raises(ValueError):
        calibration.predict_mixtures(pd.DataFrame(), pd.DataFrame({"dft": [2.]}))


def test_exploratory_results_use_single_metal_references_only():
    df = pd.read_csv(OUT / "external_full.csv").set_index("system")
    saved = pd.read_csv(OUT.parent / "013/mixed_predictions.csv").set_index("system")
    assert len(saved) == 10
    for pair, row in saved.iterrows():
        for m in calibration.MODELS:
            singles = df.loc[["Co", "Fe", "Mn", "Ni", "Ti"]]
            residual = singles.dft - singles[m]
            assert row[m+"_global"] == pytest.approx(df.loc[pair, m]+residual.mean())
            others = residual.drop(pair.split("_"))
            assert row[m+"_other_metals"] == pytest.approx(df.loc[pair, m]+others.mean())
