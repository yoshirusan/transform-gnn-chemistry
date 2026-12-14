"""Offline unit and integration checks for experiments 014 and 015."""
import hashlib
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure
from experiments.predict_profiles import identify, predict

from experiments.profiles import (KNOTS, METALS, calibrate, compare, compare_measurement,
                                  corrected_hull, hull, paired_delta)

profiles = import_module("experiments.014_profiles")
screen = import_module("experiments.015_screen")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"reports/014"


def test_hull_rejects_metastable_and_collinear_states():
    x = [1, .25, .25, .5, 0, .75]
    e = [7, 11, 9, 8, 10, 8.5]
    for direction in (1, -1):
        p = hull(x[::direction], e[::direction])
        np.testing.assert_allclose(p.x, [0, .5, 1])
        np.testing.assert_allclose(p.voltage, [4, 2])
        np.testing.assert_allclose(p.shift_voltage(.5).voltage, [4.5, 2.5])
    for bad in ([np.nan, 0], [0], [[0], [1]]):
        with pytest.raises(ValueError):
            hull([0, 1], bad)


def test_absolute_error_before_averaging_and_exact_clipping():
    p = hull([0, .5, 1], [0, -2, -3])
    flat = hull([0, 1], [0, -3])
    assert compare(p, flat) == {"profile_mae": 1, "mean_error": 0, "mean_voltage_ae": 0}
    assert compare(p, flat, .4, .8)["mean_error"] == pytest.approx(-.5)
    with pytest.raises(ValueError):
        compare(p, flat, .5, .5)
    obs = compare_measurement(flat, [.25, .75], [2, 4])
    assert obs["profile_mae"] == pytest.approx(.5)
    assert obs["mean_voltage_ae"] == 0
    assert compare_measurement(flat, [-1, 2], [1, 4])["profile_mae"] == pytest.approx(.5)
    for x in ([.1, .1], [1, 2], [.4, 0]):
        with pytest.raises(ValueError):
            compare_measurement(flat, x, [1, 2])


def test_single_metal_only_calibration():
    a = hull([0, 1], [0, -3])
    b = hull([0, 1], [2, -2])
    models = dict.fromkeys(METALS, a)
    refs = dict.fromkeys(METALS, b)
    correction = calibrate(models, refs)
    np.testing.assert_allclose(correction, -KNOTS)
    assert compare(corrected_hull([0, 1], [0, -3], correction), b)["profile_mae"] == 0
    with pytest.raises(ValueError):
        calibrate(models, {**refs, "Fe_Ni": b})


def test_predictions_blind_to_mixture_labels_and_status():
    data = pd.read_csv(OUT/"candidates.csv")
    assert data.key.is_unique and len(data) == 1107 and data.usable.sum() == 1098
    original, controls = profiles.build_profiles(data)
    mixture = data.system.str.contains("_")
    data.loc[mixture, "dft"] = -data.loc[mixture, "x"]
    data.loc[mixture, "usable"] = True
    changed, new_controls = profiles.build_profiles(data)
    assert controls == new_controls
    for system in data.loc[mixture, "system"].unique():
        for name, p in original[system].items():
            if name != "dft":
                assert compare(p, changed[system][name])["profile_mae"] < 1e-12


def test_profiles_consistent_with_export_and_prior_study():
    summary = json.loads((OUT/"summary.json").read_text())
    for file, digest in summary["code"].items():
        assert hashlib.sha256((ROOT/"experiments"/file).read_bytes()).hexdigest() == digest
    states = pd.read_csv(OUT.parent/"012/ground_states.csv")
    data = pd.read_csv(OUT/"candidates.csv").set_index("key").loc[states.key]
    for name in ("chgnet", "mace"):
        np.testing.assert_allclose(data[name+"_eV_atom"]*(3+data.x), states[name], rtol=0, atol=1e-5)
    check = pd.read_csv(OUT/"hull_check.csv")
    assert len(check) == 17 and check.rebuilt.sum() == 117
    assert check.profile_difference.max() < 1e-7
    exported = pd.read_csv(OUT/"profiles.csv")
    full = pd.read_csv(OUT.parent/"012/external_full.csv").set_index("system")
    for (system, name), rows in exported.groupby(["system", "method"]):
        assert rows.x0.iloc[0] == 0 and rows.x1.iloc[-1] == 1
        np.testing.assert_allclose(rows.x0.iloc[1:], rows.x1.iloc[:-1])
        assert (np.diff(rows.voltage) <= 1e-8).all()
        if name == "dft":
            assert np.dot(rows.x1-rows.x0, rows.voltage) == pytest.approx(full.loc[system, "dft"])
    for dataset, count in [("dft", 10), ("measurement", 6)]:
        rows = pd.read_csv(OUT/f"{dataset}_comparison.csv")
        mixed = rows[rows.system.str.contains("_")]
        assert (mixed.mean_voltage_ae <= mixed.profile_mae + 1e-10).all()
        for method, group in mixed.groupby("method"):
            result = summary[dataset][method]
            assert result["n"] == count == group.system.nunique()
            assert result["profile_mae"] == pytest.approx(group.profile_mae.mean())
            if dataset == "measurement" and method in summary["matched_dft"]:
                assert summary["matched_dft"][method]["profile_mae"] == pytest.approx(
                    group.matched_dft_profile_mae.mean())


def test_screening_is_reference_invariant_and_budget_limited():
    x = np.array([0, 0, .25, .5, .75, 1, 1])
    e = np.array([0, 1, -.2, -.5, -.1, 0, 2])
    for even in (False, True):
        selected = screen.rank(x, e, 6, even)
        assert len(set(selected)) == 6 and selected[:2].tolist() == [0, 5]
        np.testing.assert_array_equal(screen.rank(x, e+43-7*x, 6, even), selected)
    stats = screen.evaluate(np.array([0, 5]), x, np.where(x == 1, np.nan, e),
                            hull(x, e), e == 0)
    assert not stats["covered"] and stats["successful"] == 1 and np.isnan(stats["profile_mae"])
    with pytest.raises(ValueError):
        screen.rank(x, e, 8)


def test_screening_replay():
    data = pd.read_csv(OUT/"candidates.csv")
    ranked = pd.read_csv(screen.OUT/"rankings.csv")
    results = pd.read_csv(screen.OUT/"systems.csv")
    assert len(results) == 10*6*len(screen.BUDGETS)
    assert (results.successful <= results.budget).all()
    for (system, method), group in ranked.groupby(["system", "method"]):
        rows = data[data.system == system].sort_values("key").reset_index(drop=True)
        ids = screen.rank(rows.x, rows["mean" if method == "paired_endpoints" else method])
        if method == "paired_endpoints":
            ids = screen.pair_endpoints(rows.key.tolist(), ids)
        assert len(set(ids)) == max(screen.BUDGETS)
        assert group.key.tolist() == rows.key.iloc[ids].tolist()
        truth = hull(rows.x[rows.usable], rows.dft[rows.usable])
        for n in screen.BUDGETS:
            chosen = rows.iloc[ids[:n]].dropna(subset=["dft"])
            score = compare(hull(chosen.x, chosen.dft), truth)["profile_mae"]
            saved = results[(results.method == method) & (results.system == system) & (results.budget == n)]
            assert score == pytest.approx(saved.profile_mae.item())
    table = results[results.budget == 12].pivot(index="system", columns="method", values="profile_mae")
    delta = paired_delta(table["mean"]-table.random, 15)
    assert delta["improved"] == 9 and delta["paired_interval"][1] < 0


def test_blind_cli_predictions_match_all_intervals():
    data = pd.read_csv(OUT/"candidates.csv", usecols=["key", "system", "x", "chgnet_eV_atom"])
    groups = {s: list(zip(d.key, d.x, d.chgnet_eV_atom)) for s, d in data.groupby("system")}
    exported = pd.read_csv(OUT/"profiles.csv")
    actual = pd.DataFrame(predict(groups))
    ref = exported[exported.method.str.startswith("chgnet")]
    for key, rows in ref.groupby(["system", "method"]):
        selected = actual[(actual.system == key[0]) & (actual.method == key[1])]
        np.testing.assert_allclose(selected[["x0","x1","voltage"]], rows[["x0","x1","voltage"]])
        assert selected.end.tolist()[:-1] == selected.start.tolist()[1:]


def test_compositions_for_new_structures():
    def cell(elements):
        return Structure(Lattice.cubic(8), elements, np.zeros((len(elements), 3)))

    assert identify(cell(["Fe", "Co", "Na"] + ["O"]*4)) == ("Co_Fe", .5)
    assert identify(cell(["Ti", "O", "O"])) == ("Ti", 0)
    for symbols in (["Co", "O"], ["Ni", "Na", "Na", "O", "O"], [{"Ni": .5}, "O", "O"]):
        with pytest.raises(ValueError):
            identify(cell(symbols))
