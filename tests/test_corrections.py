"""Offline checks for the two paper-inspired calibration studies."""
from importlib import import_module
import json

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from experiments.coordination import METALS, describe, fit, tune
from experiments.predict_profiles import experimental_shifts, predict
from experiments.profiles import compare, hull

geometry = import_module("experiments.016_geometry")
windows = import_module("experiments.017_windows")
BASE = geometry.ROOT/"reports"


def study_data():
    return pd.read_csv(BASE/"014/candidates.csv").merge(
        pd.read_csv(BASE/"016/features.csv"), on="key", validate="1:1")


def test_nearest_periodic_oxygen_shell_and_distortion():
    # A periodic six-neighbor shell with two oxygen sites per metal.
    cell = Structure(Lattice.hexagonal(3., 14.), ["Ni","O","O"],
                     [[0,0,0], [1/3,2/3,.08], [2/3,1/3,-.08]])
    features = describe(cell)
    assert features["bond_mean"] == pytest.approx(np.sqrt(3 + 1.12**2))
    assert features["distortion"] < 1e-10 and features["bond_spread"] < 1e-10
    cell.make_supercell([2, 2, 1])
    cell.translate_sites(range(len(cell)), [.4, .6, .73])
    assert describe(cell) == pytest.approx(features)
    cell.translate_sites([5], [.01, 0, 0])
    assert describe(cell)["distortion"] > 0
    with pytest.raises(ValueError):
        describe(Structure(Lattice.cubic(20), ["Ni","O","O"], [[0,0,0],[.3]*3,[.6]*3]))


def test_calibration_uses_only_training_systems_and_is_energy_origin_invariant():
    frame = study_data()
    assert len(frame) == 1107 and frame.bond_mean.notna().all()
    singles = frame[frame.system.isin(METALS)].copy()
    with pytest.raises(ValueError):
        tune(frame, "chgnet", "geometry")
    with pytest.raises(ValueError):
        fit(frame, "chgnet", "geometry", .01)
    info, folds = tune(singles, "chgnet", "geometry")
    assert len(folds) == 25
    cv = pd.DataFrame(folds).groupby("penalty").profile_mae.mean()
    assert info["penalty"] == cv.idxmin()
    singles["dft"] += singles.system.map({m: 4*i for i, m in enumerate(METALS)})
    singles.loc[~singles.usable, "dft"] = 1e9
    coef = fit(singles, "chgnet", "geometry", info["penalty"])
    assert coef == pytest.approx(info["coefficients"])
    frozen = json.loads((geometry.OUT/"models.json").read_text())
    assert frozen["chgnet"]["geometry"]["coefficients"] == pytest.approx(coef)


def test_matching_windows_and_parent_offsets():
    with pytest.raises(ValueError):
        windows.fit_offsets(dict.fromkeys((*METALS, "Co_Ni")), dict.fromkeys(METALS))
    frame = pd.read_csv(windows.OUT/"controls.csv")
    old = pd.read_csv(BASE/"014/measurement_comparison.csv")
    for model, controls in frame.groupby("model"):
        selected = old[(old.method == model) & old.system.isin(METALS)].set_index("system")
        for r in controls.itertuples():
            assert r.experiment == pytest.approx(-selected.loc[r.system].mean_error)
            assert 0 <= r.x_min < r.x_max <= 1
        diff = controls.experiment.to_numpy() - controls.window_dft.to_numpy()
        np.testing.assert_allclose(diff, frame[frame.model == "dft"].experiment, atol=1e-12)
    controls = frame[frame.model == "chgnet"].set_index("system")
    shifts = experimental_shifts("Ni_Mn")
    expected = controls.loc[["Ni","Mn"]].experiment.mean()
    assert shifts["chgnet_experiment_parents"] == pytest.approx(expected)
    assert shifts == experimental_shifts("Mn_Ni")
    for unsupported in ("Co", "Ni_Ni", "Cr_Ni", "Mn_Ni_Fe"):
        with pytest.raises(ValueError):
            experimental_shifts(unsupported)


def test_cli_reconstructs_profiles_and_preserves_default():
    data = study_data()
    groups = {s: list(zip(d.key, d.x, d.chgnet_eV_atom))
              for s, d in data[data.system.str.contains("_")].groupby("system")}
    old = list(predict(groups))
    all_rows = list(predict(groups, loading=True, experimental=True))
    assert old == [r for r in all_rows if r["method"] in {a["method"] for a in old}]
    saved = pd.read_csv(geometry.OUT/"systems.csv")
    saved = saved[(saved.target == "dft") & (saved.method == "chgnet_loading")].set_index("system")
    rows = pd.DataFrame(all_rows)
    for system, samples in groups.items():
        block = rows[rows.system == system]
        raw = block[block.method == "chgnet"]
        for name, shift in experimental_shifts(system).items():
            adjusted = block[block.method == name]
            np.testing.assert_allclose(adjusted.voltage, raw.voltage+shift)
            assert adjusted.start.tolist() == raw.start.tolist()
        loading = block[block.method == "chgnet_loading"]
        energy = np.r_[0., np.cumsum(-(loading.x1-loading.x0)*loading.voltage)]
        curve = hull(np.r_[0., loading.x1], energy)
        truth = geometry.reference(data[data.system == system])
        assert compare(curve, truth)["profile_mae"] == pytest.approx(saved.loc[system].profile_mae)


def test_all_assignments_and_summary_replay():
    frame = pd.read_csv(windows.OUT/"systems.csv")
    metrics, contrasts = windows.summarize(frame)
    saved = pd.read_csv(windows.OUT/"metrics.csv")
    pd.testing.assert_frame_equal(saved, metrics)
    rearranged = pd.read_csv(windows.OUT/"permutations.csv")
    for model, runs in rearranged.groupby("model"):
        assert runs.assignment.nunique() == len(runs) == 120 and runs.original.sum() == 1
        match = metrics[(metrics.model == model) & (metrics.method == "experiment_parents")]
        assert runs[runs.original].profile_mae.item() == pytest.approx(match.profile_mae.item())
    primary = contrasts.query("model=='chgnet' and method=='experiment' and baseline=='window_dft'")
    assert primary.lower.item() < 0 < primary.upper.item()
    assert len(frame.system.unique()) == 6 and not set(METALS).intersection(frame.system)


def test_common_support_intersection_and_linear_crossing():
    def line(x, y):
        return pd.DataFrame({"x": x, "voltage": y})
    obs = {"Ni": line([0, 1], [2, 2]), "Fe": line([.2, .8], [4, 4]),
           "Fe_Ni": line([0, 1], [2, 4])}
    profiles = {"Fe_Ni": dict.fromkeys(("chgnet","mace","mean","dft"), hull([0,1], [0,-3]))}
    controls = pd.read_csv(windows.OUT/"controls.csv")
    row = windows.parent_baseline(profiles, obs, controls).iloc[0]
    assert (row.x_min, row.x_max) == (.2, .8)
    assert row.parent_mean == pytest.approx(.3)
    assert row.chgnet_raw == pytest.approx(.3)
    obs["Ni"] = line([.82, .99], [2, 2])
    with pytest.raises(ValueError):
        windows.parent_baseline(profiles, obs, controls)
