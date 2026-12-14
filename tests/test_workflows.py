"""Offline tests of the matched DFT comparisons and within-composition ranks."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
import pytest
from ase.build import bulk

from experiments.select_018 import representatives
from experiments.dispersion_018 import dispersion

study = import_module("experiments.018_control")
OUT = study.OUT


def test_last_retained_step_per_task():
    frame = pd.DataFrame(dict(frame=[5,6,7,8,9], key=["x"]*5, task_id=["a","a","a","b",None],
                              calcs_reversed_index=[1,0,0,1,0], ionic_step_index=[10,1,3,2,0]))
    assert set(representatives(frame).frame) == {7,8}


def test_archive_energy_and_reference():
    data = pd.read_csv(OUT/"energies.csv")
    assert data.groupby("mode").size().to_dict() == {"formula":31, "structure":13}
    assert data[data["mode"] == "structure"].rms.notna().all()
    np.testing.assert_allclose(data.mp, data.energy*(3+data.x)/data.nsites)
    sodium = pd.read_csv(OUT/"sodium.csv").iloc[0]
    assert sodium.number == 229 and sodium.formula_pretty == "Na"
    assert sodium.mp == pytest.approx(sodium.energy/sodium.nsites)
    frames = pd.read_csv(OUT/"representatives.csv")
    assert len(frames) == frames.task_id.nunique() == 926
    for mode, group in data.groupby("mode"):
        eligible = frames[frames.key != "Na"]
        if mode == "structure":
            eligible = eligible[eligible.rms.notna()]
        minimum = eligible.groupby("key").mp.min()
        np.testing.assert_allclose(group.mp, minimum.loc[group.key])


def test_gap_identity_and_all_shared_intervals():
    frame = pd.read_csv(OUT/"voltages.csv")
    full = frame[frame.full]
    assert full.groupby("mode").size().to_dict() == {"formula":7, "structure":6}
    assert not full.system.str.contains("_").any()
    assert full[(full["mode"] == "structure") & (full.volume_gap > .10)].system.tolist() == ["Mn"]
    assert frame[~frame.full].system.tolist() == ["Ti_Fe"]
    np.testing.assert_allclose(full.adjusted, full.mp)
    np.testing.assert_allclose(full[full["mode"]=="formula"].mp, full[full["mode"]=="formula"].all_step_min)
    for name in study.MODELS:
        total = full[name+"_archive_gap"]+full[name+"_geometry_gap"]+full.workflow_gap
        np.testing.assert_allclose(total, full[name]-full.e_dft)
    intervals = pd.read_csv(OUT/"intervals.csv")
    for (mode, system), rows in intervals.groupby(["mode","system"]):
        ref = frame[(frame["mode"] == mode) & (frame.system == system)].iloc[0]
        for name in ["e_dft","mp","chgnet_on_mp","mace_on_mp"]:
            assert np.average(rows[name], weights=rows.x1-rows.x0) == pytest.approx(ref[name])


def test_saved_model_energies_and_normalization():
    data = pd.read_csv(OUT/"energies.csv")
    for name in study.MODELS:
        scores = json.loads((OUT/f"{name}.json").read_text())
        values = data.frame.astype(str).map(scores)*(3+data.x)
        np.testing.assert_allclose(values, data[name+"_on_mp"])


def test_periodic_d3_supercell_and_sign():
    na = bulk("Na", "bcc", a=4.1)
    assert dispersion(na) < 0
    assert dispersion(na.repeat((2,1,1)))/2 == pytest.approx(dispersion(na), abs=1e-7)
    data = pd.read_csv(OUT/"dispersion.csv")
    assert len(data) == 17
    np.testing.assert_allclose(data.d3_empty-data.d3_full, data.oxide_term)
    np.testing.assert_allclose(data.oxide_term+data.d3_bcc, data.balanced_term)
    np.testing.assert_allclose(data.external-data.minus_balanced_term, data.balanced_term)


def test_ordering_ties_threshold_and_affine_shift():
    tied = study.ranking_metrics([0,0],[0,.04])
    assert tied["regret_meV"] == pytest.approx(20)
    assert tied["within10"] == tied["accuracy"] == .5
    close = study.ranking_metrics([1,0],[0,.009])
    assert np.isnan(close["accuracy"]) and close["pairs"] == 0
    assert study.ranking_metrics([3.,2.,1.],[0,.04,.1])["accuracy"] == 0
    assert study.ranking_metrics([9.,10.,11.],[0,.04,.1])["accuracy"] == 1


def test_rankings_reproduce_from_candidates():
    frame = pd.read_csv(study.ROOT/"reports/014/candidates.csv")
    table = study.ranking(frame)
    pd.testing.assert_frame_equal(table, pd.read_csv(OUT/"ordering.csv"))
    counts = table[table.model == "chgnet"]
    assert len(counts) == 265 and counts.candidates.sum() == 1023
    assert counts.pairs.sum() == 1698 and counts.accuracy.count() == 202
    assert counts.groupby("system").regret_meV.mean().mean() == pytest.approx(9.2377, abs=1e-4)
