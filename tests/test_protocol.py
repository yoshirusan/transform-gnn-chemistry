from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Composition, Structure, Lattice

import evaluate
from endpoints import insertion_energy, resolve
from voltage_model import InsertionModel, calibrated_model
from importlib import import_module


def test_cell_scaling_partial_sodiation():
    # -30 and -40 eV for the two formula units, with one more Na.
    ch, dis = Composition("NaFe2O4"), Composition("Na2Fe2O4")
    for i, j in [(1, 1), (4, 1), (1, 3), (3, 2)]:
        assert insertion_energy(i * ch, j * dis, -30 / 7, -40 / 8) == pytest.approx(-10)


def test_empty_charged_host():
    assert insertion_energy(Composition("FeO2"), Composition("NaFeO2"), -5, -5) == -5


@pytest.mark.parametrize("dis", ["NaMnO2", "NaFeO2", "FeO2"])
def test_invalid_reactions(dis):
    with pytest.raises(ValueError):
        insertion_energy(Composition("NaFeO2"), Composition(dis), -5, -5)


def test_missing_charged_sodium():
    host = Structure(Lattice.cubic(4), ["Fe", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    doc = dict(host_structure=host.as_dict(), formula_charge="NaFeO", id_charge="mp-1")
    assert resolve(doc, {}, "charge") is None
    host.append("Na", [0.25, 0.25, 0.25])
    assert resolve(doc, {"mp-1": host.as_dict()}, "charge") == host


def test_split_and_paired_folds():
    df, _ = evaluate.load_electrodes()
    dev, mask = evaluate.dev_frame(df)
    assert (len(dev), mask.sum(), dev.chemsys.nunique()) == (186, 57, 80)
    groups = dev.chemsys.to_numpy()
    assert set(groups).isdisjoint(df.loc[mask, "chemsys"])
    for folds in evaluate.all_folds(groups):
        seen = np.zeros(len(dev))
        for tr, va in folds:
            assert set(groups[tr]).isdisjoint(groups[va])
            seen[va] += 1
        assert np.all(seen == 1)
    with pytest.raises(ValueError):
        evaluate.locked_split(df.iloc[::-1])


def test_split_fails_closed(monkeypatch):
    with TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        monkeypatch.setattr(evaluate, "ROOT", tmp_path)
        with pytest.raises(FileNotFoundError):
            evaluate.locked_split(None)
        (tmp_path / "clean_data").mkdir()
        (tmp_path / "clean_data/locked_test_ids.json").write_text("{}")
        with pytest.raises(ValueError):
            evaluate.locked_split(None)


def test_fold_local_calibration_and_missing_fallback():
    X = np.array([[5., 1.], [4., 0.], [6., 2.], [np.nan, 3.]])
    y = np.array([3.7, 2.7, 4.5, 2.])
    estimator = calibrated_model(X, y)
    assert estimator.offset_ == pytest.approx(-1.3)
    estimate = estimator.predict(np.array([[4., 1.], [np.nan, 1.]]))
    assert estimate[0] == pytest.approx(2.7)
    assert np.isfinite(estimate[1])
    assert estimate[1] == estimator.fallback_.predict([[1.]])[0]
    with pytest.raises(ValueError):
        calibrated_model(X[-1:], y[-1:])


def test_bootstrap_resamples_whole_systems():
    interval = import_module("experiments.011_balanced").paired_interval
    # Within each group the two signed differences cancel exactly.
    assert interval([1., -1., 2., -2.], ["a", "a", "b", "b"]) == [0., 0.]


def test_fixed_reference_prediction_is_independent_of_training_labels():
    X = np.array([[5., 1.], [4., 0.], [6., 2.]])
    for y in [np.arange(3), np.arange(3) + 5]:
        model = InsertionModel(reference=-1.3).fit(X, y)
        np.testing.assert_allclose(model.predict(X), [3.7, 2.7, 4.7])


def test_reference_scan(monkeypatch):
    import endpoints
    monkeypatch.setattr(endpoints, "predict_energies", lambda cells: np.array([
        (s.lattice.a - 4.2) ** 2 - 1.3 for s in cells
    ]))
    assert endpoints.bcc_reference() == pytest.approx(
        {"a_angstrom": 4.2, "energy_eV_atom": -1.3}
    )
    monkeypatch.setattr(endpoints, "predict_energies", lambda cells: np.arange(len(cells)))
    with pytest.raises(ValueError, match="boundary"):
        endpoints.bcc_reference()
