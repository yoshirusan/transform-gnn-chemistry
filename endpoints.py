"""Stoichiometrically balanced CHGNet features for Na insertion.

CHGNet 0.3.0 predicts intensive energies. Compare the two cells at equal
non-Na composition, then divide by the change in Na count on that basis.
Only structures matched by ID or composition-checked hosts are used here.
"""
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Lattice, Structure

from features_lib import ROOT


def framework(comp):
    return Composition({el: n for el, n in comp.items() if el.symbol != "Na"})


def same_ratio(a, b):
    return a.fractional_composition.almost_equals(b.fractional_composition, rtol=0, atol=1e-6)


def insertion_energy(ch, dis, e_ch, e_dis):
    """Return eV per inserted Na, before subtraction of a Na metal reference."""
    a, b = framework(ch), framework(dis)
    if not a.num_atoms or not b.num_atoms or not same_ratio(a, b):
        raise ValueError("Incompatible non-Na frameworks")
    scale = a.num_atoms / b.num_atoms
    delta = scale * dis["Na"] - ch["Na"]
    if delta <= 1e-8:
        raise ValueError("Discharge must add Na")
    return (scale * dis.num_atoms * e_dis - ch.num_atoms * e_ch) / delta


def resolve(doc, materials, side):
    """Reject absent or composition-inconsistent endpoints, even at matched IDs."""
    expected = Composition(doc["formula_" + side])
    raw = materials.get(doc["id_" + side])
    if raw is None and side == "charge":
        raw = doc["host_structure"]
    if raw is None:
        return None
    structure = Structure.from_dict(raw)
    if not same_ratio(structure.composition, expected):
        return None
    return structure


def predict_energies(structures):
    import torch
    from chgnet.model import CHGNet

    if not structures:
        return np.empty(0)
    model = CHGNet.load(model_name="0.3.0", use_device="cpu")
    if not model.is_intensive:
        raise ValueError("Expected CHGNet energy per atom")
    model.eval()
    with torch.no_grad():
        graphs = [model.graph_converter(s) for s in structures]
        outputs = model.predict_graph(graphs, task="e", batch_size=8)
    if isinstance(outputs, dict):
        outputs = [outputs]
    energies = np.array([float(o["e"]) for o in outputs])
    if len(energies) != len(structures) or not np.isfinite(energies).all():
        raise ValueError("Missing or non-finite CHGNet energy")
    return energies


def bcc_reference():
    """Estimate bulk Na energy with the same potential and no electrode labels."""
    grid = np.linspace(3.7, 4.9, 61)
    cells = [Structure(Lattice.cubic(a), ["Na", "Na"], [[0, 0, 0], [0.5] * 3])
             for a in grid]
    energies = predict_energies(cells)
    best = energies.argmin()
    if best in (0, len(grid) - 1):
        raise ValueError("Na minimum at scan boundary. Check the lattice range.")
    return {"a_angstrom": float(grid[best]), "energy_eV_atom": float(energies[best])}


def endpoint_features(docs):
    materials = {m["material_id"]: m["structure"] for m in json.loads(
        (Path(ROOT) / "clean_data/na_materials_clean.json").read_bytes()
    )}
    pairs = [(resolve(d, materials, "charge"), resolve(d, materials, "discharge")) for d in docs]
    structures = [s for pair in pairs for s in pair if s is not None]
    energies = iter(predict_energies(structures))
    rows = []
    for ch, dis in pairs:
        e_ch = next(energies) if ch is not None else np.nan
        e_dis = next(energies) if dis is not None else np.nan
        proxy = np.nan
        if ch is not None and dis is not None:
            proxy = -insertion_energy(ch.composition, dis.composition, e_ch, e_dis)
        rows.append([proxy, e_ch, e_dis])
    return np.array(rows), ["negative_insertion_energy", "charged_eV_atom", "discharged_eV_atom"]
