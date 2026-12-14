"""Reduce the MPtrj extract to matched composition and structure controls."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.extract_018 import PREV, CACHE
from experiments.audit_012 import composition_key

OUT = ROOT/"reports/018"


def representatives(frame):
    valid = frame.dropna(subset=["task_id","calcs_reversed_index","ionic_step_index"])
    if valid.groupby("task_id").key.nunique().max() != 1:
        raise ValueError("Task spanning multiple compositions")
    return valid.sort_values(["calcs_reversed_index","ionic_step_index","frame"],
                             ascending=[True,False,True]).drop_duplicates("task_id")


def main():
    frames = pd.read_csv(CACHE/"frames.csv")
    ground = pd.read_csv(PREV/"ground_states.csv")
    meta = frames.merge(ground[["key","x","system"]], how="left", on="key", validate="m:1")
    meta["atoms_per_unit"] = np.where(meta.key.eq("Na"), 1., 3+meta.x)
    meta["mp"] = meta.energy * meta.atoms_per_unit / meta.nsites
    meta["compatibility"] = (meta.corrected_cohesive_energy_per_atom-meta.cohesive_energy_per_atom)*meta.atoms_per_unit
    selected = representatives(meta)
    coords = {d["frame"]: d for d in pq.read_table(CACHE/"structures.parquet").to_pylist()}
    cells = json.loads((ROOT/"cache/012/cells.json").read_text())
    matcher = StructureMatcher(ltol=.2, stol=.3, angle_tol=5, primitive_cell=True,
                               scale=True, attempt_supercell=True, comparator=ElementComparator())
    details, structures = [], {}
    for r in selected.itertuples():
        geo = coords[r.frame]
        cell = Structure(geo["cell"], geo["atomic_numbers"], geo["cart_coords"], coords_are_cartesian=True)
        if len(cell) != r.nsites or not np.isclose(cell.volume, r.volume):
            raise ValueError("Archive coordinate mismatch")
        structures[r.frame] = dict(cell=geo["cell"], numbers=geo["atomic_numbers"],
                                   positions=geo["cart_coords"])
        if r.key == "Na":
            continue
        d = cells[r.key]
        target = Structure(d["cell"], d["numbers"], d["scaled_positions"])
        if composition_key(cell.composition.formula) != composition_key(target.composition.formula):
            raise ValueError("Different compositions")
        match = matcher.get_rms_dist(target, cell)
        ratio = (cell.volume/len(cell))/(target.volume/len(target))
        details.append(dict(frame=r.frame, volume_ratio=ratio,
                            rms=np.nan if match is None else match[0],
                            max_distance=np.nan if match is None else match[1]))
    selected = selected.merge(pd.DataFrame(details), how="left", on="frame", validate="1:1")
    sodium = selected[(selected.key == "Na") & (selected.number == 229)].nsmallest(1, "mp")
    if len(sodium) != 1:
        raise ValueError("No bcc Na reference")
    oxides = selected[selected.key != "Na"].sort_values(["mp","frame"])
    chosen = []
    for mode, group in [("formula", oxides), ("structure", oxides[oxides.rms.notna()])]:
        chosen.append(group.drop_duplicates("key").assign(mode=mode))
    comparisons = pd.concat(chosen, ignore_index=True)
    best = meta[meta.key != "Na"].groupby("key").mp.min()
    comparisons["all_step_min"] = comparisons.key.map(best)
    if len(best) != 31 or len(chosen[0]) != 31:
        raise ValueError("Missing compositions")
    OUT.mkdir(exist_ok=True, parents=True)
    selected.sort_values("frame").to_csv(OUT/"representatives.csv", index=False)
    comparisons.to_csv(OUT/"selection.csv", index=False)
    sodium.to_csv(OUT/"sodium.csv", index=False)
    retained = {str(i): structures[i] for i in set(comparisons.frame) | set(sodium.frame)}
    (CACHE/"selected.json").write_text(json.dumps(retained, allow_nan=False))
    print(len(selected), "tasks",len(retained), "unique cells")
    print(comparisons.groupby(["mode","system"]).size().unstack(0))


if __name__ == "__main__":
    main()
