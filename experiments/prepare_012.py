"""Verify source files and prepare identical cells for two isolated model runtimes."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import requests
from pymatgen.core import Composition, Structure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from endpoints import resolve, same_ratio
from evaluate import dev_frame, load_electrodes

CACHE = ROOT / "cache/012"
OUT = ROOT / "reports/012"
REVISION = "0c1754861f4a4151f7283ea0c2c2399c95d7c970"
SOURCE = f"https://raw.githubusercontent.com/caneparesearch/project_NLO_DFT/{REVISION}/data/"
MACE = "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b2/mace-small-density-agnesi-stress.model"
HASHES = {
    "singleTM_w_exp_2nd_relax.csv": "6b7826a1be7ffa5913521ea4e86428a5ca586e10d3a8ae1d053827f87bd52a6d",
    "doubleTM_dft_2nd_relax_summary.csv": "0012177af0a4794f4862923b282e9992b956065979eeed1c8c1727e1ed6fcad8",
    "singleTM_hull_points.csv": "09569824d0474a181f179814cd2b9cf8dcdc03505cd77dba96ffba14b23d5034",
    "doubleTM_hull_points.csv": "7c038930e91b6f342906ce26c6d74c00045a7b4bb083d9b92dbf372cbca7ed70",
    "singleTM_structures.json": "1615e00bc50aa2ca6d0407502abf7e7167d298c4aa898eaea083749b1d07c4bb",
    "doubleTM_structures.json": "51a0a9924bcd06a74bddf5295d6a507f543bbea46d76d6271a85253011f37a49",
    "mace.model": "d5773bf9440e96d6eb8c598f84bd0e6369fcfa432f626a87f890e07da3c651c9",
}


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for file, digest in HASHES.items():
        path = CACHE / file
        if not path.exists():
            response = requests.get(MACE if file == "mace.model" else SOURCE + file, timeout=120)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError(f"Download hash mismatch for {file}")
            path.write_bytes(response.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected local file {file}")


def cell(s):
    if not s.is_ordered:
        raise ValueError("Disordered structures require explicit enumeration")
    return dict(numbers=list(map(int, s.atomic_numbers)), scaled_positions=s.frac_coords.tolist(),
                cell=s.lattice.matrix.tolist())


def external():
    for kind in ["single", "double"]:
        raw = json.loads((CACHE / f"{kind}TM_structures.json").read_bytes())
        with (CACHE / f"{kind}TM_hull_points.csv").open() as f:
            for row in csv.DictReader(f):
                key = "-".join(row[k] for k in ("phase", "ordering", "tm", "tm_pair", "elec") if k in row)
                s = Structure.from_dict(raw[key])
                system = row.get("tm") or row["tm_pair"]
                x = float(row["xNa"])
                metals = system.split("_")
                expected = Composition({"O": 2, "Na": x, **{m: 1/len(metals) for m in metals}})
                if not same_ratio(s.composition, expected):
                    raise ValueError(f"Wrong composition for {key}")
                yield key, s, dict(system=system, x=x, e_dft=float(row["E_TMO2_eV"]))


def development():
    df, docs = load_electrodes()
    dev, mask = dev_frame(df)
    docs = [d for i, d in enumerate(docs) if not mask[i]]
    materials = {m["material_id"]: m["structure"] for m in json.loads(
        (ROOT / "clean_data/na_materials_clean.json").read_bytes())}
    for i, doc in enumerate(docs):
        structures = [resolve(doc, materials, side) for side in ("charge", "discharge")]
        yield i, doc, dev.iloc[i], structures


def main():
    fetch()
    cells, labels = {}, {}
    for key, s, row in external():
        cells[key], labels[key] = cell(s), row
    for i, doc, row, structures in development():
        if None in structures:
            continue
        for side, structure in zip(("charge", "discharge"), structures):
            key = f"dev_{i}_{side}"
            cells[key] = cell(structure)
    if len(cells) != 437 or len(labels) != 117:
        raise ValueError("Unexpected coverage. Inspect input versions.")
    (CACHE / "cells.json").write_text(json.dumps(cells, allow_nan=False))
    (CACHE / "targets.json").write_text(json.dumps(labels, allow_nan=False))
    print(f"{len(labels)} external structures and {(len(cells)-len(labels))//2} development pairs")


if __name__ == "__main__":
    main()
