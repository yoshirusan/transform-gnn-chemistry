"""Fixed-geometry two-body PBE-D3(BJ) sensitivity. No electronic structure rerun."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ase import Atoms
from ase.units import Bohr, Hartree
from dftd3.interface import DispersionModel, RationalDampingParam

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"reports/018"


def dispersion(cell):
    d3 = DispersionModel(cell.numbers, cell.positions/Bohr, cell.cell.array/Bohr,
                         periodic=np.ones(3, dtype=bool))
    d3.set_realspace_cutoff(50.20/Bohr, 50.20/Bohr, 21.17/Bohr)
    params = RationalDampingParam(method="pbe", atm=False)
    return float(d3.get_dispersion(params, grad=False)["energy"])*Hartree


def main():
    cells = json.loads((ROOT/"cache/012/cells.json").read_text())
    archive = json.loads((ROOT/"cache/018/selected.json").read_text())
    frame = str(pd.read_csv(OUT/"sodium.csv").frame.item())
    metal = Atoms(**archive[frame], pbc=True)
    na = dispersion(metal)/len(metal)
    full = pd.read_csv(ROOT/"reports/012/external_full.csv")
    rows = []
    for r in full.itertuples():
        endpoints = []
        for key in (r.start, r.end):
            atoms = Atoms(**cells[key], pbc=True)
            units = sum(s not in ("Na","O") for s in atoms.get_chemical_symbols())
            endpoints.append(dispersion(atoms)/units)
        delta = endpoints[0]-endpoints[1]
        rows.append(dict(system=r.system, d3_empty=endpoints[0], d3_full=endpoints[1],
                         d3_bcc=na, oxide_term=delta, balanced_term=delta+na,
                         external=r.dft, minus_oxide_term=r.dft-delta,
                         minus_balanced_term=r.dft-delta-na,
                         chgnet=r.chgnet, mace=r.mace))
    data = pd.DataFrame(rows)
    data.to_csv(OUT/"dispersion.csv", index=False)
    print(data.mean(numeric_only=True).round(5))


if __name__ == "__main__":
    main()
