"""Single-point model voltages on the selected MPtrj archive geometries."""
import argparse
import json
from pathlib import Path
from ase import Atoms
from threadpoolctl import threadpool_limits
import numpy as np
from oxide_models import potential

CACHE = Path(__file__).resolve().parents[1]/"cache/018"
OUT = Path(__file__).resolve().parents[1]/"reports/018"


def main(model):
    calc = potential(model)
    values = {}
    cells = json.loads((CACHE/"selected.json").read_text())
    with threadpool_limits(limits=1, user_api="blas"):
        for key, cell in cells.items():
            atoms = Atoms(**cell, pbc=True)
            atoms.calc = calc
            values[key] = float(atoms.get_potential_energy())/len(atoms)
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Nonfinite energies")
    (OUT/f"{model}.json").write_text(json.dumps(values))
    print(model, len(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["chgnet","mace"])
    main(parser.parse_args().model)
