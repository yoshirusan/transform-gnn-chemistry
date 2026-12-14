"""Frozen potential inference in separate environments, without voltage labels."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/012"
MACE_HASH = "d5773bf9440e96d6eb8c598f84bd0e6369fcfa432f626a87f890e07da3c651c9"


def potential(name):
    import torch
    torch.set_num_threads(3)
    if name == "chgnet":
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
        model = CHGNet.load(model_name="0.3.0", use_device="cpu")
        model.eval()
        return CHGNetCalculator(model=model, use_device="cpu")
    path = CACHE / "mace.model"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MACE_HASH:
        raise ValueError("Unexpected MACE checkpoint")
    # Only load the pinned original checkpoint and packaged e3nn constants.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=str(path), device="cpu", default_dtype="float32")


def prototype(system, broken):
    """Fully occupied O3, hexagonal setting, with 1:1 in-plane stripes for mixtures."""
    metals = system.split("_")
    if len(metals) not in (1, 2):
        raise ValueError(system)
    a, c = 2.95, 15.9
    cell = np.array([[a, 0, 0], [-a/2, a*np.sqrt(3)/2, 0], [0, 0, c]])
    shifts = np.array([[0, 0, 0], [2/3, 1/3, 1/3], [1/3, 2/3, 2/3]])
    coords = [(t + [0, 0, z]) % 1 for t in shifts for z in (0, .5, .24, .76)]
    atoms = Atoms([metals[0], "Na", "O", "O"] * 3, scaled_positions=coords,
                  cell=cell, pbc=True).repeat((2, 1, 1))
    if len(metals) == 2:
        for i in (12, 16, 20):
            atoms[i].symbol = metals[1]
    if broken:
        atoms.set_cell(atoms.cell @ np.array([[1.04, 0, 0], [0, .98, 0],
                                              [.045, 0, 1]]), scale_atoms=True)
        atoms.rattle(stdev=.04, seed=12)
    return atoms


def relax(system, broken, calc):
    atoms = prototype(system, broken)
    atoms.calc = calc
    optimizer = BFGS(FrechetCellFilter(atoms), logfile=None, maxstep=.12)
    initial = float(atoms.get_potential_energy() / len(atoms))
    converged = optimizer.run(fmax=.05, steps=100)
    final = float(atoms.get_potential_energy() / len(atoms))
    return dict(converged=bool(converged), steps=optimizer.nsteps,
                initial_eV_atom=initial, final_eV_atom=final,
                max_force=float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
                cell=atoms.cell.array.tolist(), numbers=atoms.numbers.tolist(),
                fractional=atoms.get_scaled_positions().tolist())


def scan(calc):
    grid = np.linspace(3.7, 4.9, 61)
    energies = []
    for a in grid:
        atoms = bulk("Na", "bcc", a=a, cubic=True)
        atoms.calc = calc
        energies.append(float(atoms.get_potential_energy() / len(atoms)))
    i = np.argmin(energies)
    if i in (0, len(grid)-1):
        raise ValueError("Minimum at scan boundary")
    return dict(a_A=grid[i], eV_atom=energies[i], scan_eV_atom=energies)


def main(name, task):
    calc = potential(name)
    with threadpool_limits(limits=1, user_api="blas"):
        if task == "relax":
            # This branch consumes only metal names. No reference geometry or target energy.
            systems = set()
            for source in ("single", "double"):
                with (CACHE / f"{source}TM_hull_points.csv").open() as f:
                    systems.update(row.get("tm") or row["tm_pair"] for row in csv.DictReader(f))
            results = {}
            for system in sorted(systems):
                results[system] = [relax(system, broken, calc) for broken in (False, True)]
                print(system, [(r["steps"], r["converged"]) for r in results[system]], flush=True)
        elif name == "chgnet":
            # Use the same energy-only batching and metal reference as experiment 011.
            import sys
            sys.path.insert(0, str(ROOT))
            from endpoints import predict_energies
            from pymatgen.core import Structure
            raw = json.loads((CACHE / "cells.json").read_text())
            cells = [Structure(d["cell"], d["numbers"], d["scaled_positions"]) for d in raw.values()]
            results = {"reference": scan(calc),
                       "energies": dict(zip(raw, predict_energies(cells).tolist(), strict=True))}
        else:
            results = {"reference": scan(calc), "energies": {}}
            for i, (key, payload) in enumerate(json.loads((CACHE / "cells.json").read_text()).items()):
                atoms = Atoms(**payload, pbc=True)
                atoms.calc = calc
                results["energies"][key] = atoms.get_potential_energy() / len(atoms)
                if i % 100 == 0:
                    print(name, i, flush=True)
    (CACHE / f"{name}_{task}.json").write_text(json.dumps(results, allow_nan=False, default=float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["chgnet", "mace"])
    parser.add_argument("task", choices=["relax", "score"])
    args = parser.parse_args()
    main(args.model, args.task)
