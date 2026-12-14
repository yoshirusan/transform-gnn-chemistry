"""Score candidate structures alone, including metastable orderings. No DFT energies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from threadpoolctl import threadpool_limits
import torch

from oxide_models import CACHE, ROOT, potential

OUT = ROOT / "reports/014"


def atoms(raw):
    if any(len(s["species"]) != 1 or s["species"][0]["occu"] != 1 for s in raw["sites"]):
        raise ValueError("Expected ordered sites")
    return Atoms([s["species"][0]["element"] for s in raw["sites"]],
                 cell=raw["lattice"]["matrix"], pbc=True,
                 scaled_positions=[s["abc"] for s in raw["sites"]])


def score(name):
    torch.set_num_threads(3)
    if name == "chgnet":
        from chgnet.model import CHGNet
        from pymatgen.core import Structure
        model = CHGNet.load(model_name="0.3.0", use_device="cpu").eval()

        def predict(batch):
            graphs = [model.graph_converter(Structure.from_dict(raw)) for raw in batch]
            values = model.predict_graph(graphs, task="e", batch_size=4)
            return [float(v["e"]) for v in ([values] if isinstance(values, dict) else values)]
    else:
        calc = potential("mace")
        model = calc.models[0].eval()

        def predict(batch):
            results = []
            for raw in batch:
                cell = atoms(raw)
                data = calc._atoms_to_batch(cell).to_dict()
                out = model(data, training=False, compute_force=False, compute_stress=False)
                results.append(float(out["energy"].item()) / len(cell))
            return results

    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{name}_candidates.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", name + "_eV_atom"])
        for kind, digest in [
            ("single", "1615e00bc50aa2ca6d0407502abf7e7167d298c4aa898eaea083749b1d07c4bb"),
            ("double", "51a0a9924bcd06a74bddf5295d6a507f543bbea46d76d6271a85253011f37a49")
        ]:
            data = (CACHE / f"{kind}TM_structures.json").read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Unexpected structure archive")
            structures = list(json.loads(data).items())
            for start in range(0, len(structures), 8):
                keys, cells = zip(*structures[start:start+8])
                energies = predict(cells)
                if not np.isfinite(energies).all():
                    raise ValueError(f"Nonfinite prediction in {keys}")
                writer.writerows(zip(keys, energies, strict=True))
                if start % 160 == 0:
                    print(name, kind, start, flush=True)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["chgnet", "mace"])
    with torch.no_grad(), threadpool_limits(limits=1, user_api="blas"):
        score(parser.parse_args().model)
