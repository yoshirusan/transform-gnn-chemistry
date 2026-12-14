"""Confirm same-cell geometry matches by species and periodic site assignment.

Streams the relevant columns of the public MPtrj Parquet archive (~1.2 GB).
No material IDs are needed for this stricter screen.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pymatgen.core import Structure
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_012 import RangeFile, OUT
from experiments.prepare_012 import CACHE

TOL = 1e-3


class ChunkedFile(RangeFile):
    def read(self, n=-1):
        if n <= 16_000_000:
            return super().read(n)
        start = self.pos
        def part(offset):
            for retry in range(3):
                try:
                    with RangeFile() as f:
                        f.seek(start + offset)
                        return f.read(min(16_000_000, n - offset))
                except OSError:
                    if retry == 2:
                        raise
        with ThreadPoolExecutor(4) as pool:
            data = b"".join(pool.map(part, range(0, n, 16_000_000)))
        self.pos += len(data)
        return data


def same_cell(target, cell, numbers, xyz):
    if sorted(numbers) != sorted(target.atomic_numbers):
        return False
    if np.max(np.abs(target.lattice.matrix - cell)) > TOL:
        return False
    frac = target.lattice.get_fractional_coords(xyz)
    distances = target.lattice.get_all_distances(target.frac_coords, frac)
    distances[np.not_equal.outer(target.atomic_numbers, numbers)] = np.inf
    return bool(distances[linear_sum_assignment(distances)].max() <= TOL)


def main():
    raw = json.loads((CACHE / "cells.json").read_text())
    targets = {k: Structure(v["cell"], v["numbers"], v["scaled_positions"]) for k, v in raw.items()}
    volume_keys = {}
    for key, s in targets.items():
        volume_keys.setdefault((len(s), round(s.volume, 4)), []).append(key)
    seen = {}
    pf = pq.ParquetFile(ChunkedFile())
    columns = ["nsites", "volume", "cell", "atomic_numbers", "cart_coords", "provenance.material_id"]
    offset = 0
    for batch in pf.iter_batches(batch_size=8192, columns=columns, use_threads=False):
        sizes, volumes = batch.column(0).to_numpy(), batch.column(1).to_numpy()
        for i, pair in enumerate(zip(sizes, np.round(volumes, 4))):
            for key in volume_keys.get(pair, ()):
                if key in seen:
                    continue
                if same_cell(targets[key], *(batch.column(j)[i].as_py() for j in (2, 3, 4))):
                    seen[key] = (batch.column(5)[i].as_py()["material_id"], offset + i)
        if offset % 131072 == 0:
            print(offset, len(seen), flush=True)
        offset += len(batch)
    if offset != 1580484:
        raise ValueError("Incomplete archive read")
    pd.DataFrame([dict(key=k, same_cell=k in seen, archive_id=seen.get(k, (None, None))[0],
                       frame=seen.get(k, (None, None))[1]) for k in targets]).to_csv(
        OUT / "geometry.csv", index=False)
    print(f"Matched {len(seen)} / {len(targets)}")


if __name__ == "__main__":
    main()
