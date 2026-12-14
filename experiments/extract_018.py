"""Extract matched MPtrj trajectories and elemental sodium from the pinned public archive."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_012 import composition_key
from experiments.geometry_012 import ChunkedFile

CACHE = ROOT/"cache/018"
PREV = ROOT/"reports/012"


def extract():
    CACHE.mkdir(parents=True, exist_ok=True)
    overlap = pd.read_csv(PREV/"ground_states.csv").merge(
        pd.read_csv(PREV/"exposure.csv"), on="key", validate="1:1")
    keys = {composition_key(t.formula): t.key for t in overlap.itertuples() if t.formula_hit}
    if len(keys) != 31:
        raise ValueError("Expected 31 unique shared compositions")
    keys[composition_key("Na")] = "Na"
    pf = pq.ParquetFile(ChunkedFile())
    cols = ["nsites","volume","formula_pretty","chemsys","symmetry.symbol","symmetry.number","functional",
            "energy","cohesive_energy_per_atom","corrected_cohesive_energy_per_atom","provenance"]
    meta = pf.read(columns=cols, use_threads=False).flatten().to_pandas()
    if len(meta) != 1580484:
        raise ValueError("Wrong snapshot")
    names = {"-".join(sorted(dict(k))) for k in keys}
    candidates = meta[meta.chemsys.isin(names)].copy()
    lookup = {f: keys.get(composition_key(f)) for f in candidates.formula_pretty.unique()}
    candidates["key"] = candidates.formula_pretty.map(lookup)
    candidates = candidates.dropna(subset=["key"])
    if set(candidates.key) != set(keys.values()):
        raise ValueError(f"Missing compositions: {set(keys.values())-set(candidates.key)}")
    candidates.index.name = "frame"
    candidates.columns = [s.split(".")[-1] for s in candidates.columns]
    candidates.to_csv(CACHE/"frames.csv")
    print(len(candidates), "matching frames", flush=True)
    start, selected = 0, []
    for batch in pf.iter_batches(8192, columns=["cell","atomic_numbers","cart_coords"], use_threads=False):
        stop = start + len(batch)
        idx = candidates.index[(candidates.index >= start) & (candidates.index < stop)].to_numpy()
        if len(idx):
            selected.append(pa.Table.from_batches([batch]).take(idx-start).append_column("frame", pa.array(idx)))
        start = stop
        if start % 262144 == 0:
            print(start, flush=True)
    coords = pa.concat_tables(selected)
    if start != len(meta) or not np.array_equal(coords["frame"].to_numpy(), candidates.index):
        raise ValueError("Incomplete geometry extract")
    pq.write_table(coords, CACHE/"structures.parquet")


if __name__ == "__main__":
    extract()
