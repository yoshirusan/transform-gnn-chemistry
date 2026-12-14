"""Screen for exposure to the MPtrj corpus. A hit does not prove training membership."""
import io
import json
import sys
from pathlib import Path

import pandas as pd
import requests
import pyarrow.parquet as pq
from pymatgen.core import Composition

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.prepare_012 import OUT, development, external

URL = "https://s3.us-east-1.amazonaws.com/materialsproject-contribs/MPtrj_2022_9/format=parquet/MPtrj-2022.9_full.parquet"
SIZE = 2446380141
ETAG = '"83b247a6f8464a69769f969013e39497-292"'


class RangeFile(io.RawIOBase):
    """Seekable view so Arrow reads just the requested columns."""
    def __init__(self):
        self.pos = 0
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos

    def read(self, n=-1):
        end = SIZE if n < 0 else min(SIZE, self.pos + n)
        if end <= self.pos:
            return b""
        span = f"{self.pos}-{end - 1}"
        r = self.session.get(URL, headers={"Range": f"bytes={span}", "If-Match": ETAG}, timeout=90)
        r.raise_for_status()
        if r.headers.get("Content-Range") != f"bytes {span}/{SIZE}" or len(r.content) != end-self.pos:
            raise ValueError("Unexpected S3 range")
        self.pos = end
        return r.content


def composition_key(formula):
    comp = Composition(formula).fractional_composition
    return tuple(sorted((el.symbol, round(n, 7)) for el, n in comp.items()))


def candidate_id(mid):
    # In these snapshots, e.g. mp-aaabfsoj and mp-bfsoj. This is an empirical
    # candidate rule, not a general MP conversion. Verify independently below.
    if mid and mid.startswith("mp-") and len(mid) == 11 and mid[3:].isalpha():
        return "mp-" + (mid[3:].lstrip("a") or "a")
    return mid


def audit():
    pf = pq.ParquetFile(RangeFile())
    mp = pf.read(columns=["provenance.material_id", "formula_pretty", "chemsys", "nsites", "volume"],
                 use_threads=False).flatten().to_pandas()
    if len(mp) != 1580484:
        raise ValueError("Unexpected MPtrj release")
    ids = set(mp["provenance.material_id"].dropna())
    targets = []
    for i, doc, row, structures in development():
        for side, structure in zip(("charge", "discharge"), structures):
            targets.append((f"dev_{i}_{side}", doc["id_" + side], doc["formula_" + side], structure))
    for key, s, _ in external():
        targets.append((key, None, s.composition.formula, s))
    systems = {"-".join(sorted(Composition(formula).as_dict())) for _, _, formula, _ in targets}
    subset = mp.loc[mp.chemsys.isin(systems)].copy()
    keys = {formula: composition_key(formula) for formula in subset.formula_pretty.dropna().unique()}
    subset["ratio"] = subset.formula_pretty.map(keys)
    by_ratio = dict(tuple(subset.groupby("ratio", sort=False)))
    rows = []
    for key, mid, formula, s in targets:
        match = by_ratio.get(composition_key(formula), subset.iloc[:0])
        candidate = candidate_id(mid)
        subset_id = match.loc[match["provenance.material_id"] == candidate] if mid else match
        row = dict(key=key, material_id=mid, formula=formula, present=s is not None,
                   id_hit=mid in ids if mid else None, candidate_id=candidate,
                   candidate_and_formula=not subset_id.empty if mid else None,
                   formula_hit=not match.empty)
        if s is not None:
            for label, candidates in [("any", match), ("candidate", subset_id)]:
                if label == "candidate" and mid is None:
                    continue
                same_size = candidates[candidates.nsites == len(s)]
                row[label + "_volume_rel_diff"] = (same_size.volume / s.volume - 1).abs().min()
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "exposure.csv", index=False)
    metadata = dict(url=URL, etag=ETAG, n_frames=len(mp), unique_ids=len(ids),
                    pyarrow=__import__("pyarrow").__version__)
    (OUT / "archive.json").write_text(json.dumps(metadata, indent=2))
    print(metadata)
    print(table.groupby(table.key.str.startswith("dev_"))[["id_hit","formula_hit","candidate_and_formula"]].sum())
    print(table.groupby(table.key.str.startswith("dev_")).any_volume_rel_diff.describe())


if __name__ == "__main__":
    audit()
