"""Apply frozen experiment 014 CHGNet corrections to ordered Na_xTMO2 structures."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.profiles import KNOTS, METALS, corrected_hull, hull


def identify(structure):
    if not structure.is_ordered:
        raise ValueError("Enumerate partial occupancies before scoring")
    counts = Counter(site.specie.symbol for site in structure)
    na, oxygen = counts.pop("Na", 0), counts.pop("O", 0)
    units = sum(counts.values())
    if (len(counts) not in (1, 2) or len(set(counts.values())) != 1 or
            oxygen != 2*units or na > units):
        raise ValueError("Expected Na_xTMO2 with one metal or two equimolar metals, 0 <= x <= 1")
    return "_".join(sorted(counts)), na/units


def experimental_shifts(system):
    """Return frozen offsets for the equimolar binary domain of experiment 017."""
    parents = system.split("_")
    if len(parents) != 2 or len(set(parents)) != 2 or not set(parents).issubset(METALS):
        raise ValueError("Experimental offsets require a pair of Co, Fe, Mn, Ni or Ti")
    fitted = json.loads((ROOT/"reports/017/offsets.json").read_text())["chgnet"]
    offsets = fitted["single_metal"]
    return {"chgnet_experiment": fitted["experiment"],
            "chgnet_experiment_parents": sum(offsets[m] for m in parents)/2}


def predict(groups, *, experimental=False, loading=False):
    """groups maps each system to (id, x, predicted eV per atom) tuples."""
    sodium = json.loads((ROOT/"reports/012/summary.json").read_text())["references"]["chgnet"]["eV_atom"]
    fitted = json.loads((ROOT/"reports/014/summary.json").read_text())
    if not np.array_equal(fitted["knots"], KNOTS):
        raise ValueError("Incompatible calibration")
    params = fitted["controls"]["chgnet"]
    for system, rows in groups.items():
        keys, x, per_atom = zip(*rows, strict=True)
        x = np.asarray(x)
        energy = np.asarray(per_atom)*(3+x) - sodium*x
        raw = hull(x, energy)
        # All corrections here are constant at a given loading.
        winners = {v: keys[np.argmin(np.where(x == v, energy, np.inf))] for v in set(x)}
        methods = {"chgnet": raw, "chgnet_fixed": raw.shift_voltage(params["fixed"]),
                   "chgnet_rebuilt": raw.shift_voltage(params["rebuilt"]),
                   "chgnet_curve": corrected_hull(x, energy, params["residual"])}
        if loading:
            fitted_model = json.loads((ROOT/"reports/016/models.json").read_text())["chgnet"]["loading"]
            if fitted_model["features"] != ["x", "hinge25", "hinge50", "hinge75"]:
                raise ValueError("Incompatible loading model")
            basis = np.maximum(0., KNOTS[:, None]-KNOTS[None, :-1])
            methods["chgnet_loading"] = corrected_hull(x, energy, basis @ fitted_model["coefficients"])
        if experimental:
            for method, shift in experimental_shifts(system).items():
                methods[method] = raw.shift_voltage(shift)
        for name, profile in methods.items():
            for start, end, voltage in zip(profile.x[:-1], profile.x[1:], profile.voltage, strict=True):
                yield dict(system=system, method=name, x0=start, x1=end, voltage=voltage,
                           start=winners[start], end=winners[end])


def score(path):
    import torch
    from chgnet.model import CHGNet
    from threadpoolctl import threadpool_limits

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a JSON object mapping IDs to pymatgen structures")
    cells = []
    for key, value in raw.items():
        cell = Structure.from_dict(value)
        system, x = identify(cell)
        cells.append((key, system, x, cell))
    for system in {row[1] for row in cells}:
        if not {0, 1}.issubset({x for _, s, x, _ in cells if s == system}):
            raise ValueError(f"Missing endpoint for {system}")
    torch.set_num_threads(3)
    model = CHGNet.load(model_name="0.3.0", use_device="cpu").eval()
    groups = {}
    with torch.no_grad(), threadpool_limits(limits=1, user_api="blas"):
        for i in range(0, len(cells), 8):
            batch = cells[i:i+8]
            graphs = [model.graph_converter(row[3]) for row in batch]
            values = model.predict_graph(graphs, task="e", batch_size=4)
            if isinstance(values, dict):
                values = [values]
            for (key, system, x, _), result in zip(batch, values, strict=True):
                groups.setdefault(system, []).append((key, x, float(result["e"])))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structures", type=Path, help="JSON mapping IDs to pymatgen Structure dictionaries")
    parser.add_argument("output", type=Path, help="New CSV file for voltage plateaus and structure IDs")
    parser.add_argument("--loading", action="store_true", help="Include 016 DFT loading regression")
    parser.add_argument("--experimental", action="store_true",
                        help="Include exploratory 017 measurement offsets for supported mixtures")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    rows = list(predict(score(args.structures), experimental=args.experimental, loading=args.loading))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} voltage intervals to {args.output}")


if __name__ == "__main__":
    main()
