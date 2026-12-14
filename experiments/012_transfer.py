"""Compare frozen potentials on development pairs and independent DFT reactions."""
import hashlib
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from endpoints import insertion_energy
from experiments.prepare_012 import CACHE, OUT, ROOT, HASHES, REVISION, development

DFT_NA = -1.31
MODELS = ("chgnet", "mace")
ESTIMATES = (*MODELS, "mean")


def voltage(x0, x1, E0, E1, sodium):
    """Energies normalized per TMO2. One electron per inserted sodium."""
    if x1 <= x0:
        raise ValueError("Expected increasing Na content")
    return sodium - (E1 - E0) / (x1 - x0)


def interval(delta, labels):
    systems, idx = np.unique(labels, return_inverse=True)
    rng = np.random.default_rng(12)
    samples = rng.integers(len(systems), size=(10000, len(systems)))
    total = np.bincount(idx, weights=delta)[samples].sum(axis=1)
    counts = np.bincount(idx)[samples].sum(axis=1)
    return np.quantile(total / counts, [.025, .975]).tolist()


def summarize(frame, columns=ESTIMATES):
    results = {}
    for name in columns:
        scored = frame.loc[frame[name].notna()]
        if scored.empty:
            results[name] = {"n": 0}
            continue
        err = scored[name] - scored.dft
        delta = err.abs() - (scored.chgnet - scored.dft).abs()
        results[name] = dict(n=len(scored), systems=scored.system.nunique(),
                             mae=err.abs().mean(), bias=err.mean(), rmse=np.sqrt((err**2).mean()),
                             macro_mae=err.abs().groupby(scored.system).mean().mean(),
                             delta_vs_chgnet=delta.mean(),
                             interval_vs_chgnet=interval(delta, scored.system))
    return results


def paired_dev(scores):
    old = pd.read_csv(ROOT / "reports/011/dev_oof.csv")
    rows = []
    for i, doc, record, (ch, dis) in development():
        if ch is None or dis is None:
            continue
        a, b = f"dev_{i}_charge", f"dev_{i}_discharge"
        row = dict(system=record.chemsys, formula=record.battery_formula, start=a, end=b,
                   dft=record.average_voltage)
        for model, result in scores.items():
            e = result["energies"]
            row[model] = result["reference"]["eV_atom"] - insertion_energy(
                ch.composition, dis.composition, e[a], e[b])
        if old.loc[i, "id_charge"] != doc["id_charge"] or old.loc[i, "id_discharge"] != doc["id_discharge"]:
            raise ValueError("Experiment 011 row mismatch")
        row["chgnet_011"] = old.loc[i, "balanced_r0"]
        row["mean"] = (row["chgnet"] + row["mace"]) / 2
        rows.append(row)
    return pd.DataFrame(rows)


def ground_states(scores):
    table = pd.DataFrame.from_dict(json.loads((CACHE / "targets.json").read_text()), orient="index")
    for name, result in scores.items():
        # One TMO2 at loading x contains 3 + x atoms. The CSV already normalizes DFT.
        table[name] = table.index.map(result["energies"]) * (3 + table.x)
    if table.isna().any().any():
        raise ValueError("Missing ground-state predictions")
    return table.sort_values(["system", "x"])


def reaction(start, end, scores):
    row = dict(system=start.system, start=start.name, end=end.name, x0=start.x, x1=end.x,
               dft=voltage(start.x, end.x, start.e_dft, end.e_dft, DFT_NA))
    for name, result in scores.items():
        row[name] = voltage(start.x, end.x, start[name], end[name], result["reference"]["eV_atom"])
    row["mean"] = (row["chgnet"] + row["mace"]) / 2
    return row


def reactions(states, scores, relaxed):
    full, steps = [], []
    for system, points in states.groupby("system"):
        first, last = points.iloc[0], points.iloc[-1]
        if first.x != 0 or last.x != 1:
            raise ValueError(f"Incomplete range for {system}")
        row = reaction(first, last, scores)
        for name, result in scores.items():
            starts = relaxed[name][system]
            converged = [s["final_eV_atom"] for s in starts if s["converged"]]
            row[name + "_converged"] = len(converged)
            for kind, energy in (("ideal", starts[0]["initial_eV_atom"]),
                                 ("generated", min(converged, default=np.nan))):
                row[f"{name}_{kind}"] = voltage(0, 1, first[name], 4 * energy,
                                                 result["reference"]["eV_atom"])
        for kind in ("ideal", "generated"):
            row[f"mean_{kind}"] = (row[f"chgnet_{kind}"] + row[f"mace_{kind}"]) / 2
        full.append(row)
        for i in range(1, len(points)):
            steps.append(reaction(points.iloc[i-1], points.iloc[i], scores))
    return pd.DataFrame(full), pd.DataFrame(steps)


def reference_sensitivity(full, states):
    """Post hoc. Change the DFT endpoint energies only, keeping Na reference fixed."""
    energies = {}
    for name in ("singleTM_w_exp_2nd_relax.csv", "doubleTM_dft_2nd_relax_summary.csv"):
        with (CACHE / name).open() as f:
            for row in csv.DictReader(f):
                key = "-".join(row[k] for k in ("phase", "ordering", "tm", "tm_pair", "elec") if k in row)
                if key not in states.index or row["converged"] != "True":
                    continue
                if key in energies:
                    raise ValueError(f"Duplicate relaxation {key}")
                energies[key] = float(row["energy_per_atom_eV"]) * (3 + states.loc[key, "x"])
    comparison = full[["system", "start", "end", "dft", *ESTIMATES]].copy()
    comparison["dft_second_relax"] = DFT_NA + comparison.start.map(energies) - comparison.end.map(energies)
    comparison["shift"] = comparison.dft_second_relax - comparison.dft
    comparison.to_csv(OUT / "reference_sensitivity.csv", index=False)
    subset = comparison.dropna()
    return dict(shift_mean=subset["shift"].mean(),
                second_relax=summarize(subset.assign(dft=subset.dft_second_relax)))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    scores = {m: json.loads((CACHE / f"{m}_score.json").read_text()) for m in MODELS}
    relaxed = {m: json.loads((CACHE / f"{m}_relax.json").read_text()) for m in MODELS}
    states = ground_states(scores)
    full, steps = reactions(states, scores, relaxed)
    dev = paired_dev(scores)
    geometry = pd.read_csv(OUT / "geometry.csv").set_index("key")
    formulas = pd.read_csv(OUT / "exposure.csv").set_index("key")
    if not geometry.index.is_unique or not formulas.index.is_unique:
        raise ValueError("Duplicate audit keys")
    expected = set(states.index) | set(dev.start) | set(dev.end)
    if set(geometry.index) != expected or not expected.issubset(formulas.index):
        raise ValueError("Archive audit does not cover the scored structures")
    for df in (dev, full, steps):
        for field, series in (("geometry_hits", geometry.same_cell), ("formula_hits", formulas.formula_hit)):
            df[field] = df.start.map(series).astype(int) + df.end.map(series).astype(int)
    if (len(full), len(steps), len(dev)) != (17, 100, 160):
        raise ValueError("Check reaction coverage")
    states.to_csv(OUT / "ground_states.csv", index_label="key")
    for filename, df in [("external_full", full), ("external_steps", steps), ("dev_pairs", dev)]:
        df.to_csv(OUT / f"{filename}.csv", index=False)
    (OUT / "relaxations.json").write_text(json.dumps(relaxed, indent=2))
    columns = [*ESTIMATES, *(f"{m}_{k}" for k in ("ideal", "generated") for m in ESTIMATES)]
    metrics = dict(dev_pairs=summarize(dev), external_full=summarize(full, columns),
                   external_steps=summarize(steps))
    sensitivity = reference_sensitivity(full, states)
    # Matched contrast: only the source of the sodiated geometry changes.
    for m in ESTIMATES:
        paired = full.dropna(subset=[m + "_generated"])
        delta = (paired[m + "_generated"] - paired.dft).abs() - (paired[m] - paired.dft).abs()
        metrics["external_full"][m + "_generated"].update(
            change_from_known=delta.mean(), change_interval=interval(delta, paired.system))
    sources = ["012_protocol.md", "prepare_012.py", "oxide_models.py", "012_transfer.py",
               "audit_012.py", "geometry_012.py"]
    metadata = dict(revision=REVISION, inputs=HASHES, sodium_dft=DFT_NA,
                    exploratory_reference_sensitivity=sensitivity,
                    dev_by_geometry_hits={str(k): summarize(group)
                                          for k, group in dev.groupby("geometry_hits")},
                    references={n: v["reference"] for n, v in scores.items()},
                    code={s: hashlib.sha256((ROOT / "experiments" / s).read_bytes()).hexdigest()
                          for s in sources},
                    max_diff_vs_011=float((dev.chgnet-dev.chgnet_011).abs().max()),
                    metrics=metrics)
    (OUT / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    for task, values in metrics.items():
        print(task, pd.DataFrame(values).T[["n","mae","bias","rmse","delta_vs_chgnet"]])


if __name__ == "__main__":
    main()
