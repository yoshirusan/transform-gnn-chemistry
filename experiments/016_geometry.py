"""Test geometry-based energy correction against experiment 014 on the same systems."""
from importlib import import_module
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.coordination import DESIGNS, describe, predict_energy, reference, tune
from experiments.profiles import METALS, compare, compare_measurement, hull, paired_delta

study = import_module("experiments.014_profiles")
OUT = ROOT/"reports/016"


def structures():
    for kind in ("single", "double"):
        name = kind+"TM_structures.json"
        raw = (study.CACHE/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != study.HASHES[name]:
            raise ValueError("Unexpected structure file")
        for key, cell in json.loads(raw).items():
            yield dict(key=key, **describe(Structure.from_dict(cell)))


def evaluate(data, models):
    rows = []
    for system, frame in data.groupby("system"):
        if system in METALS:
            continue
        truth = reference(frame)
        file = study.MANIFEST["curves"].get(system)
        measured = study.measured(system, file) if file else None
        for variant in DESIGNS:
            energies = {m: predict_energy(frame, m, variant, models[m][variant]["coefficients"])
                        for m in models}
            energies["mean"] = (energies["chgnet"]+energies["mace"])/2
            for name, scores in energies.items():
                curve = hull(frame.x, scores)
                fields = dict(system=system, method=f"{name}_{variant}")
                rows.append(dict(**fields, target="dft", **compare(curve, truth)))
                if measured is not None:
                    values = compare_measurement(curve, measured.x, measured.voltage)
                    rows.append(dict(**fields, target="measurement", **values))
    return pd.DataFrame(rows)


def summarize(results):
    metrics, contrasts = [], []
    for target, new in results.groupby("target"):
        past = pd.read_csv(study.OUT/f"{target}_comparison.csv")
        rows = pd.concat([new, past], ignore_index=True)
        rows = rows[rows.system.str.contains("_")]
        table = rows.pivot(index="system", columns="method", values="profile_mae")
        if table.isna().any().any() or len(table) != (10 if target == "dft" else 6):
            raise ValueError("Mismatched pairs")
        for name, group in rows.groupby("method"):
            metrics.append(dict(target=target, method=name, systems=len(group),
                                profile_mae=group.profile_mae.mean(),
                                mean_voltage_mae=group.mean_voltage_ae.mean(), bias=group.mean_error.mean()))
        for model in study.MODELS:
            method = model+"_geometry"
            for base in ("curve", "fixed", "linear", "loading", "length", "distortion"):
                baseline = model+"_"+base
                delta = table[method]-table[baseline]
                stats = paired_delta(delta, 16)
                low, high = stats.pop("paired_interval")
                omit = {"without_"+m: delta[~delta.index.str.contains(m)].mean() for m in METALS}
                contrasts.append(dict(target=target, method=method, baseline=baseline, **stats,
                                      lower=low, upper=high, **omit))
    return pd.DataFrame(metrics), pd.DataFrame(contrasts)


def main():
    study.fetch()
    data = study.candidates()
    features = pd.DataFrame(structures())
    data = data.merge(features, on="key", validate="1:1", how="left")
    if data.bond_mean.isna().any():
        raise ValueError("Incomplete geometry coverage")
    calibrants = data[data.system.isin(METALS)]
    models, folds = {}, []
    for model in ("chgnet", "mace"):
        models[model] = {}
        for variant in DESIGNS:
            models[model][variant], val = tune(calibrants, model, variant)
            folds.extend(val)
    results = evaluate(data, models)
    metrics, contrasts = summarize(results)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, frame in [("features", features), ("folds", pd.DataFrame(folds)),
                        ("systems", results), ("metrics", metrics), ("contrasts", contrasts)]:
        frame.to_csv(OUT/(name+".csv"), index=False)
    (OUT/"models.json").write_text(json.dumps(models, indent=2, allow_nan=False))
    print(metrics.pivot(index="method", columns="target", values="profile_mae").round(4))
    print(contrasts[contrasts.method == "chgnet_geometry"].iloc[:, :7].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
