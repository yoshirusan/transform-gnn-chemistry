"""Compare calibration targets using identical sodium windows and frozen hulls."""
from importlib import import_module
from itertools import permutations
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.profiles import METALS, compare, compare_measurement, paired_delta

study = import_module("experiments.014_profiles")
OUT = ROOT/"reports/017"
SOURCES = ("full_dft", "window_dft", "experiment")


def fit_offsets(calibrants, observations):
    """Only single-metal profiles are accepted, including for the DFT control."""
    if set(calibrants) != set(METALS) or set(observations) != set(METALS):
        raise ValueError("Supply exactly the five single-metal systems")
    rows = []
    for metal in METALS:
        profiles = calibrants[metal]
        obs = observations[metal]
        truth = profiles["dft"]
        for name in (*study.MODELS, "dft"):
            raw = profiles[name]
            scores = compare_measurement(raw, obs.x, obs.voltage)
            lo, hi = scores["x_min"], scores["x_max"]
            rows.append(dict(system=metal, model=name, x_min=lo, x_max=hi,
                             full_dft=-compare(raw, truth)["mean_error"],
                             window_dft=-compare(raw, truth, lo, hi)["mean_error"],
                             experiment=-scores["mean_error"]))
    return pd.DataFrame(rows)


def offsets_for_pair(controls, system):
    parents = system.split("_")
    if (len(set(parents)) != 2 or len(parents) != 2 or not set(parents).issubset(METALS)
            or set(controls.index) != set(METALS) or len(controls) != 5):
        raise ValueError("Expected a pair and five unique calibrants")
    offsets = {"raw": 0.}
    for key in SOURCES:
        offsets[key] = controls[key].mean()
        if key != "full_dft":
            offsets[key+"_parents"] = controls.loc[parents, key].mean()
        for metal in METALS:
            offsets[key+"_omit_"+metal] = controls.drop(metal)[key].mean()
    return offsets


def score(profiles, observations, controls):
    rows = []
    for system, obs in observations.items():
        if "_" not in system:
            continue
        truth = profiles[system]["dft"]
        for name, data in controls.groupby("model"):
            shifts = offsets_for_pair(data.set_index("system"), system)
            for method, offset in shifts.items():
                p = profiles[system][name].shift_voltage(offset)
                stats = compare_measurement(p, obs.x, obs.voltage)
                dft = compare(p, truth, stats["x_min"], stats["x_max"])
                rows.append(dict(system=system, model=name, method=method, offset=offset,
                                 matched_dft_mae=dft["profile_mae"], **stats))
    return pd.DataFrame(rows)


def parent_baseline(profiles, observations, controls):
    """Post hoc measured-parent control on the intersection of three curve domains."""
    rows = []
    for system, mixture in observations.items():
        if "_" not in system:
            continue
        a, b = (observations[m] for m in system.split("_"))
        curves = (a, b, mixture)
        lo = max(0., *(t.x.min() for t in curves))
        hi = min(1., *(t.x.max() for t in curves))
        if hi <= lo:
            raise ValueError(f"No common sodium window for {system}")
        x = np.unique(np.r_[lo, hi, *(t.x for t in curves)])
        x = x[(x >= lo) & (x <= hi)]
        va, vb, obs = (np.interp(x, t.x, t.voltage) for t in curves)
        delta = (va+vb)/2-obs
        # Add all zero crossings before integrating the piecewise linear absolute error.
        idx = np.where(delta[:-1]*delta[1:] < 0)[0]
        roots = x[idx]-delta[idx]*np.diff(x)[idx]/np.diff(delta)[idx]
        grid = np.union1d(x, roots)
        values = np.abs(np.interp(grid, x, delta))
        error = np.dot(np.diff(grid), (values[1:]+values[:-1])/2)/(hi-lo)
        record = dict(system=system, x_min=lo, x_max=hi, parent_mean=error)
        for model in (*study.MODELS, "dft"):
            params = controls[controls.model == model].set_index("system")
            shifts = offsets_for_pair(params, system)
            for method in ("raw", "experiment", "experiment_parents"):
                p = profiles[system][model].shift_voltage(shifts[method])
                record[f"{model}_{method}"] = compare_measurement(p, x, obs)["profile_mae"]
        rows.append(record)
    return pd.DataFrame(rows)


def rearrange(profiles, observations, controls):
    """Post hoc control. Reassign the five offsets globally, preserving shared metals."""
    rows = []
    for name, data in controls.groupby("model"):
        shifts = data.set_index("system").experiment
        for assignment in permutations(METALS):
            mapping = dict(zip(METALS, assignment, strict=True))
            errors = []
            for system, obs in observations.items():
                if "_" in system:
                    a, b = system.split("_")
                    shift = (shifts[mapping[a]]+shifts[mapping[b]])/2
                    curve = profiles[system][name].shift_voltage(shift)
                    errors.append(compare_measurement(curve, obs.x, obs.voltage)["profile_mae"])
            rows.append(dict(model=name, assignment="_".join(assignment), original=assignment == METALS,
                             profile_mae=np.mean(errors)))
    return pd.DataFrame(rows)


def summarize(results):
    metrics, contrasts = [], []
    for model, rows in results.groupby("model"):
        table = rows.pivot(index="system", columns="method", values="profile_mae")
        if len(table) != 6 or table.isna().any().any():
            raise ValueError("Incomplete mixture window comparison")
        for method, scores in rows.groupby("method"):
            metrics.append(dict(model=model, method=method, n=len(scores),
                                profile_mae=scores.profile_mae.mean(),
                                mean_voltage_mae=scores.mean_voltage_ae.mean(),
                                matched_dft_mae=scores.matched_dft_mae.mean(),
                                bias=scores.mean_error.mean()))
        for method, baseline in [("experiment", "window_dft"), ("experiment", "raw"),
                                  ("experiment", "full_dft"), ("window_dft", "full_dft"),
                                  ("experiment_parents", "window_dft_parents"),
                                  ("experiment_parents", "raw"),
                                  ("experiment_parents", "experiment")]:
            delta = table[method]-table[baseline]
            stats = paired_delta(delta, 17)
            lo, hi = stats.pop("paired_interval")
            leave_out = (delta.sum()-delta)/(len(delta)-1)
            contrasts.append(dict(model=model, method=method, baseline=baseline,
                                  **stats, lower=lo, upper=hi, omit_min=leave_out.min(),
                                  omit_max=leave_out.max()))
    return pd.DataFrame(metrics), pd.DataFrame(contrasts)


def main():
    study.fetch()
    data = pd.read_csv(study.OUT/"candidates.csv")
    profiles, _ = study.build_profiles(data)
    observations = {s: study.measured(s, f) for s, f in study.MANIFEST["curves"].items()}
    controls = fit_offsets({m: profiles[m] for m in METALS}, {m: observations[m] for m in METALS})
    results = score(profiles, observations, controls)
    summary, contrasts = summarize(results)
    frozen = {model: {**{k: group[k].mean() for k in SOURCES},
                      "single_metal": group.set_index("system").experiment.to_dict()}
              for model, group in controls.groupby("model")}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [("controls", controls), ("systems", results), ("metrics", summary),
                        ("contrasts", contrasts), ("permutations", rearrange(profiles, observations, controls)),
                        ("common_support", parent_baseline(profiles, observations, controls))]:
        frame.to_csv(OUT/(name+".csv"), index=False)
    (OUT/"offsets.json").write_text(json.dumps(frozen, indent=2, allow_nan=False))
    print(summary[~summary.method.str.contains("omit")].round(4).to_string(index=False))
    print(contrasts[contrasts.model == "chgnet"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
