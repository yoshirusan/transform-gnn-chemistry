"""Decompose matched voltage gaps and test ranking at fixed chemistry and loading."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"reports/018"
PREV = ROOT/"reports/012"
MODELS = ("chgnet", "mace")


def shared_intervals(data, refs):
    """Adjacent shared compositions only. They can skip external hull vertices."""
    rows = []
    for (mode, system), group in data.groupby(["mode","system"]):
        ordered = group.sort_values("x").to_dict("records")
        for a, b in zip(ordered, ordered[1:]):
            values = {name: ref+(a[name]-b[name])/(b["x"]-a["x"]) for name, ref in refs.items()}
            rows.append(dict(mode=mode, system=system, start=a["key"], end=b["key"],
                             x0=a["x"], x1=b["x"], **values, workflow_gap=values["mp"]-values["e_dft"]))
    return pd.DataFrame(rows)


def compare_states():
    info = json.loads((PREV/"summary.json").read_text())
    sodium = pd.read_csv(OUT/"sodium.csv").iloc[0]
    data = pd.read_csv(OUT/"selection.csv").merge(
        pd.read_csv(PREV/"ground_states.csv"), on=["key","system","x"], validate="m:1")
    data["mp_minus_external"] = data.mp-data.e_dft
    refs = {"mp": sodium.mp, "all_step_min": sodium.mp, "e_dft": info["sodium_dft"],
            "adjusted": sodium.mp+sodium.compatibility}
    data["adjusted"] = data.mp+data.compatibility
    for name in MODELS:
        scores = json.loads((OUT/f"{name}.json").read_text())
        data[name+"_on_mp"] = data.frame.astype(str).map(scores)*data.atoms_per_unit
        refs[name] = refs[name+"_on_mp"] = info["references"][name]["eV_atom"]
    if not np.isfinite(data[list(refs)]).all().all():
        raise ValueError("Missing comparison energy")
    data.to_csv(OUT/"energies.csv", index=False)
    shared_intervals(data, refs).to_csv(OUT/"intervals.csv", index=False)
    rows = []
    for (mode, system), frame in data.groupby(["mode","system"]):
        ordered = frame.sort_values("x")
        if len(ordered) < 2:
            continue
        a, b = ordered.iloc[0], ordered.iloc[-1]
        voltages = {name: ref+(a[name]-b[name])/(b.x-a.x) for name, ref in refs.items()}
        row = dict(mode=mode, system=system, start=a.key, end=b.key, x0=a.x, x1=b.x,
                   full=a.x == 0 and b.x == 1,
                   volume_gap=max(abs(a.volume_ratio-1), abs(b.volume_ratio-1)),
                   **voltages)
        row["workflow_gap"] = row["mp"] - row["e_dft"]
        for name in MODELS:
            row[name+"_archive_gap"] = row[name+"_on_mp"] - row["mp"]
            row[name+"_geometry_gap"] = row[name] - row[name+"_on_mp"]
            row[name+"_external_gap"] = row[name] - row["e_dft"]
        rows.append(row)
    return pd.DataFrame(rows)


def ranking_metrics(prediction, target):
    prediction, target = np.asarray(prediction, float), np.asarray(target, float)
    if (prediction.shape != target.shape or target.ndim != 1 or len(target) < 2
            or not np.isfinite([prediction,target]).all()):
        raise ValueError("Expected two aligned finite vectors with competing configurations")
    i, j = np.triu_indices(len(target), 1)
    gap = target[i]-target[j]
    usable = np.abs(gap) > .010
    correct = np.sign((prediction[i]-prediction[j])[usable]*gap[usable])
    regret = 1000*(target-target.min())
    winners = prediction == prediction.min()
    return dict(regret_meV=regret[winners].mean(), random_meV=regret.mean(),
                pairs=int(usable.sum()), accuracy=(1+correct.mean())/2 if len(correct) else np.nan,
                within10=(regret[winners] <= 10).mean())


def ranking(data):
    rows = []
    for (system, x), frame in data[data.usable].groupby(["system","x"]):
        if len(frame) < 2:
            continue
        for model in (*MODELS, "mean"):
            rows.append(dict(system=system, x=x, model=model, candidates=len(frame),
                             **ranking_metrics(frame[model], frame.dft)))
    return pd.DataFrame(rows)


def main():
    voltages = compare_states()
    voltages.to_csv(OUT/"voltages.csv", index=False)
    full = voltages[voltages.full]
    results = []
    for label, subset in [("formula",full[full["mode"]=="formula"]),
                          ("structure",full[full["mode"]=="structure"]),
                          ("volume10",full[(full["mode"]=="structure") & (full.volume_gap <= .10)])]:
        for col in [c for c in subset if c.endswith("_gap") and c != "volume_gap"]:
            series = subset[col]
            results.append(dict(selection=label, comparison=col, n=len(series), signed=series.mean(),
                                mae=series.abs().mean(), low=series.min(), high=series.max(),
                                omit_min=((series.sum()-series)/(len(series)-1)).min(),
                                omit_max=((series.sum()-series)/(len(series)-1)).max()))
    stats = pd.DataFrame(results)
    stats.to_csv(OUT/"gaps.csv", index=False)
    print(stats.round(4).to_string(index=False))
    groups = ranking(pd.read_csv(ROOT/"reports/014/candidates.csv"))
    groups.to_csv(OUT/"ordering.csv", index=False)
    systems = groups.groupby(["system","model"]).agg(
        groups=("x","size"), candidates=("candidates","sum"), pairs=("pairs","sum"),
        rankable=("accuracy","count"), accuracy=("accuracy","mean"), within10=("within10","mean"),
        regret_meV=("regret_meV","mean"), random_meV=("random_meV","mean")).reset_index()
    systems.to_csv(OUT/"ordering_systems.csv", index=False)
    print(systems.groupby("model").mean(numeric_only=True).round(4).to_string())
    print(systems.groupby("model")[["groups","candidates","pairs","rankable"]].sum())
    # Compare four binary partners holding one constituent metal fixed.
    binary = pd.read_csv(PREV/"external_full.csv")
    binary = binary[binary.system.str.contains("_")]
    ranks = []
    for metal in sorted(set("_".join(binary.system).split("_"))):
        subset = binary[binary.system.str.split("_").map(lambda pair: metal in pair)]
        for model in (*MODELS, "mean"):
            ranks.append(dict(metal=metal, model=model, n=len(subset),
                              rho=spearmanr(subset[model], subset.dft).statistic,
                              best_dft=subset.loc[subset.dft.idxmax(),"system"],
                              best_pred=subset.loc[subset[model].idxmax(),"system"]))
    pd.DataFrame(ranks).to_csv(OUT/"partner_ranks.csv", index=False)


if __name__ == "__main__":
    main()
