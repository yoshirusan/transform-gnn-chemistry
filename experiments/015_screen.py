"""Retrospective candidate prioritization. The ranker sees only x and model energies."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.profiles import hull, compare, paired_delta

OUT = ROOT / "reports/015"
BUDGETS = (8, 12, 16, 24)
REPEATS = 500


def rank(x, energy, limit=24, even=False):
    """Return distinct positions, independent of any affine shift of formation energy."""
    x, energy = np.asarray(x, float), np.asarray(energy, float)
    if (x.shape != energy.shape or x.ndim != 1 or not np.isfinite([x, energy]).all()
            or not 2 <= limit <= len(x) or x.min() != 0 or x.max() != 1):
        raise ValueError("Expected paired finite vectors with both endpoints")
    grid = np.unique(x)
    minima = np.array([np.argmin(np.where(x == v, energy, np.inf)) for v in grid])
    chosen = [int(minima[0]), int(minima[-1])]
    relative = energy - (1-x)*energy[chosen[0]] - x*energy[chosen[1]]
    if even:
        positions = np.round(np.linspace(0, len(grid)-1, min(len(grid), limit))).astype(int)
        chosen.extend(minima[positions[1:-1]].tolist())
    else:
        while len(chosen) < limit:
            indices = sorted(chosen, key=x.__getitem__)
            gap = np.interp(x, x[indices], relative[indices]) - relative
            best = int(np.argmax(gap))
            if gap[best] < 1e-10:
                break
            chosen.append(best)
    if len(chosen) < limit:
        envelope = hull(x, relative)
        distance = relative - envelope.at(x)
        distance[chosen] = np.inf
        chosen.extend(np.argsort(np.round(distance, 10), kind="stable")[:limit-len(chosen)].tolist())
    return np.array(chosen)


def pair_endpoints(keys, ranked):
    """Post hoc sensitivity. Reserve two slots for alternate in-plane TM orderings."""
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("Non-unique structure identifiers")
    pairs = []
    for i in ranked[:2]:
        prefix, suffix = keys[i].rsplit("-elec_", 1)
        if suffix not in ("0", "1"):
            raise ValueError("Expected two Ewald-ranked transition-metal arrangements")
        pairs.append(index[f"{prefix}-elec_{1-int(suffix)}"])
    return np.array([*ranked[:2], *pairs, *(i for i in ranked[2:] if i not in pairs)])[:len(ranked)]


def randomized(x, rng):
    ends = [rng.choice(np.flatnonzero(x == v)) for v in (0, 1)]
    return np.r_[ends, rng.permutation(np.delete(np.arange(len(x)), ends))[:max(BUDGETS)-2]]


def evaluate(indices, x, labels, truth, ground):
    # Scores use only the selected DFT values. Missing jobs are counted against budget.
    valid = indices[np.isfinite(labels[indices])]
    stats = dict(successful=len(valid), recovered=int(ground[valid].sum()), total=int(ground.sum()),
                 recall=ground[valid].sum()/ground.sum())
    if 0 not in x[valid] or 1 not in x[valid]:
        return {**stats, "covered": False, "profile_mae": np.nan}
    curve = hull(x[valid], labels[valid])
    return {**stats, "covered": True, "profile_mae": compare(curve, truth)["profile_mae"]}


def main():
    data = pd.read_csv(ROOT / "reports/014/candidates.csv")
    published = set(pd.read_csv(ROOT / "reports/012/ground_states.csv").key)
    rng = np.random.default_rng(15)
    rows, ranks = [], []
    for system, frame in data[data.system.str.contains("_")].groupby("system"):
        frame = frame.sort_values("key").reset_index(drop=True)
        x = frame.x.to_numpy()
        if len(x) != 82:
            raise ValueError("Incomplete candidate set")
        methods = {m: rank(x, frame[m]) for m in ("chgnet", "mace", "mean")}
        methods["paired_endpoints"] = pair_endpoints(frame.key.tolist(), methods["mean"])
        for name, ids in methods.items():
            ranks.extend(dict(system=system, method=name, rank=k, key=frame.key[i])
                         for k, i in enumerate(ids, 1))
        random_ids = [randomized(x, rng) for _ in range(REPEATS)]
        even_ids = {n: rank(x, frame["mean"], limit=n, even=True) for n in BUDGETS}
        ground = frame.key.isin(published).to_numpy()
        labels = frame.dft.to_numpy()
        ok = np.isfinite(labels)
        truth = hull(x[ok], labels[ok])
        for n in BUDGETS:
            for name, ids in {**methods, "even": even_ids[n]}.items():
                result = evaluate(ids[:n], x, labels, truth, ground)
                rows.append(dict(system=system, method=name, budget=n, **result))
            sims = pd.DataFrame(evaluate(ids[:n], x, labels, truth, ground) for ids in random_ids)
            rows.append(dict(system=system, method="random", budget=n, **sims.mean().to_dict()))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ranks).to_csv(OUT/"rankings.csv", index=False)
    results = pd.DataFrame(rows)
    results["covered"] = results.covered.astype(float)
    results.to_csv(OUT/"systems.csv", index=False)
    summary = results.groupby(["budget","method"]).agg(
        coverage=("covered","mean"), mean_successful=("successful","mean"),
        mean_recall=("recall","mean"), hits=("recovered","sum"), total=("total","sum"),
        profile_mae=("profile_mae","mean"))
    summary.to_csv(OUT/"summary.csv")
    contrasts = []
    for n, group in results.groupby("budget"):
        table = group.pivot(index="system", columns="method", values="profile_mae")
        for method, base in [("mean", "random"), ("mean", "even"), ("paired_endpoints", "mean")]:
            diff = (table[method]-table[base]).dropna()
            stats = paired_delta(diff, 15)
            lo, hi = stats.pop("paired_interval")
            contrasts.append(dict(budget=n, method=method, baseline=base, systems=len(diff),
                                  **stats, lower=lo, upper=hi))
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv", index=False)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
