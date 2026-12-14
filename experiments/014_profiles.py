"""Predict phase boundaries and voltage profiles from the full configuration pool."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pymatgen.core import Composition
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.profiles import (KNOTS, METALS, paired_delta, average_profiles, calibrate,
                                  compare, compare_measurement, corrected_hull, hull)

OUT = ROOT / "reports/014"
LOCAL = ROOT / "cache/014"
PREV = ROOT / "reports/012"
CACHE = ROOT / "cache/012"
PREVIOUS = json.loads((PREV/"summary.json").read_text())
REVISION, HASHES = PREVIOUS["revision"], PREVIOUS["inputs"]
SOURCE = f"https://raw.githubusercontent.com/caneparesearch/project_NLO_DFT/{REVISION}/data/"
MANIFEST = json.loads(Path(__file__).with_name("profile_sources.json").read_text())
MODELS = ("chgnet", "mace", "mean")
CAPACITY = {"Co", "Ti", "Mn_Fe"}


def fetch():
    if MANIFEST["revision"] != REVISION:
        raise ValueError("Inconsistent source versions")
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name, digest in MANIFEST["sha256"].items():
        path = LOCAL/name
        if not path.exists():
            prefix = "experiments/" if name in MANIFEST["curves"].values() else ""
            r = requests.get(SOURCE + prefix + name, timeout=60)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != digest:
                raise ValueError(name)
            path.write_bytes(r.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed: {name}")


def candidates():
    rows = []
    for kind, file in [("single", "singleTM_tighter_conv.csv"), ("double", "doubleTM_dft_tighter.csv")]:
        name = kind+"TM_structures.json"
        data = (CACHE/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise ValueError(name)
        structures = json.loads(data)
        with (LOCAL/file).open() as handle:
            for row in csv.DictReader(handle):
                key = "-".join(row[k] for k in ("phase", "ordering", "tm", "tm_pair", "elec") if k in row)
                system = row.get("tm") or row["tm_pair"]
                sites = structures[key]["sites"]
                symbols = [s["species"][0]["element"] for s in sites]
                metals = system.split("_")
                units = sum(symbols.count(m) for m in metals)
                x = symbols.count("Na") / units
                if (symbols.count("O") != units*2 or len(sites) != 3*units + symbols.count("Na")
                        or len({symbols.count(m) for m in metals}) != 1 or not 0 <= x <= 1):
                    raise ValueError(f"Inconsistent structure {key}")
                usable = row["status"] == "OK" and row["converged"] == "True" and not int(row["n_custodian_errors"] or 0)
                if usable and float(row["natoms"]) != len(sites):
                    raise ValueError(f"Wrong cell size {key}")
                dft = float(row["energy_eV"])/units if usable else np.nan
                rows.append(dict(key=key, system=system, x=x, usable=usable, status=row["status"],
                                 dft=dft-x*PREVIOUS["sodium_dft"]))
    data = pd.DataFrame(rows)
    for model in MODELS[:2]:
        scores = pd.read_csv(OUT/f"{model}_candidates.csv")
        if set(data.key) != set(scores.key):
            raise ValueError(f"Incomplete model coverage for {model}")
        data = data.merge(scores, on="key", validate="1:1")
        sodium = PREVIOUS["references"][model]["eV_atom"]
        data[model] = data[model+"_eV_atom"]*(3+data.x)-data.x*sodium
    data["mean"] = (data.chgnet + data.mace)/2
    if len(data) != 1107 or not np.isfinite(data[list(MODELS)]).all().all():
        raise ValueError("Invalid prediction matrix")
    return data


def measured(system, file):
    # The first two columns are the authors' plotted curve, including for IC2012_NMN.
    xy = pd.read_csv(LOCAL/file, header=None, usecols=[0, 1], names=["x", "voltage"])
    if xy.isna().any().any() or (xy.x.max() > 5) != (system in CAPACITY):
        raise ValueError(f"Check x units for {system}")
    if system in CAPACITY:
        metals = system.split("_")
        composition = Composition({"Na": 1, "O": 2, **{m: 1/len(metals) for m in metals}})
        capacity = 96485.33212/3.6/float(composition.weight)
        xy["x"] = 1 - xy.x/capacity
    return xy.groupby("x", as_index=False, sort=True).voltage.mean()


def build_profiles(data):
    offsets = json.loads((ROOT / "reports/013/summary.json").read_text())["offsets"]
    groups = dict(tuple(data.groupby("system")))
    profiles = {s: {name: hull(d.x, d[name]) for name in MODELS}
                for s, d in groups.items()}
    for s, d in groups.items():
        valid = d[d.usable]
        profiles[s]["dft"] = hull(valid.x, valid.dft)
    controls = {}
    for name in MODELS:
        def singles(key):
            return {s: profiles[s][key] for s in METALS}
        residual = calibrate(singles(name), singles("dft"))
        controls[name] = dict(fixed=offsets[name], rebuilt=-residual[-1], residual=residual.tolist())
        for s, d in groups.items():
            p = profiles[s]
            p[name+"_fixed"] = p[name].shift_voltage(offsets[name])
            p[name+"_rebuilt"] = p[name].shift_voltage(-residual[-1])
            p[name+"_curve"] = corrected_hull(d.x.to_numpy(), d[name].to_numpy(), residual)
    for s in groups:
        if "_" in s:
            a, b = s.split("_")
            profiles[s]["parent_dft"] = average_profiles(profiles[a]["dft"], profiles[b]["dft"])
    return profiles, controls


def summary(frame):
    mixed = frame[frame.system.str.contains("_")]
    result = {}
    for method, d in mixed.groupby("method"):
        baseline = method.split("_")[0] if method not in ("parent_dft", "dft") else "chgnet"
        ref = mixed[mixed.method == baseline].set_index("system").profile_mae
        delta = (d.set_index("system").profile_mae-ref).sort_index()
        if delta.isna().any():
            raise ValueError("Unpaired comparison")
        versus_fixed = {}
        if method.endswith("_curve"):
            fixed = mixed[mixed.method == baseline+"_fixed"].set_index("system").profile_mae
            versus_fixed = paired_delta((d.set_index("system").profile_mae-fixed).sort_index(), 14)
        result[method] = dict(n=len(d), profile_mae=d.profile_mae.mean(),
                              mean_voltage_mae=d.mean_voltage_ae.mean(), bias=d.mean_error.mean(),
                              baseline=baseline, **paired_delta(delta, 14), versus_fixed=versus_fixed,
                              delta_omitting_mixtures_with={
                                  metal: delta[~delta.index.str.contains(metal)].mean() for metal in METALS})
    return result


def main():
    fetch()
    data = candidates()
    profiles, controls = build_profiles(data)
    filtered, _ = build_profiles(data[data.usable])
    published = pd.read_csv(PREV/"ground_states.csv")
    if set(profiles) != set(published.system) or len(published) != 117:
        raise ValueError("Inconsistent reference systems")
    matches = data.set_index("key").loc[published.key]
    for model in MODELS[:2]:
        energies = matches[model+"_eV_atom"]*(3+matches.x)
        if not np.allclose(energies, published[model], atol=1e-5, rtol=0):
            raise ValueError(f"Inconsistent inference for {model}")
    steps, dft_rows, experimental, validation = [], [], [], []
    for system, models in profiles.items():
        ref = models["dft"]
        prior = published[published.system == system].sort_values("x")
        known = hull(prior.x.to_numpy(), (prior.e_dft-PREVIOUS["sodium_dft"]*prior.x).to_numpy())
        validation.append(dict(system=system, original=len(prior), rebuilt=len(ref.x),
                               profile_difference=compare(ref, known)["profile_mae"]))
        if len(prior) != len(ref.x) or validation[-1]["profile_difference"] > 1e-7:
            raise ValueError(f"Reference hull mismatch for {system}")
        curve = MANIFEST["curves"].get(system)
        obs = measured(system, curve) if curve else None
        for name, p in models.items():
            steps.extend(dict(system=system, method=name, x0=a, x1=b, voltage=v)
                         for a, b, v in zip(p.x[:-1], p.x[1:], p.voltage, strict=True))
            if name != "dft":
                filtered_error = compare(filtered[system][name], ref)["profile_mae"]
                dft_rows.append(dict(system=system, method=name, **compare(p, ref),
                                     valid_only_profile_mae=filtered_error))
            if curve:
                result = compare_measurement(p, obs.x.to_numpy(), obs.voltage.to_numpy())
                matched = compare(p, ref, result["x_min"], result["x_max"])
                experimental.append(dict(system=system, method=name, file=curve, n_unique=len(obs),
                                         **result, matched_dft_profile_mae=matched["profile_mae"]))
    meta = dict(usable=int(data.usable.sum()), controls=controls, knots=KNOTS.tolist(),
                code={f: hashlib.sha256((ROOT/"experiments"/f).read_bytes()).hexdigest()
                      for f in ("014_protocol.md", "profiles.py", "014_profiles.py",
                                "profile_sources.json", "score_candidates.py")})
    data.to_csv(OUT/"candidates.csv", index=False)
    pd.DataFrame(steps).to_csv(OUT/"profiles.csv", index=False)
    pd.DataFrame(validation).to_csv(OUT/"hull_check.csv", index=False)
    print("DFT hull check", pd.DataFrame(validation).to_string(index=False))
    for title, rows in [("dft", dft_rows), ("measurement", experimental)]:
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT/f"{title}_comparison.csv", index=False)
        meta[title] = summary(frame)
        if title == "measurement":
            matched = frame[frame.system.str.contains("_")].pivot(
                index="system", columns="method", values="matched_dft_profile_mae")
            meta["matched_dft"] = {name: dict(profile_mae=matched[name].mean(),
                **paired_delta(matched[name]-matched[name.split("_")[0]], 14))
                for name in matched if name.split("_")[0] in MODELS}
        print(title, pd.DataFrame(meta[title]).T[["n", "profile_mae", "mean_voltage_mae", "bias", "improved"]])
    (OUT/"summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
