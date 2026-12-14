"""Reproduce the development-only comparison, including all OOF predictions."""
import hashlib
import json
import os
import sys
import warnings
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache/matplotlib"))

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from evaluate import (TARGET, RULE4_MAE, RULE4_REPEATS, cv_predict, dev_frame,
                      load_electrodes, lofo_predict, all_folds)
from endpoints import bcc_reference, endpoint_features
from features_lib import (comp_features, oxi_features, struct_features,
                          rich_features, chgnet_energy_features)
from voltage_model import InsertionModel, calibrated_model, host_features, host_model

OUT = ROOT / "reports/011"
BASE = "009_rebuilt"


def paired_interval(delta, groups, n=10000, seed=0):
    """Percentile interval on fixed OOF loss differences, resampling whole systems."""
    systems, labels = np.unique(groups, return_inverse=True)
    counts = np.bincount(labels)
    totals = np.bincount(labels, weights=delta)
    sampled = np.random.default_rng(seed).integers(len(systems), size=(n, len(systems)))
    gains = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return np.percentile(gains, [2.5, 97.5]).tolist()


def inputs():
    files = ["clean_data/" + name for name in (
        "na_materials_clean.json", "na_electrodes_clean.json",
        "na_electrodes_clean.csv", "locked_test_ids.json")]
    files += ["features_lib.py", "evaluate.py", "endpoints.py", "voltage_model.py",
              "experiments/009_ensemble.py", "experiments/011_balanced.py"]
    return dict(sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                versions={p: version(p) for p in ("numpy", "pandas", "scikit-learn",
                          "pymatgen-core", "lightgbm", "torch", "chgnet", "scipy")})


def matrices(df, dev, mask, docs, metadata):
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT / "cache" / f"dev_011_{key}.npz"
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        print("Building development features", flush=True)
        # Match the historical element column order for 009. No test targets used.
        old = np.column_stack((comp_features(df)[0][~mask], oxi_features(docs)[0],
                               struct_features(docs)[0], rich_features(docs, dev)[0],
                               chgnet_energy_features(docs)[0]))
        host = host_features(dev, docs)
        proxy = endpoint_features(docs)[0][:, 0]
        np.savez_compressed(cache, old=old, host=host, proxy=proxy)
    with np.load(cache, allow_pickle=False) as z:
        return z["old"], z["host"], z["proxy"]


def summarize(dev, matrices_and_models, proxy):
    y = dev[TARGET].to_numpy()
    groups = dev.chemsys.to_numpy()
    paired = np.isfinite(proxy)
    scores = {}
    predictions = dev[["id_charge", "id_discharge", "battery_formula", "family", "chemsys", TARGET]].copy()
    predictions["negative_insertion_eV_Na"] = proxy
    for r, folds in enumerate(all_folds(groups)):
        for k, (_, te) in enumerate(folds):
            predictions.loc[te, f"fold_{r}"] = k
    for name, (X, model) in matrices_and_models.items():
        maes, oof, r2 = cv_predict(model, X, y, groups)
        errors = np.abs(oof - y)
        if name == BASE:
            baseline = errors
        delta = errors - baseline
        changes = delta.mean(axis=1)
        scores[name] = dict(
            mae_V=maes.mean(), repeat_sd_V=maes.std(), r2=r2.mean(),
            rmse_V=np.sqrt(np.mean(errors**2, axis=1)).mean(),
            mae_per_repeat_V=maes.tolist(),
            paired_mae_V=errors[:, paired].mean(), missing_mae_V=errors[:, ~paired].mean(),
            delta_vs_009_V=delta.mean(),
            delta_cluster_interval_V=paired_interval(delta.mean(axis=0), groups),
            repeats_improved=int((changes < 0).sum()),
            passes_rule4=bool(delta.mean() <= -RULE4_MAE and (changes < 0).sum() >= RULE4_REPEATS),
            leave_one_family_out=lofo_predict(model, X, y, dev.family.to_numpy()))
        print(f"{name}: {maes.mean():.4f} V, R2 {r2.mean():.3f}", flush=True)
        for r, pred in enumerate(oof):
            predictions[f"{name}_r{r}"] = pred
    return predictions, scores


def main():
    torch.set_num_threads(4)
    df, docs = load_electrodes()
    dev, mask = dev_frame(df)
    docs = [d for i, d in enumerate(docs) if not mask[i]]
    meta = inputs()
    old, host, proxy = matrices(df, dev, mask, docs, meta)
    reference = bcc_reference()
    hybrid = np.column_stack((proxy, host))
    models = {
        BASE: (old, import_module("experiments.009_ensemble").make_model),
        "host": (host, host_model),
        "calibrated": (hybrid, calibrated_model),
        "balanced": (hybrid, lambda X, y: InsertionModel(reference["energy_eV_atom"]).fit(X, y)),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMRegressor")
        with threadpool_limits(limits=1):
            predictions, scores = summarize(dev, models, proxy)
    OUT.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUT / "dev_oof.csv", index=False)
    meta.update(rows=len(dev), systems=dev.chemsys.nunique(), bcc_sodium=reference,
                paired_rows=int(np.isfinite(proxy).sum()), scores=scores)
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
