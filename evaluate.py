"""Shared evaluation protocol for every experiment.  The protocol cannot drift
because every experiments/NNN_*.py imports run_experiment() from here.

Protocol
--------
* Data: clean_data/na_electrodes_clean.{csv,json} (243 electrodes, DFT-computed
  average voltages from Materials Project electrode entries -- NOT experiment).
* Locked test: clean_data/locked_test_ids.json (seed 12345, ~20% of chemsys,
  stratified by family).  Excluded from ALL development here.  Evaluated once
  by the historical experiments/final_eval.py.
* Development CV: 10 repeats x 5 folds, groups = chemsys, fold seeds 0..9
  (identical for every experiment -> paired comparisons are exact).
* LOFO: leave-one-family-out on the development set.
* Acceptance rule 4: paired MAE improvement >= 0.01 V vs current best AND
  improves in >= 8 of 10 repeats (report both; decision logged in LOG.md).

model_fn contract:  model_fn(X_tr, y_tr) -> object with .predict(X)
(so imputers/scalers/feature selectors/inner validation can live inside).
"""
import hashlib, json, os, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = os.path.dirname(os.path.abspath(__file__))
TARGET = "average_voltage"
N_REPEATS, N_FOLDS = 10, 5
RULE4_MAE, RULE4_REPEATS = 0.01, 8
LOCK_SHA256 = "09aeae6b7a519cebda15768bc0ade6360e3901ad30153eefb1f03e2c237a767d"

# ----------------------------------------------------------------- data -----
def load_electrodes():
    df = pd.read_csv(os.path.join(ROOT, "clean_data/na_electrodes_clean.csv")).reset_index(drop=True)
    docs = json.loads((Path(ROOT) / "clean_data/na_electrodes_clean.json").read_bytes())
    for i, (d, row) in enumerate(zip(docs, df.itertuples(), strict=True)):
        keys = ("battery_formula", "id_charge", "id_discharge")
        if any(d[k] != getattr(row, k) for k in keys) or not np.isclose(
            d[TARGET], getattr(row, TARGET), atol=1e-6, rtol=0
        ):
            raise ValueError(f"CSV and electrode JSON disagree at row {i}")
    return df, docs

def locked_split(df):
    raw = (Path(ROOT) / "clean_data/locked_test_ids.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA256:
        raise ValueError("Unrecognized locked split. Restore the committed manifest.")
    payload = json.loads(raw)
    mask = df.chemsys.isin(payload["test_chemsys"]).to_numpy()
    if (len(df) != payload["n_total"] or np.flatnonzero(mask).tolist() != payload["test_indices"]
            or df.loc[mask, "battery_formula"].tolist() != [r["battery_formula"] for r in payload["test_rows"]]):
        raise ValueError("Electrodes or chemical systems do not match the frozen split")
    return mask

def dev_frame(df):
    mask = locked_split(df)
    dev = df[~mask].reset_index(drop=True)
    return dev, mask

# ----------------------------------------------------------------- folds ----
def grouped_folds(groups, seed, n_folds=N_FOLDS):
    """Shuffled group k-fold: every chemical system lands entirely in one fold."""
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    ids = np.array([fold_of[g] for g in groups])
    return [(np.where(ids != k)[0], np.where(ids == k)[0]) for k in range(n_folds)]

def all_folds(groups, n_repeats=N_REPEATS):
    return [grouped_folds(np.asarray(groups), seed=r) for r in range(n_repeats)]

# ----------------------------------------------------------------- CV -------
def cv_predict(model_fn, X, y, groups, n_repeats=N_REPEATS):
    """Returns (per-repeat MAE array, OOF matrix [n_repeats, n], R2 array)."""
    folds = all_folds(groups, n_repeats)
    maes, r2s = [], []
    oof = np.zeros((n_repeats, len(y)))
    for r in range(n_repeats):
        pred = np.zeros_like(y, dtype=float)
        for tr, te in folds[r]:
            pred[te] = model_fn(X[tr], y[tr]).predict(X[te])
        maes.append(mean_absolute_error(y, pred))
        r2s.append(r2_score(y, pred))
        oof[r] = pred
    return np.array(maes), oof, np.array(r2s)

def lofo_predict(model_fn, X, y, families):
    out = {}
    for fam in sorted(set(families), key=lambda f: str(f)):
        te = np.where(np.array(families) == fam)[0]
        tr = np.where(np.array(families) != fam)[0]
        if len(te) < 5 or len(tr) < 20:
            continue
        pred = model_fn(X[tr], y[tr]).predict(X[te])
        out[fam] = (len(te), mean_absolute_error(y[te], pred))
    return out

# ------------------------------------------------------------- results ------
def _results_path():
    return os.path.join(ROOT, "results.csv")

def current_best():
    p = os.path.join(ROOT, "cache/best.txt")
    if os.path.exists(p):
        return open(p).read().strip()
    return None

def set_best(name):
    with open(os.path.join(ROOT, "cache/best.txt"), "w") as f:
        f.write(name + "\n")

def _baseline_maes(name):
    res = pd.read_csv(_results_path())
    row = res[res.name == name]
    if row.empty:
        return None
    return np.array([float(x) for x in row.iloc[0].maes_per_repeat.split(";")])

# ------------------------------------------------------------- runner -------
def run_experiment(name, X, make_model, df=None, feature_names=None, notes="",
                   model_tag="", lofo=True, save_oof=True, quiet=False):
    """Run the full protocol for one experiment.  Appends to results.csv,
    writes cache/oof/{name}.csv, prints report, returns dict."""
    t0 = time.time()
    if df is None:
        df, _ = load_electrodes()
    lock = locked_split(df)
    dev = df[~lock].reset_index(drop=True)
    X = np.asarray(X, dtype=float)
    if X.shape[0] == len(df):                 # full-frame features -> subset to dev
        X = X[~lock]
    elif X.shape[0] != len(dev):
        raise ValueError(f"X rows {X.shape[0]} not in (full {len(df)}, dev {len(dev)})")
    y = dev[TARGET].values.astype(float)
    groups = dev.chemsys.values

    # reference: predict-mean on the same folds
    mean_mae, _, _ = cv_predict(lambda Xt, yt: DummyRegressor(strategy="mean").fit(Xt, yt), X, y, groups,
                                n_repeats=N_REPEATS) if not quiet else (np.zeros(N_REPEATS), None, None)

    maes, oof, r2s = cv_predict(make_model, X, y, groups)
    oof_mean = oof.mean(axis=0)

    lofo = lofo_predict(make_model, X, y, dev.family.values) if lofo else {}

    # paired comparison vs current best
    best_name = current_best()
    base = _baseline_maes(best_name) if best_name and best_name != name else None
    dmae = (maes - base) if base is not None else None
    verdict = ""
    if dmae is not None:
        n_imp = int((dmae < 0).sum())
        verdict = f"{'ACCEPT' if dmae.mean() <= -RULE4_MAE and n_imp >= RULE4_REPEATS else 'reject'} " \
                  f"(rule4: dMAE {dmae.mean():+.3f}, improved {n_imp}/10)"
    runtime = time.time() - t0

    # ---- report ----
    if not quiet:
        print(f"\n=== {name}  [{model_tag}] ===")
        print(f"dev rows {len(dev)} | features {X.shape[1]} | predict-mean MAE {mean_mae.mean():.3f}")
        print(f"CV  MAE {maes.mean():.4f} +/- {maes.std():.3f}   R2 {r2s.mean():.3f} +/- {r2s.std():.3f}")
        if dmae is not None:
            print(f"vs best ({best_name}): dMAE {dmae.mean():+.4f} V  improved {int((dmae<0).sum())}/10  {verdict}")
        if lofo:
            print("LOFO MAE: " + "  ".join(f"{f} {m:.3f}(n={n})" for f, (n, m) in lofo.items()))
        print(f"runtime {runtime:.0f}s")

    # ---- persistence ----
    row = dict(name=name, model=model_tag, features=X.shape[1], n_dev=len(dev),
               mae_mean=round(maes.mean(), 4), mae_std=round(maes.std(), 4),
               r2_mean=round(r2s.mean(), 4), r2_std=round(r2s.std(), 4),
               mean_baseline_mae=round(mean_mae.mean(), 4) if mean_mae is not None else "",
               baseline_name=best_name or "",
               d_mae_vs_best=round(float(dmae.mean()), 4) if dmae is not None else "",
               n_improved= int((dmae < 0).sum()) if dmae is not None else "",
               verdict=verdict,
               lofo=";".join(f"{f}:{m:.3f}" for f, (n, m) in lofo.items()),
               runtime_s=round(runtime), notes=notes.replace(",", ";").replace("\n", " "),
               maes_per_repeat=";".join(f"{m:.4f}" for m in maes))
    rp = _results_path()
    if os.path.exists(rp):
        res = pd.read_csv(rp)
        res = res[res.name != name]
        res = pd.concat([res, pd.DataFrame([row])], ignore_index=True)
    else:
        res = pd.DataFrame([row])
    res.to_csv(rp, index=False)

    if save_oof:
        os.makedirs(os.path.join(ROOT, "cache/oof"), exist_ok=True)
        out = dev[["battery_formula", "framework", "chemsys", "family", TARGET]].copy()
        out["pred"] = oof_mean
        out["abs_err"] = (out.pred - out[TARGET]).abs()
        for r in range(N_REPEATS):
            out[f"pred_r{r}"] = oof[r]
        out.to_csv(os.path.join(ROOT, "cache/oof", f"{name}.csv"), index=False)
        if not quiet:
            worst = out.sort_values("abs_err", ascending=False).head(8)
            print("Worst 8 misses:\n" + worst[["battery_formula", "family", TARGET, "pred", "abs_err"]]
                  .round(2).to_string(index=False))
    return dict(name=name, maes=maes, oof=oof, oof_mean=oof_mean, r2s=r2s,
                lofo=lofo, dmae=dmae, runtime=runtime, row=row)

if __name__ == "__main__":
    df, _ = load_electrodes()
    dev, mask = dev_frame(df)
    print(f"electrodes {len(df)} | locked test {mask.sum()} | dev {len(dev)}")
    print("dev chemsys:", dev.chemsys.nunique(), "| dev family counts:", dev.family.value_counts().to_dict())
