# RESULTS — Na-ion cathode average-voltage prediction

> **Historical results through experiment 010.** See [experiment 011](README.md)
> for the corrected endpoint calculation. CHGNet reports eV/atom. The legacy
> V columns are empirical descriptors, not balanced reaction energies. The host
> may lack charged-state Na, and the insertion heuristic can fail. The archived
> test numbers below belong only to 009. CHGNet pretraining overlap is unknown.

**Question.** Can structure-aware / pretrained-GNN models beat a composition-only
baseline for predicting the **DFT-computed average voltage** of Na-ion cathode
materials, under an honest, leakage-controlled evaluation?

**Labels are DFT-computed (Materials Project), not experimental.** 243 cleaned
electrodes (192 frameworks, 108 chemical systems). All numbers below are in volts.

---

## Headline

| model | dev CV MAE (10×5, grouped) | locked-test MAE | 95% CI (test) | test R² |
|---|---|---|---|---|
| Composition baseline (GBM on set A) | 0.526 ± 0.026 | 0.5539 | [0.441, 0.672] | 0.491 |
| **Best: `009_abcrv_vote`** (LGBM+GBM+Ridge) | **0.3975 ± 0.021** | **0.4454** | **[0.376, 0.518]** | **0.727** |

**Improvement over composition baseline: +0.109 V on the untouched locked test.**
The locked test (57 rows / 28 chemical systems) was evaluated exactly **once**,
after all model selection was frozen on the 186-row dev set.

---

## Protocol (locked before modelling)
- **Split.** `experiments/000_locked_split.py`: seed 12345, per-family 20% quota,
  grouped so whole chemical systems go to one side → **57 test / 186 dev rows**.
  SHA256 of the id list `09aeae6b7a519cebda15768bc0ade6360e3901ad30153eefb1f03e2c237a767d`.
  The test set was never inspected during development.
- **Dev CV.** 10 repeats × 5 folds, folds grouped by chemical system, paired seeds.
- **LOFO.** Leave-one-family-out on dev (fluoride, oxide, phosphate, sulfate,
  sulfide/selenide; families <5 rows skipped).
- **Rule 4 (accept).** A change is accepted only if the paired CV MAE gain vs the
  current best is ≤ −0.01 V **and** it improves ≥ 8/10 repeats.
- All imputers/scalers/PCA fit **inside** folds; no target leakage.

---

## Experiment ladder (dev)

| # | experiment | model | dev MAE | Δ vs best | verdict |
|---|---|---|---|---|---|
| 001 | composition baseline | GBM | 0.526 | — | baseline |
| 002 | feature sets (A/B/C/D: comp, +oxi, +struct) | GBM | 0.516–0.526 | ≤ −0.010 | all reject (002c 7/10) |
| 003 | **+rich structure R** (BVS, Ewald, Na-env, Δ) | GBM | **0.473** | −0.053 | **accept 9/10** |
| 004 | frozen CHGNet embeddings + PCA | Ridge/GBM | 0.522–0.563 | +0.05…+0.09 | reject |
| 005 | frozen CHGNet embeddings + MLP head | MLP | 0.726–0.770 | +0.25…+0.30 | reject |
| 006 | model sweep on rich features | LGBM/ET/RF | **0.448** | −0.025 | **accept 9/10 (LGBM)** |
| 007 | **+CHGNet dE-per-Na physics V** | LGBM | **0.412** | −0.036 | **accept 10/10** |
| 008 | conformal calibration (analysis) | — | — | — | 90%→0.90 coverage |
| 009 | **LGBM+GBM+Ridge ensemble** | Voting | **0.3975** | −0.015 | **accept 8/10** |
| 010 | Optuna-tuned LGBM | LGBM | 0.422 | +0.025 | reject |

Full leaderboard incl. every feature-set variant and per-repeat MAEs: `results.csv`;
per-row OOF predictions: `cache/oof/<name>.csv`. Running narrative: `LOG.md`.

### Ablations / findings
- **Rich physics-structure features dominate.** BVS (bond-valence sums), Ewald
  lattice energy (validated: rock-salt NaCl = −4.462 eV/atom, α-independent),
  Na-site environment, and charge→discharge volume/coordination deltas moved dev
  MAE 0.526 → 0.473 (exp 003).
- **Pretrained-GNN *embeddings* alone did not help** (exp 004/005). On this small
  dataset a frozen 64-d CHGNet embedding + readout underperformed engineered
  features. Full end-to-end fine-tuning was infeasible on CPU at the 20-min cap
  (~11 s forward+backward per 120 structures → ~35 min per 5-fold repeat).
- **Pretrained-GNN *physics* did help a lot.** The CHGNet charge→discharge energy
  difference per transferred Na (`dE_per_Na`, corr −0.45 with the DFT label — an
  independent surrogate, **not** the label) plus per-side energies drove the two
  largest single jumps (006→007).
- **Ensembling stabilises the extremes.** Adding a linear (Ridge) member to the
  trees (009) cut LOFO fluoride from 0.92 → **0.52** and produced the best overall
  dev MAE; this is the model carried to the locked test.

---

## Generalization (dev LOFO → locked test)

| family | composition LOFO | best-model LOFO | **locked-test MAE (best)** |
|---|---|---|---|
| fluoride | 1.483 | 0.519 | 0.358 (n=3) |
| oxide | 0.629 | 0.571 | 0.460 (n=19) |
| phosphate | 0.654 | 0.482 | 0.473 (n=26) |
| sulfate | 0.657 | 0.631 | 0.448 (n=4) |
| sulfide/selenide | 0.443 | 0.505 | 0.355 (n=4) |

The composition baseline was worst exactly where it had no chemistry to match
(fluoride LOFO 1.48 ≈ predict-mean 0.76×2). The final model removes that failure
mode: LOFO and locked-test errors are now balanced across families, with the
largest residuals concentrated in a few vanadium/fluoride high-voltage outliers
(e.g. Na0-2VF5, Na0-1VF4, Na0-1PrNb4O12).

---

## Uncertainty (exp 008, per-chemsys cross-conformal on dev)
- Nominal **90%** → empirical coverage **0.900** (mean width 1.67 V).
- Nominal **80%** → empirical coverage **0.774** (mean width 1.26 V).
- Point MAE on dev OOF 0.394 V, median |err| 0.323 V, 90th pct 0.836 V.
Intervals are wide (the dataset is hard) but honest and near-nominal at 90%.

---

## Honest limitations
- **Labels are DFT (MP), not experiment**; ~243 electrodes is small, so CV and
  the 57-row test CI (≈±0.07 V) are wide. Differences <0.02 V between models are
  within noise.
- **CHGNet-derived features** (`dE_per_Na`, energies) use a pretrained ML potential
  as a physics surrogate. They are independent of the DFT voltage label, but a
  reader must not confuse the surrogate with ground truth. The 29/243 electrodes
  lacking a real discharge structure use Na-inserted approximations (flagged by
  `dis_is_real`).
- **GNN path not exhausted.** Only frozen embeddings + a head were feasible here;
  true end-to-end fine-tuning / larger GNN featurisation was out of CPU budget.
- **No test-time model selection.** The best dev model was frozen before the single
  locked-test evaluation. Report the CI, prefer the range over the point estimate.

---

## Reproduce
See `reproduce.md`. Artifacts:
- `cache/final_test_predictions.csv` — per-row test predictions (best vs baseline).
- `cache/final_test_summary.json` — test MAE / CI / per-family.
- `results.csv`, `cache/oof/*.csv`, `LOG.md`.
