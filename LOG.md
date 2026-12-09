# LOG.md — Na-ion cathode voltage prediction (structure-aware vs composition-only)

Task: predict DFT-computed (Materials Project) average voltage of Na-ion cathodes from
crystal structure. Labels are **DFT-computed, not experimental** (~243 electrodes after
cleaning). Hardware: 16-core CPU, 22 GB RAM, no usable GPU (NVML driver mismatch) ->
CPU-only torch, time cap 20 min/experiment.

## Environment
- System Python 3.14.4 (too new) -> `~/gnn_env` via uv, CPython 3.12.16.
- torch 2.15.0+cpu, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, pymatgen 2026.10.24,
  lightgbm 4.7.0, optuna 5.1.0, matgl 4.2.0, chgnet 0.4.2, matminer 0.8.0, scipy 1.18.1.
  (requirements.txt). All installs from PyPI / pytorch CPU index succeeded first try.
- `uv` installed with `pip --user --break-system-packages` (tool only).

## Data
- clean_data/na_electrodes_clean.{csv,json}: 243 electrodes, 192 frameworks, 108 chemsys.
  Fields: battery_formula, framework, chemsys, family, average_voltage (DFT), capacities,
  stabilities, id_charge/id_discharge, host_structure (charge-side framework structure).
- clean_data/na_materials_clean.json: 2477 near-stable Na structures (pretraining pool).
  Discharge-phase structures recoverable by id_discharge for 203/243 electrodes.
- Reference baseline (all 243, 10x5 grouped CV): predict-mean 0.757 V; GBM 0.518 +/- 0.019,
  R2 0.43. LOFO: oxide & fluoride worse than mean prediction.

## Protocol (evaluate.py)
- Locked test split (Phase 0, seed 12345, by chemsys, per-family 20% quota):
  57/243 rows (23.5%), 28 chemsys. SHA256 of locked_test_ids.json:
  `09aeae6b7a519cebda15768bc0ade6360e3901ad30153eefb1f03e2c237a767d`
  (also cache/locked_split_sha256.txt). NEVER touched before the final evaluation.
- Dev CV: 10 repeats x 5 folds, groups = chemsys, seeds 0..9 (paired comparisons exact).
- LOFO on dev. Rule 4: accept iff paired dMAE <= -0.01 V and improves >= 8/10 repeats.

## Log
| # | experiment | model | MAE (dev) | dMAE vs best | verdict |
|---|------------|-------|-----------|--------------|---------|
| 000 | locked split | — | — | — | 57/243 test rows (23.5%), 28 chemsys; sha 09aeae6b... |
| 001 | comp_gbm | GBM | 0.526 +/- 0.026 (R2 0.352) | — (baseline) | **new baseline**. predict-mean 0.723. LOFO: fluoride 1.483, oxide 0.629, phosphate 0.654, sulfate 0.657, sulfide 0.443. Reproduces reference 0.518 (full-data). Worst misses: Na0-1Cr3O8, Na0-1VF4, Na0-0.5Nb2(PO4)3 (polymorph/ox-state failures as expected). |
| 002 | feature sets (A/B/C/D) | GBM | 002a 0.526, 002b 0.521, 002c 0.516, 002d 0.517 | -0.000/-0.005/-0.010/-0.009 | all **reject** (002c missed 8/10 by one repeat at 7/10). Oxistates help fluoride (1.48->1.21), structure helps sulfide (0.44->0.23) but hurts fluoride. Signal exists but too weak alone. |
| 003 | +rich structure set R | GBM | 003a 0.4732 +/- 0.017 (R2 0.509), 003b 0.4753, 003c 0.4761, 003d 0.4720 | -0.053/-0.051/-0.050/-0.054 | all **ACCEPT (9/10)**. R = BVS (TM/anion bond-valence sums), Ewald lattice energy (validated: rock-salt NaCl = -4.462 eV/atom, alpha-independent), Na-site environment (discharge side), charge->discharge volume/coordination deltas. Best promoted = **003a_comp_rich** (90 feats): highest R2 (0.509) and best LOFO on the hard families (fluoride 1.27, oxide 0.633, sulfide 0.361) vs 003d (1.34/0.661/0.531); 0.0012 MAE gap << 1 std, so simpler/robust variant chosen. New best dev MAE 0.473.** LOFO 003a: fluoride 1.272, oxide 0.633, phosphate 0.570, sulfate 0.657, sulfide/selenide 0.361. Worst misses still Na0-2VF5, Na0-1VF4 (fluoride, V4+/V5+ extreme voltages). || 004 | frozen CHGNet embeddings (set G) + in-fold PCA | Ridge/GBM | 004a 0.563, 004b 0.522, 004c 0.550, 004d 0.525 | +0.090/+0.049/+0.077/+0.052 | all **reject** (0/10 improved). Frozen 64-d crystal_fea + pooled atom_fea lose to engineered R features overall. Useful signal: LOFO fluoride drops sharply (0.56-0.95 vs 1.27) -> embeddings capture halide chemistry, but sulfide LOFO explodes (0.84-1.19). Motivates end-to-end fine-tune (005) rather than frozen readout. |
| 005 | CHGNet transfer: frozen embeddings + nonlinear MLP head | MLP(64-32) | 005a 0.726, 005b 0.770 | +0.253/+0.297 | all **reject** (0/10). GNN path is a dead end on this small CPU dataset: frozen embeddings + nonlinear head are far worse than engineered R features. Full end-to-end fine-tune is infeasible at the 20-min cap (fwd+bwd ~11 s/120 structs -> ~35 min per 5-fold repeat). Decision: stop investing in pretrained-GNN here; push the tabular/physics-feature model instead. |
| 006 | model-class sweep on rich features | LGBM/ET/RF | 006a 0.462, 006b 0.512, 006c 0.500, 006d **0.448** | -0.011/+0.039/+0.027/-0.025 | 006a **ACCEPT 8/10**, 006b/006c reject, 006d **ACCEPT 9/10**. LightGBM beats the single GBM; ET/RF overfit the small dev set. New best = **006d_abcr_lgbm** (A+B+C+R, 108 feats): MAE 0.4480 +/- 0.013, R2 0.541. LOFO: fluoride 1.053, oxide 0.663, phosphate 0.546, sulfate 0.640, sulfide/selenide 0.710. Fluoride (V4+/V5+) still the dominant error source. |
| 007 | +CHGNet dE-per-Na physics (set V) | LGBM | 007a **0.412**, 007b 0.416 | -0.036/-0.032 | both **ACCEPT 10/10**. Set V = CHGNet predicted charge/discharge energies: e/atom each side, dE_total, **dE_per_Na** (independent GNN voltage surrogate, corr -0.45 with DFT label), n_Na transferred, magnetization delta, real-vs-inserted flag. New best = **007a_abcrv_lgbm** (A+B+C+R+V, 115 feats): MAE 0.4123 +/- 0.014, R2 0.638. LOFO: fluoride 0.921, oxide 0.507, phosphate 0.510, sulfate 0.613, sulfide 0.753. Biggest single jump so far; physics-informed energy differences matter. |
| 008 | conformal uncertainty (best=007a) | analysis | — | — | per-chemsys cross-conformal: 90% nominal -> **0.900** empirical coverage (width 1.67 V), 80% -> 0.774 (width 1.26 V). Point MAE on dev OOF 0.394, median abs err 0.323, p90 0.836. Intervals wide but honest; suitable for the final report's calibration section. |
| 009 | equal-weight ensemble (LGBM+GBM+Ridge) on A+B+C+R+V | Voting | 0.3975 +/- 0.021 (R2 0.656) | -0.015 | **ACCEPT 8/10**. New best = **009_abcrv_vote**. Big generalization win: LOFO fluoride 0.921->**0.519**, oxide 0.571, phosphate 0.482, sulfate 0.631, sulfide 0.505 — errors now balanced across families (fluoride no longer dominant). Ensembling a tree booster with a linear model stabilizes the extremes. |
| 010 | Optuna-tuned LGBM on A+B+C+R+V | LGBM(optuna) | 0.4223 +/- 0.015 | +0.025 | **reject** (0/10). 25-trial TPE search (3-repeat scoring), best params re-run at 10x5: 0.4223, still behind the ensemble. Single-learner tuning cannot match the LGBM+GBM+Ridge blend; confirms 009 is the stopping point. Best stays **009_abcrv_vote**. |

## Final — locked test (evaluated ONCE, after freeze)
- Best dev model: **009_abcrv_vote** (LGBM+GBM+Ridge on A+B+C+R+V), dev MAE 0.3975.
- Retrained on all 186 dev rows, evaluated once on the 57-row locked test:
  **test MAE 0.4454 V, 95% CI [0.376, 0.518], R2 0.727**.
- Composition baseline (GBM on set A) on same test: MAE 0.5539 V, CI [0.441, 0.672], R2 0.491.
- **Improvement +0.1085 V.** Test per-family: fluoride 0.358 (n=3), oxide 0.460 (19),
  phosphate 0.473 (26), sulfate 0.448 (4), sulfide/selenide 0.355 (4).
- Deliverables: RESULTS.md, reproduce.md, cache/final_test_predictions.csv,
  cache/final_test_summary.json.
- Stopping: 10 experiments run (001-010); best frozen; one-shot test done. No
  further model selection on test.

## Deviations from the original plan
- Ladder exp 006-010 were adapted for CPU budget and evidence: (006) model sweep,
  (007) CHGNet energy physics instead of CHGNet re-labeling, (008) conformal
  calibration, (009) ensemble instead of deep stacking, (010) Optuna. Pretrained
  GNN end-to-end fine-tuning (orig. 005) was infeasible at 20 min/experiment on
  CPU and was tested only as frozen-embedding transfer (rejected).
