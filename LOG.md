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
| # | experiment | model | dMAE vs best | verdict |
|---|------------|-------|--------------|---------|