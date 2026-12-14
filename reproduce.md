# Reproduce

For the corrected model and Windows environment, use [README.md](README.md).
The steps below describe the historical experiments only. Experiment 009
uses the original mis-scaled energy descriptors for comparison.

## Environment
- Python 3.12.16 in `~/gnn_env` (created with `uv` on a 3.14 system).
- Key packages: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, pymatgen 2026.10.24,
  lightgbm 4.7.0, scipy 1.18.1, optuna 5.1.0, chgnet 0.4.2, torch 2.15.0+cpu.
- Historical runs used CPU only. For current pinned dependencies see the README.
  The original protocol used fixed seeds
  and CHGNet in evaluation mode.

## Data (already in repo)
- `clean_data/na_electrodes_clean.{csv,json}` — 243 electrodes (DFT labels).
- `clean_data/na_materials_clean.json` — 2477 Na structures for discharge lookups.
- `clean_data/locked_test_ids.json` + `cache/locked_split_sha256.txt` — frozen split.

## End-to-end
```bash
cd ~/Documents/OpenCode/"Transform GNN Chemistry"
PY=~/gnn_env/bin/python

# 1. (optional) regenerate the locked split -- SHA changes, do NOT do this for a
#    reproducible run of the reported results; the split is already committed.
#    $PY experiments/000_locked_split.py

# 2. dev-set experiments (writes results.csv + cache/oof/*.csv + cache/features/*)
$PY experiments/001_comp_gbm.py        # baseline GBM, dev MAE ~0.526
$PY experiments/002_feature_sets.py    # A/B/C/D ladder (reject)
$PY experiments/003_rich_struct.py     # +rich R features (accept -> MAE ~0.473)
$PY experiments/004_gnn_embed.py       # frozen CHGNet embeddings (reject)
$PY experiments/005_gnn_transfer.py    # frozen embeddings + MLP head (reject)
$PY experiments/006_model_sweep.py     # LGBM/ET/RF (LGBM accept -> ~0.448)
$PY experiments/007_physics.py         # +CHGNet dE_per_Na (accept -> ~0.412)
echo 007a_abcrv_lgbm > cache/best.txt
$PY experiments/008_uncertainty.py     # historical uncertainty diagnostic
$PY experiments/009_ensemble.py        # LGBM+GBM+Ridge (accept -> ~0.3975) [BEST]
$PY experiments/010_optuna.py          # tuned LGBM (reject)

# 3. ONE-SHOT locked-test evaluation (touch the test set exactly once):
# Already run for 009. Do not run for development.
# $PY experiments/final_eval.py
#   -> test MAE 0.4454 V, 95% CI [0.376, 0.518], R2 0.727 (best)
#   -> composition baseline test MAE 0.5539 V
#   -> cache/final_test_predictions.csv, cache/final_test_summary.json
```

## Notes
- Feature caches live in `cache/features/*.npz` (gitignored). They rebuild
  automatically on first use; CHGNet embeddings/energies (~30 s total) need the
  pretrained weights, downloaded on first `CHGNet.load()`.
- `cache/best.txt` records the promoted dev model (manual, documented decision in
  `LOG.md` / `RESULTS.md`); it does not affect the locked test.
- The locked test split is only read by `experiments/final_eval.py`. Do not
  re-run experiments on it; model selection must stay on the 186-row dev set.
- Gotchas already handled in the code: pandas 3.x `StringArray` grouping (cast to
  numpy), matminer featurizers broken under pymatgen 2026.10 (hand-rolled
  descriptors), `Lattice.reciprocal_lattice` is a Lattice (use `.matrix`, 2π
  convention), `add_oxidation_state_by_element` takes string keys,
  `Structure.get_neighbors` (not `.neighbors`).
