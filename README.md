# Sodium cathode voltages across DFT workflows

**Current study.** The [revised manuscript](PAPER.md) compares MPtrj and
external DFT on six single-metal reactions with structurally similar endpoints.
The archive voltage was **0.435 V lower on average**, accounting numerically
for much of the apparent model discrepancy. No mixed-metal reaction had
two structurally matched endpoints. The model ranking test compares candidates
at fixed metal composition and sodium loading. See the [main figure](reports/018/control.png),
[reaction table](reports/018/voltages.csv) and [reproduction guide](REPRODUCE_TRANSFER.md).

## Exploratory work

The [earlier analyses](EXPLORATORY_NOTES.md) include model development,
generated structures and exploratory calibration. These results reuse data.

**Paper-inspired experiments 016–017.** [Screening the 93 local papers](LITERATURE_REVIEW.md)
led to two follow-ups. Local oxygen geometry did not improve CHGNet's DFT
profile error. For measured curves, an exploratory shift learned from the two
single-metal constituents lowered average CHGNet profile error from **0.446 to
0.293 V** on six mixtures. The same mixtures informed the design. See
[Figure 3](reports/017/calibration.png), the [controls](reports/017/contrasts.csv)
and [opt-in prediction flags](REPRODUCE_TRANSFER.md#additional-calibration-options).

**Voltage profiles and experimental comparison.** Experiments 014–015 score
1,107 candidate structures across 17 layered oxides. On ten mixed-metal systems,
five single-metal references reduced CHGNet profile error against DFT from
**0.488 to 0.233 V**. On six measured curves the same correction helped only
three systems. See [Figure 2](reports/014/profiles.png), the
[per-system comparisons](reports/014/measurement_comparison.csv) and
[retrospective DFT selection results](reports/015/summary.csv).
Use the [prediction command](REPRODUCE_TRANSFER.md#applying-the-frozen-chgnet-calibration-to-structures)
to score new ordered NaₓTMO₂ structures without supplying voltage labels.

**External validation.** See the [research report](PAPER.md) and
[reproduction instructions](REPRODUCE_TRANSFER.md) for experiments 012–015.
Both frozen models underestimate all 17 external layered-oxide averages. The
five-reference calibration is exploratory. The pretraining audit found
same-cell matches for 250 of the 320 development endpoint occurrences.

## Separate development benchmark

Experiment 011 and the earlier regression pipeline are retained as development history and excluded from the current manuscript. Experiment 011 estimates the **DFT-computed** average insertion voltage of Materials Project electrodes. On 186 development rows from 80 chemical systems, the balanced model reduced mean absolute error from **0.3975 to 0.2198 V** relative to a fresh run of experiment 009. The 57 previously evaluated test rows were excluded. These numbers measure development performance.

## Development results

| Model | MAE (V) | RMSE (V) | R² | Both structures, MAE (V) | Missing endpoint, MAE (V) |
|---|---:|---:|---:|---:|---:|
| 009 ensemble, reproduced | 0.3975 | 0.5198 | 0.656 | 0.3886 | 0.4519 |
| Host and formulas only | 0.4891 | 0.6504 | 0.462 | 0.5074 | 0.3763 |
| Balanced energies with fitted offset | 0.2213 | 0.3403 | 0.853 | 0.1961 | 0.3763 |
| **Balanced energies with bcc Na reference** | **0.2198** | **0.3400** | **0.853** | **0.1944** | **0.3763** |

The main comparison uses the bcc Na reference because its value is independent of the electrode voltage labels. The 0.0014 V difference from fitting an offset falls below the project's 0.01 V acceptance threshold. Both beat 009 in all ten repeats. Of the 0.1777 V average reduction relative to 009, about 0.167 V comes from the 160 rows with complete endpoints. The 26 other rows contribute about 0.011 V.

![Development parity plot and leave-one-family-out errors](reports/011/validation.png)

**Figure 1.** A shows the mean out-of-fold prediction per electrode. B compares models after leaving out each family with at least five development rows. Counts are in parentheses. Four rows in smaller families remain in the main analysis. See the [vector figure](reports/011/validation.svg), [per-repeat predictions and folds](reports/011/dev_oof.csv) and [full metrics, versions and hashes](reports/011/summary.json).

## Method

1. Resolve structures by endpoint material ID. When the charged ID is unavailable, accept the host only if its elemental fractions match the charged formula. Some hosts omit residual Na. Require identical non-Na framework ratios and positive Na transfer.
2. Use frozen [CHGNet 0.3.0](https://github.com/CederGroupHub/chgnet) to predict energies in eV/atom for the supplied geometries. Multiply each energy by the cell atom count. Scale discharge totals by the ratio of non-Na atom counts in the two cells. With one electron per inserted Na, the numerical voltage in volts is

   `V = E_Na - (s N_dis e_dis - N_ch e_ch) / (s n_dis - n_ch)`

   Here `s` is the framework scale, `N` counts all atoms, `n` counts Na, and `e` is energy per atom. This is an electronic energy approximation. No entropy or temperature corrections are included. The older model used differences of intensive energies and unbalanced cell counts as regression features.
3. For the main model, minimize the same potential on a two-atom bcc Na cell over 61 lattice constants from 3.70 to 4.90 Å. The minimum occurs at 4.22 Å and gives −1.28902 eV/atom. For the alternative, estimate a median voltage offset from complete pairs in each training fold.
4. If either endpoint is unavailable, use an equal-weight Extra Trees, gradient boosting and ridge ensemble trained on the training fold. Inputs are host structure, framework composition, oxidation-state guesses and Na loading per transition metal. No synthetic Na insertion enters the new models. No capacities, stability fields, DFT energies or voltage-derived descriptors enter prediction. The historical comparator retains its original transformations.

## Evaluation and interpretation

The same 10 seeds (0–9) generate five folds grouped by chemical system per repeat. Imputation, scaling and supervised fitting occur inside training folds. Scores average the ten repeat-level metrics. The 95% paired percentile interval for the MAE change versus 009 is **−0.242 to −0.121 V**. We averaged each row's signed difference in absolute errors across repeats, then resampled 80 whole systems with replacement 10,000 times, retaining row weighting. This describes variation across sampled systems conditional on the saved predictions. It excludes refitting and model-selection uncertainty.

The 160 complete-pair predictions are identical across repeats because that branch uses no fitted electrode labels. The small repeat SD (0.0022 V) primarily measures changes in the supervised fallback. The repeats are dependent. Three exploratory residual regressors (Huber gradient boosting, ridge and Extra Trees) on complete pairs gave approximately 0.196–0.205 V MAE on folds regenerated within that subset. They were excluded from the primary comparison.

**Scope for a paper.** The strongest result is the value of balanced endpoint energies for known structures. This benchmark uses filtered DFT labels between 1 and 5 V and requires known endpoint formulas. The gain combines structure matching, energy normalization, a reference and a fallback. It does not isolate any one change or establish a new network architecture. The underlying [CHGNet paper](https://doi.org/10.1038/s42256-023-00716-3) and [training data description](https://github.com/CederGroupHub/chgnet#mptrj-dataset) document Materials Project pretraining. The [same-cell audit](PAPER.md) found substantial overlap. Before a prospective generalization claim, freeze the protocol, audit pretraining overlap and evaluate on fresh independent electrodes. Experimental accuracy needs experimental labels.

## Reproduce on Windows

Use Python 3.12 from the project directory. The existing local environment can start at the experiment command. For a fresh environment run the first three commands too.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-win.lock
.\.venv\Scripts\python.exe experiments\011_balanced.py
.\.venv\Scripts\python.exe experiments\plot_011.py
.\.venv\Scripts\python.exe -m pytest -q
```

The CPU run uses the supplied cleaned data and bundled CHGNet weights. The first run builds a feature cache keyed by source, data and package versions. Outputs replace only the experiment 011 reports. The tests also check the exported predictions. The historical [results](RESULTS.md) and [reproduction notes](reproduce.md) cover experiments 001–010. Keep the original split manifest unchanged. The old final evaluation script is specific to experiment 009.
