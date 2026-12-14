# Reproducing the voltage reference comparison

The [current manuscript](PAPER.md) uses the external reactions in 012, the configuration library in 014 and the [018 control](experiments/018_protocol.md). The [archived analyses](EXPLORATORY_NOTES.md) retain the original sequence of exploratory experiments. The Materials Project regression benchmark and experiment 011 are outside the paper. Earlier scripts still include their historical consistency checks.

## Main study • experiment 018

With the included tables, replay the voltage decomposition, rankings and main figure offline from the repository root. These commands do not call the original voltage regression pipeline.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py experiments\018_control.py
& $py experiments\plot_control.py
& $py -m pytest -q
```

For a full rebuild use the two environments described below. The primary environment additionally needs `dftd3==1.7.0`, included in the lock file. With the supplied 012 and 014 reports, regenerate the archive and inference steps as follows. If `cache/012/cells.json` or the pinned checkpoint is missing, first run `experiments\prepare_012.py`. This reuses the earlier source and cell manifest. No new DFT jobs or API key are needed.

```powershell
$py = ".\.venv\Scripts\python.exe"
$mace = ".\.venv-mace\Scripts\python.exe"
& $py experiments\extract_018.py
& $py experiments\select_018.py
& $py experiments\score_018.py chgnet
& $mace experiments\score_018.py mace
& $py experiments\dispersion_018.py
& $py experiments\018_control.py
& $py experiments\plot_control.py
& $py -m pytest -q
```

The extractor streams roughly 1.2 GB using the same size and ETag checks as the initial archive audit. The extract holds 3,985 frames for 31 shared compositions and Na. The unassigned isolated Na entry is excluded from task selection. Reuse `cache/018/frames.csv` and `structures.parquet` to skip the transfer. The selector retains 926 task representatives, selects 31 compositions, 13 structural matches and one bcc sodium reference. A task may have only earlier saved steps. The ranking by energy is over available frames. Neither archive task IDs nor formula minima establish a phase diagram or task convergence.

| File in reports/018 | Purpose |
|---|---|
| [representatives.csv](reports/018/representatives.csv) | Archive task, material, ionic step, functional, structure match, volume and energy. RMS and maximum distances are normalized by the free length per atom in StructureMatcher |
| [sodium.csv](reports/018/sodium.csv) and [selection.csv](reports/018/selection.csv) | Selected bcc Na and oxide frames. Each structural minimum is selected independently of the unrestricted minimum |
| [energies.csv](reports/018/energies.csv) | Raw cell and per-TMO₂ energies with external DFT and both potentials evaluated on both sets of geometries. Energies can have different zeros across PAW libraries. Interpret balanced reactions |
| [intervals.csv](reports/018/intervals.csv) and [voltages.csv](reports/018/voltages.csv) | Adjacent shared loadings and widest shared interval per system. The Ti–Fe half reaction is excluded from full-range results |
| [gaps.csv](reports/018/gaps.csv) | Signed and absolute differences and omitted-system sensitivity. The 10% volume filter is a post hoc check |
| [dispersion.csv](reports/018/dispersion.csv) | Estimated frozen-geometry D3 terms, eV per framework unit and eV per Na. The two subtraction columns are diagnostic targets only |
| [ordering.csv](reports/018/ordering.csv), [system means](reports/018/ordering_systems.csv), [partner ranks](reports/018/partner_ranks.csv) | Within-composition selection, ordering above a 10 meV gap and ranking with one fixed constituent |

The archive uses the raw energy column. The optional compatibility term is the difference between corrected and uncorrected cohesive energies per atom times 3 + x. The `all_step_min` control ignores structural similarity and includes all retained archive steps. Compare it only with the formula-only result. The source codes for the D3 settings are [VASP IVDW](https://www.vasp.at/wiki/index.php/DFT-D3), [two-body cutoff](https://vasp.at/wiki/VDW_RADIUS) and [coordination cutoff](https://vasp.at/wiki/VDW_CNRADIUS). We used the D3 library's PBE rational damping parameters with ATM disabled.

## Earlier experiments 012–017

All reported tables and figures are included. The tests run offline. Full regeneration uses the internet for the source files and the MPtrj audit. Start in the repository root with Windows and Python 3.12.

## Existing workspace

The installed environments are `.venv` and `.venv-mace`. Both use CPU PyTorch. Run the following to verify the saved files and redraw the figure without retraining or downloading anything.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe experiments\plot_transfer.py
.\.venv\Scripts\python.exe experiments\plot_profiles.py
.\.venv\Scripts\python.exe experiments\plot_calibration.py
```

## Fresh installation

Run the next block only in a fresh checkout. MACE has its own environment to isolate its numerical and graph dependencies. The model loader verifies the official MACE checkpoint against a pinned hash before deserialization.

```powershell
py -3.12 -m venv .venv
py -3.12 -m venv .venv-mace
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-win.lock
.\.venv-mace\Scripts\python.exe -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv-mace\Scripts\python.exe -m pip install -r requirements-mace-win.lock
```

## Regeneration

The [analysis plan](experiments/012_protocol.md) covers the frozen models. The sensitivity and calibration analyses were added after observing external errors. The comparison checks IDs and numerical agreement against the included [011 predictions](reports/011/dev_oof.csv). If those predictions are missing, run experiment 011 first as described in the [README](README.md).

```powershell
$py = ".\.venv\Scripts\python.exe"
$mace = ".\.venv-mace\Scripts\python.exe"
& $py experiments\prepare_012.py
& $py experiments\audit_012.py
& $py experiments\geometry_012.py
& $py experiments\oxide_models.py chgnet score
& $mace experiments\oxide_models.py mace score
& $py experiments\oxide_models.py chgnet relax
& $mace experiments\oxide_models.py mace relax
& $py experiments\012_transfer.py
& $py experiments\013_calibration.py
& $py experiments\plot_transfer.py
& $py experiments\score_candidates.py chgnet
& $mace experiments\score_candidates.py mace
& $py experiments\014_profiles.py
& $py experiments\015_screen.py
& $py experiments\plot_profiles.py
& $py experiments\016_geometry.py
& $py experiments\017_windows.py
& $py experiments\plot_calibration.py
& $py -m pytest -q
```

- Preparation checks SHA-256 hashes for six [source files](https://github.com/caneparesearch/project_NLO_DFT/tree/0c1754861f4a4151f7283ea0c2c2399c95d7c970/data) and the [MACE-MP-0b2 small checkpoint](https://github.com/ACEsuit/mace-mp/releases/tag/mace_mp_0b2). The raw inputs, checkpoint and model outputs are cached in `cache/012`. Run both models again after changing inputs. Keep the two numerical environments separate.
- The audit scripts read selected columns by HTTP ranges from the [Materials Project archive](https://s3.us-east-1.amazonaws.com/materialsproject-contribs/MPtrj_2022_9/format=parquet/MPtrj-2022.9_full.parquet). The geometry scan transfers roughly 1.2 GB. The object size and ETag are pinned. The scripts transmit no local electrode data. The included `exposure.csv`, `geometry.csv` and `archive.json` can be reused to skip both archive downloads for the same cells.
- Both potential calculations use float32 inference on CPU. Last digits can differ with libraries and batching. ASE BFGS starts from deterministic cells. The optimizer criterion of 0.05 applies to both position and cell degrees of freedom in the Frechet filter. All 68 optimization runs converged here.
- This pipeline writes to `reports/012` through `reports/017` and leaves experiment 011 and the locked split alone. No Materials Project API key or Hugging Face account is needed for the two models evaluated.

### Replaying the profile comparison

If the structure archives in `cache/012` and the included candidate predictions are available, start at `014_profiles.py`. It verifies both archives, downloads any missing tables in the [source manifest](experiments/profile_sources.json) into `cache/014`, checks the hashes, compares the two sets of predictions on the original 117 structures to 10⁻⁵ eV per formula unit and checks all 17 reconstructed DFT profiles. Missing source files require internet access. The [profile plan](experiments/014_protocol.md) uses the full candidate pool for predictions. The DFT hull only uses records with OK status, convergence and no custodian errors. The valid-only sensitivity also removes failed records from model selection and calibration.

We use columns one and two of each digitized file from [Figure 2](https://github.com/caneparesearch/project_NLO_DFT/blob/0c1754861f4a4151f7283ea0c2c2399c95d7c970/figures/codes/Figure2.py). Co, Ti and Mn_Fe report capacity Q in mAh/g. We use x = 1 − Q / Qₜₕ with Qₜₕ = 96485.33212 / (3.6 M), where M is the fully sodiated molar mass in g/mol. All other files use x directly. The comparison normalizes each integral by the common window length. Summaries give each mixture equal weight. Never pool the five calibrant curves into the six-mixture measurement estimate.

The [selection replay](experiments/015_protocol.md) runs offline from the exported candidates and original ground states. Random selection uses NumPy seed 15 and 500 rankings per system. Rankings are nested across budgets except for the evenly spaced control. The [endpoint variant](experiments/015_addendum.md) was added after seeing Co–Ni. Bootstrap intervals use paired whole-system changes, 10,000 resamples and seeds 14 and 15 respectively. Negative changes favor the method over its baseline. The small groups share metals and source workflows.

## Applying the frozen CHGNet calibration to structures

The [prediction command](experiments/predict_profiles.py) accepts a JSON object mapping unique candidate IDs to pymatgen Structure dictionaries, as produced by `structure.as_dict()`. Supply ordered NaₓTMO₂ structures, including both endpoints for every system. Use a single metal or two equimolar metals. Include intermediate x and competing orderings to resolve plateaus. This is single-point inference on the supplied geometries. Use relaxed candidates comparable to those in the benchmark. Run different material families separately if they share the same composition and should not compete on a common hull.

```powershell
.\.venv\Scripts\python.exe experiments\predict_profiles.py cache\012\doubleTM_structures.json cache\014\new_predictions.csv
```

Choose a fresh output filename for each run. The example uses the ten existing mixtures as a replay. For new data, replace the first path with the structure JSON. The command reads only the structure input, model, Na reference and saved calibration parameters. It writes four sets of plateaus with endpoint IDs, ordering the metal symbols alphabetically. The reference CSV files retain the source authors' metal order. Treat predictions outside the calibration domain as exploratory. Preserve the raw output before opening any new labels.

For independent validation, keep measured curves in a separate file. The [optional CSV template](experiments/independent_curves_template.csv) takes one row per point. Record a curve ID, formula, phase, x or specific capacity and starting x, voltage versus Na/Na⁺, charge or discharge, cycle, current or C-rate, temperature, cutoff voltages and source. Keep each cycle and direction separate, preserve point order and leave unknown fields empty. For DFT data, retain unsuccessful attempts, structure IDs, relaxation settings, total energy per cell and the consistently computed Na metal energy per atom.

### Additional calibration options

The default still exports the original four profile variants. For the ten equimolar pairs in the study, the following command exports seven variants.

```powershell
.\.venv\Scripts\python.exe experiments\predict_profiles.py cache\012\doubleTM_structures.json cache\017\new_predictions.csv --loading --experimental
```

- `--loading` adds `chgnet_loading` from the DFT regression on 203 usable single-metal configurations. This is the simpler competitor from [016](experiments/016_protocol.md). On this sample it reduced mean-voltage error while increasing profile error relative to `chgnet_curve`. The geometry variant is available in the study code for comparison.
- `--experimental` adds `chgnet_experiment` and `chgnet_experiment_parents` from the [measured calibration](experiments/017_protocol.md). It requires exactly two different metals among Co, Fe, Mn, Ni and Ti in equal proportions. The former uses the five-metal constant and the latter uses the mean of the two constituent offsets. The output spans the supplied hull. Only the digitized mixture windows were evaluated. Treat extrapolated segments and untested conditions with caution.

The prediction command reads saved parameters and model inputs. It needs no new voltage labels. To regenerate fitted parameters, run 016 and 017 after 014. Experiment 016 uses the cached structure archives and the 014 inputs and scores. Experiment 017 uses the exported candidates and the 014 digitized files. Both scripts verify the source measurement files and fetch any missing ones. The local PDFs motivated the hypotheses and are unnecessary for fitting. Do not redistribute the papers as part of a code package.

The new intervals use 10,000 paired whole-system resamples with seeds 16 and 17. In 016, each omitted-metal column removes mixtures containing that metal from scoring. In 017, `omit_min` and `omit_max` omit one evaluation mixture at a time, whereas `_omit_METAL` in the method column changes the calibration set. The reassignment and common-support controls were added after inspecting the initial results. The original assignment in `permutations.csv` follows Co, Fe, Mn, Ni and Ti. In `common_support.csv`, every error uses only the x interval observed in the mixture and both pure-metal references. The arithmetic average of those two measured curves is integrated exactly against the mixture by inserting all linear zero crossings.

## Output dictionary

| File under reports | Contents |
|---|---|
| [012/summary.json](reports/012/summary.json) | Model-specific reference scans, input and code hashes, error summaries, paired intervals and reference sensitivity |
| [012/exposure.csv](reports/012/exposure.csv) | Formula and candidate ID screen for each development endpoint and external state. Blank ID fields are inapplicable for external states |
| [012/geometry.csv](reports/012/geometry.csv) | Same-cell hits on the 437 scored endpoint occurrences, including a matching archive row number when found |
| [012/dev_pairs.csv](reports/012/dev_pairs.csv) | Complete development pairs only, with predictions in volts |
| [012/ground_states.csv](reports/012/ground_states.csv) | Energies in eV per TMO₂ and sodium fraction x for the 117 source states |
| [012/external_full.csv](reports/012/external_full.csv) | Full-range predictions using supplied, unrelaxed starting and generated relaxed geometries |
| [012/external_steps.csv](reports/012/external_steps.csv) | Voltages between adjacent DFT hull states. Weight by x₁ − x₀ to reconstruct each full reaction |
| [012/relaxations.json](reports/012/relaxations.json) | Both optimized cells, atomic numbers, fractional coordinates, energy per atom, convergence and forces |
| [012/reference_sensitivity.csv](reports/012/reference_sensitivity.csv) | Alternative DFT energies for the same endpoint orderings with fixed sodium reference |
| [013/mixed_predictions.csv](reports/013/mixed_predictions.csv) | Raw and calibrated estimates by pair, including the simple average of single-metal DFT voltages |
| [013/summary.json](reports/013/summary.json) | Offsets, MAE, RMSE, signed bias, worst absolute error and leave-one-metal-out reporting sensitivity |
| [014/candidates.csv](reports/014/candidates.csv) | Structure IDs, DFT validity, predicted eV/atom and Na-referenced energies per TMO₂. Missing DFT values denote unusable calculations |
| [014/hull_check.csv](reports/014/hull_check.csv) | Reconstructed and published state counts and integrated differences |
| [014/profiles.csv](reports/014/profiles.csv) | Predicted and reference plateaus on each interval from x0 to x1 |
| [014/dft_comparison.csv](reports/014/dft_comparison.csv) | Full profile and mean-voltage errors, including a valid-only sensitivity |
| [014/measurement_comparison.csv](reports/014/measurement_comparison.csv) | Observed windows, file identities, experimental errors and matched-window DFT errors |
| [014/summary.json](reports/014/summary.json) | Calibration knots, code hashes, paired system intervals and scoring sensitivity by metal |
| [015/rankings.csv](reports/015/rankings.csv) | First 24 candidate IDs for each nested deterministic selector |
| [015/systems.csv](reports/015/systems.csv) | Profile error conditional on endpoint coverage, attempts, usable records and ground-state recovery per system and budget |
| [015/summary.csv](reports/015/summary.csv) and [contrasts](reports/015/contrasts.csv) | Equal-weight means and paired differences between selectors. Random results average over repeated selections |
| [016/paper_inventory.csv](reports/016/paper_inventory.csv) | Local PDF inventory and screening decisions, with DOI, page count and SHA-256 |
| [016/features.csv](reports/016/features.csv) | Metal–oxygen bond mean and site spread in Å and fractional distortion by candidate |
| [016/models.json](reports/016/models.json) and [folds](reports/016/folds.csv) | Frozen coefficients in original units and per-metal validation scores for every penalty |
| [016/systems.csv](reports/016/systems.csv), [metrics](reports/016/metrics.csv) and [contrasts](reports/016/contrasts.csv) | DFT and experimental comparison, descriptor ablations and paired intervals |
| [017/controls.csv](reports/017/controls.csv) and [offsets](reports/017/offsets.json) | Single-metal windows and DFT or measured residuals, with frozen model offsets |
| [017/systems.csv](reports/017/systems.csv), [metrics](reports/017/metrics.csv) and [contrasts](reports/017/contrasts.csv) | Per-mixture and aggregate errors in V, including calibration sensitivity |
| [017/permutations.csv](reports/017/permutations.csv) and [common support](reports/017/common_support.csv) | All metal reassignments and the measured-parent control |

In 012–013, `mean` averages model voltages. In 014–015, it averages candidate energies before constructing the hull. The `ideal` suffix denotes the initial undistorted prototype and `generated` the lowest-energy converged prototype. For profiles, `fixed` reuses the 013 offset, `rebuilt` estimates a constant from model-selected endpoints and `curve` uses five energy knots. The DFT columns come from calculations. The measured labels are digitized literature values.
