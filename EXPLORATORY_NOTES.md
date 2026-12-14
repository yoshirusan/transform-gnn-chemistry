# Exploratory analyses preceding the DFT workflow control

**Archived analysis, superseded by [the current manuscript](PAPER.md).** Sections below document earlier methods, including the development benchmark, generated structures, calibration, budget replay, measurement transfer and unsuccessful geometry features. References to bias describe differences relative to a specified DFT target. The [matched archive control](reports/018/voltages.csv) shows why assigning the full difference to the potentials would be unjustified. The earlier literature measurements were used during exploration and are unsuitable as a fresh test set.

## 2. Methods

### 2.1 Data and scope

Of 186 development electrodes from the [original benchmark](README.md), 160 spanning 66 chemical systems had both required structures. The other 26 are outside this paired comparison. The previously evaluated 57-row historical test was excluded. The development set had already undergone filtering, including a 1–5 V target restriction.

For external evaluation we used the [ground-state tables and relaxed structures](https://github.com/caneparesearch/project_NLO_DFT/tree/0c1754861f4a4151f7283ea0c2c2399c95d7c970/data) accompanying [Choi et al.](https://arxiv.org/abs/2610.30591). They contain 117 selected states across seven single-metal and ten equimolar two-metal NaₓTMO₂ systems. We retained all 17 full reactions and 100 adjacent intervals along the authors' DFT ground-state sequences, without filtering on voltage. The primary reactions span x = 0 to 1. The shorter intervals share endpoints and systems. Sections 3–4 use DFT phase boundaries. Section 5 reconstructs the convex hulls.

The external dataset uses its own DFT workflow, including dispersion corrections and tighter relaxation settings. Its authors also used MACE-OMAT-0 in candidate preparation. This evaluation is external to our development dataset, but cannot establish independence from the entire MACE model family. Measurements enter the diagnostic in Section 5 and the exploratory comparison in Section 7.

### 2.2 Fixed-potential calculation

We used [CHGNet 0.3.0](https://doi.org/10.1038/s42256-023-00716-3) and [MACE-MP-0b2 small](https://github.com/ACEsuit/mace-foundations), without fine-tuning. For the external layered oxides, an energy per atom at loading x was multiplied by 3 + x to give E(x) per TMO₂. Assuming one electron per Na, we calculated the voltage in volts from energies in eV as

```text
V(x₀ → x₁) = E(Na metal) − [E(x₁) − E(x₀)] / (x₁ − x₀).
```

For general development structures, we matched non-Na elemental ratios and normalized the two cells to the same framework content. Each model used its own minimum on a 61-point bcc Na scan from 3.70 to 4.90 Å. The resulting reference energies were −1.28902 eV/atom for CHGNet and −1.29617 for MACE. The external DFT voltages used the [source authors' reference of −1.31 eV/atom](https://github.com/caneparesearch/project_NLO_DFT/blob/0c1754861f4a4151f7283ea0c2c2399c95d7c970/figures/codes/Figure2.py). We also evaluated the unweighted mean of the two predicted voltages.

### 2.3 Withholding the sodiated geometry

We retained the supplied x = 0 structure. For x = 1 the generator consumed only transition-metal identities and assumed a layered O3 prototype with known stoichiometry. We used a 2 × 1 × 1 hexagonal supercell with a = 2.95 Å, c = 15.9 Å and oxygen parameter 0.24 relative to the metal origin. Mixed-metal cells had 1:1 stripes. A second start added strain, shear and seeded atomic displacements. For each potential and system, ASE BFGS relaxed positions and cell variables with a Frechet cell filter, a 0.05 convergence threshold and a 100-step cap. We selected the lowest predicted energy among converged starts. This is a constrained prototype search. It cannot establish the global minimum or generalize to arbitrary cathode frameworks by construction.

### 2.4 Archive exposure and uncertainty

The [Materials Project archive](https://github.com/materialsproject/public-docs/blob/main/services/ml-and-ai-applications/mptrj.md) contains 1,580,484 frames. Because ID lengths differ between snapshots, we used geometry as an independent check. Candidate cells had equal atom counts and volumes rounded to four decimal places in Å³. We required matching lattice entries and a species-preserving periodic site assignment within 0.001 Å. This conservative test can miss translations, alternate cell bases, supercells and closely related structures. An archive hit establishes corpus overlap. It does not establish which frames a particular checkpoint saw during training.

MAE and root mean squared error weight reactions equally. Bias is prediction minus DFT. Paired 95% percentile intervals resample whole chemical systems 10,000 times. The external systems share constituent elements and one computational workflow, so these intervals describe sensitivity to system composition within this sample.

## 3. Results

![Voltage transfer, paired errors and exploratory calibration](reports/012/transfer.png)

**Figure 1.** A compares known-geometry CHGNet predictions with DFT. B shows signed errors for both potentials on the same 17 full reactions. C shows a separate, post hoc calibration on ten mixed-metal oxides. The dashed lines indicate agreement with DFT. [Vector figure](reports/012/transfer.svg)

| Evaluation | Reactions | CHGNet MAE (V) | MACE MAE (V) | Equal mean MAE (V) |
|---|---:|---:|---:|---:|
| Development, complete pairs | 160 | 0.194 | 0.199 | 0.190 |
| External, full-range supplied structures | 17 | 0.488 | 0.472 | 0.480 |
| External, adjacent DFT ground states | 100 | 0.559 | 0.535 | 0.543 |
| External, generated and relaxed x = 1 | 17 | 0.442 | 0.435 | 0.438 |

**Archive overlap was widespread in development.** Of the 160 development pairs, 99 had two geometry matches, 52 had one and nine had none. CHGNet MAE was 0.198, 0.177 and 0.255 V respectively. Nine unmatched pairs provide little evidence about transfer. None of the external geometries matched under this criterion, although 31 of 117 reduced compositions appeared in the archive. Chemistry, reaction windows and DFT conventions also change between sources, so these data cannot isolate a causal effect of overlap.

**Agreement did not guarantee accurate absolute voltages.** Both models underestimated every full-range external reaction. Their predictions differed by 0.076 V on average. The MACE minus CHGNet MAE difference was −0.016 V with a paired interval of −0.059 to +0.042 V. Despite the bias, the Spearman rank correlations with DFT were 0.917 for CHGNet and 0.892 for MACE. Ranking merits separate investigation for prioritizing calculations.

**Geometry relaxation mattered.** All 68 starts converged. The common unrelaxed starting cell performed poorly, with MAEs of 3.194 V for CHGNet and 2.932 V for MACE. After relaxation the generated structures raised all 17 predicted voltages relative to single-point predictions on the supplied structures. The paired MAE changes were −0.046 V [−0.069, −0.025] and −0.037 V [−0.049, −0.026]. Lower error could reflect cancellation of bias when each model relaxes its own sodiated structure. It does not prove superior crystal structure recovery.

**Changing the reference calculation did not eliminate the bias.** We substituted the source's second-relaxation energies for the same endpoint orderings while holding the sodium reference fixed. The alternative full-range targets averaged 0.100 V higher. CHGNet and MACE MAEs became 0.587 and 0.571 V. Both energies and geometries can change between relaxations. This diagnostic cannot isolate a particular DFT correction.

## 4. Exploratory calibration on mixed oxides

After observing the shared bias, we estimated a constant per model from the mean DFT-minus-prediction residual on the five constituent single-metal systems Co, Fe, Mn, Ni and Ti. We then applied it to the ten equimolar binary combinations. The calibration function never receives mixture labels. We had already inspected those labels when designing the analysis, so this is a hypothesis-generating comparison.

| Method on the same ten mixtures | CHGNet MAE (V) | MACE MAE (V) |
|---|---:|---:|
| Frozen model | 0.469 | 0.417 |
| Mean correction from both constituent single-metal systems | 0.131 | 0.175 |
| Mean correction from the three other metals | 0.106 | 0.136 |
| Mean correction from all five metals | 0.090 | 0.120 |
| Generated x = 1 with its own five-metal correction | 0.114 | 0.140 |

A simple average of the two constituent DFT voltages gave 0.405 V MAE. With supplied geometries, the five-metal offsets were +0.514 V for CHGNet and +0.486 V for MACE. The largest remaining CHGNet error was 0.238 V. The ten mixtures share calibrants and do not constitute ten independent validations of the correction.

## 5. Predicting voltage profiles from competing configurations

We recorded a [follow-up plan](experiments/014_protocol.md) after inspecting full-reaction results. The candidate pool included 990 additional structures for the same 17 systems. We scored all 1,107 supplied structures with each potential, withholding DFT energies and convergence status from phase selection. For the DFT reference we retained 1,098 usable calculations after excluding seven parse failures and two unconverged results. Reconstructing the lower convex envelope reproduced all 117 source states by sodium content and all 100 plateau voltages. The earlier archive comparison covers the 117 selected structures only.

For each system we subtracted x times the relevant Na reference from the energy per TMO₂ and set the envelope energy at x = 0 to zero. Voltage is the negative slope of this envelope. We averaged the DFT minus model envelope energy over the five single metals at x = 0, 0.25, 0.5, 0.75 and 1. We interpolated that correction linearly, added it to each candidate energy and reconstructed the envelope. The equal mean uses the average of model energies before phase selection. Profile MAE integrates the absolute voltage difference over x, divides by window width and weights each system equally. This penalizes misplaced plateaus even when signed errors cancel in the mean voltage.

![Predicted voltage profiles, matched experimental comparisons and DFT prioritization](reports/014/profiles.png)

**Figure 2.** A illustrates Mn–Ni, where the correction tracked the DFT plateaus closely. B shows all ten mixtures against full-range DFT. C shows all six mixtures with measured curves over their available windows. Diamonds denote the composition-dependent correction. D uses recorded DFT energies for selected candidates. The evenly spaced control chooses model minima at approximately equally spaced indices of the sorted unique loadings, so its subsets can change between budgets. [Vector figure](reports/014/profiles.svg)

| Profile MAE (V) | DFT, 10 full ranges | DFT, 6 measured windows | Measurements, same 6 windows |
|---|---:|---:|---:|
| CHGNet | 0.488 | 0.553 | 0.446 |
| CHGNet + fixed offset from Section 4 | 0.246 | 0.206 | 0.348 |
| CHGNet + offset from reconstructed endpoints | 0.248 | 0.204 | 0.353 |
| CHGNet + composition-dependent correction | 0.233 | 0.214 | 0.386 |
| MACE | 0.462 | 0.560 | 0.474 |
| MACE + composition-dependent correction | 0.243 | 0.256 | 0.352 |
| Equal mean | 0.471 | 0.550 | 0.454 |
| Equal mean + fixed offset | 0.256 | 0.223 | 0.329 |
| Equal mean + composition-dependent correction | 0.230 | 0.223 | 0.366 |

**Most of the DFT improvement came from a constant offset.** The composition-dependent correction reduced CHGNet profile error in nine of ten mixtures. The paired change was −0.255 V [−0.363, −0.138]. Omitting mixtures containing one metal at a time from scoring gave changes from −0.348 to −0.190 V with calibration held fixed. The difference from the fixed offset was only −0.014 V [−0.068, +0.040]. Removing candidates without usable DFT results from model selection and calibration gave 0.239 V. Averaging the two constituent DFT profiles gave 0.551 V. The composition-dependent correction reduced MAE for the full-window **mean voltage** from 0.460 to 0.108 V, a different estimand from profile error.

**Agreement with measurements varied by chemistry.** We used the 11 digitized curves in the [source Figure 2 analysis](https://github.com/caneparesearch/project_NLO_DFT/blob/0c1754861f4a4151f7283ea0c2c2399c95d7c970/figures/codes/Figure2.py). We converted the three capacity axes to x assuming a fully sodiated start and one electron per Na, averaged duplicate x values and linearly interpolated within the observed portion of [0, 1]. The table excludes the five single-metal calibrants. No measured voltages entered calibration. In a supplementary comparison we restricted DFT scoring to the same six mixtures and windows. CHGNet's composition-dependent correction changed profile MAE by −0.339 V [−0.539, −0.117] against DFT and −0.060 V [−0.348, +0.205] against measurements. On Fe–Ni, measured error rose from 0.116 to 0.557 V. DFT itself differed from measurements by 0.369 V on average. Digitization, uncertain starting stoichiometry, phase, rate and hysteresis limit interpretation.

**Two additional single metals provide a limited check outside the five calibrants.** For Cr and V, CHGNet profile error fell from 0.685 to 0.209 V and from 0.765 to 0.238 V, respectively. These two cases come from the same source workflow and their full-reaction targets were already known. They are excluded from the mixture averages.

## 6. Retrospective selection of DFT calculations

We evaluated [candidate selection](experiments/015_protocol.md) separately on all 82 supplied configurations per mixture. The equal-mean selector took the lowest predicted energy at both endpoints, then the largest predicted energy decrease below the current envelope, then candidates closest to the predicted hull. We revealed DFT energies only for selected structures to reconstruct each profile. Failed jobs consumed a slot. For comparison, random selection included one random structure at each endpoint and sampled the remainder without replacement, with 500 repeats per system.

At 12 attempts per system, 119 of 120 selected calculations were usable. All ten profiles could be reconstructed. Mean profile error was 0.067 V versus 0.257 V for random selection, a paired difference of −0.190 V [−0.251, −0.125]. The evenly spaced control achieved 0.072 V, narrowing the difference to −0.005 V [−0.012, +0.0004]. Only 30 of 69 exact published ground-state identifiers were recovered. Some source orderings are equivalent, so identifier recall is a strict criterion.

Co–Ni had the largest error at 0.312 V. The selected x = 1 configuration lay 0.250 eV per formula unit above the DFT minimum. A [post hoc sensitivity analysis](experiments/015_addendum.md) included both Ewald-ranked transition-metal arrangements at each selected endpoint. At the same budget, Co–Ni error fell to 0.164 V and mean error to 0.053 V. Only two mixtures improved, and the mean change of −0.014 V [−0.044, +0.001] was inconclusive. All rankings used an existing, computationally screened library with DFT-relaxed geometries. This exercise establishes neither prospective compute savings nor accuracy from unrelaxed inputs.

## 7. Which additional information helps calibration?

We designed two exploratory analyses after seeing the profiles in Section 5. Neither supplies an independent replication. The first uses only single-metal DFT labels for fitting. The second uses the five single-metal measurements as calibration targets. Neither fits on mixed-metal labels.

### 7.1 Local metal–oxygen geometry

Motivated by the discussion of local coordination in [Q. Liu et al.](https://doi.org/10.1002/smll.74619), we tested whether metal–oxygen geometry explained energy residuals beyond sodium loading. For each metal site we took the six nearest periodic oxygen images within 3.2 Å. We calculated the average and standard deviation across sites of the mean bond length, and the site-averaged absolute fractional bond deviation from each site's mean. These features describe bond lengths and omit angular distortions.

We fitted ridge regression to Na-referenced DFT minus predicted energies using usable configurations of the five calibrants. We removed within-system means, weighted systems equally and standardized predictors within each training fold. A loading-only control included x and three piecewise linear terms with bends at 0.25, 0.5 and 0.75. The [analysis plan](experiments/016_protocol.md) specifies the penalty grid and leave-one-metal-out selection criterion. We applied each fitted correction before building the hull.

| CHGNet correction | Profile MAE vs DFT, 10 mixtures (V) | Full-window mean-voltage MAE (V) |
|---|---:|---:|
| Five-knot envelope correction from Section 5 | 0.233 | 0.108 |
| Loading regression on all usable calibrant structures | 0.251 | 0.094 |
| Loading and bond length statistics | 0.262 | 0.095 |
| Loading and fractional distortion | 0.253 | 0.094 |
| Loading and all three geometric features | 0.258 | 0.097 |

Adding geometry to loading changed profile error by +0.007 V [−0.012, +0.025]. Compared with the Section 5 correction, the change was +0.025 V [+0.001, +0.049]. The loading regression for the equal-energy ensemble reduced full-window mean-voltage MAE from 0.116 to 0.088 V but increased profile error from 0.230 to 0.248 V. The choice of metric changes the preferred method.

### 7.2 Calibrating to measured curves

[M. Liu et al.](https://doi.org/10.1016/j.geits.2025.100299) modeled the discrepancy between simulated and measured terminal voltage under varying operating conditions. Here we have only static cathode profiles. We therefore tested a constant shift, estimated by averaging the mean signed target-minus-prediction errors on single-metal curves. A shared shift used five references. A pair-specific shift averaged the two constituent single-metal offsets. The shifts leave the phase boundaries unchanged.

| Calibration target for CHGNet | Profile MAE vs six measurements (V) | Profile MAE vs DFT on those windows (V) |
|---|---:|---:|
| Uncorrected | 0.446 | 0.553 |
| Full-range DFT, five references | 0.353 | 0.204 |
| DFT on measured single-metal windows, five references | 0.400 | 0.228 |
| Measured single-metal windows, five references | 0.324 | 0.234 |
| DFT on measured single-metal windows, two constituents | 0.395 | 0.225 |
| Measured single-metal windows, two constituents | 0.293 | 0.298 |

The [primary comparison for this follow-up](experiments/017_protocol.md) held the single-metal windows fixed. Changing from DFT to measurements lowered the five-metal shift from +0.644 to +0.404 V. Measured profile error changed by −0.075 V [−0.183, +0.058], with five of six systems improving. Omitting each single-metal calibrant in turn gave measured MAEs of 0.320–0.348 V.

![Per-mixture errors and offset reassignment analysis](reports/017/calibration.png)

**Figure 3.** A compares CHGNet profiles with six digitized measurements. Each diamond uses the mean of the measured offsets of the two parent oxides. Triangles are displaced vertically for visibility. B reassigns the five offsets among the five metals while preserving shared constituents across mixtures. The vertical line marks the original assignment. [Vector figure](reports/017/calibration.svg)

The pair-specific measured shift reduced errors relative to uncorrected CHGNet in all six mixtures, a mean change of −0.152 V [−0.252, −0.061]. Mn–Fe remained difficult at 0.822 V. The pair-specific shift improved on the shared measured shift in three mixtures, with a mean difference of −0.031 V [−0.107, +0.026]. Applying the same two-parent residual method to the DFT reference itself yielded 0.279 V. The pattern thus extends beyond CHGNet.

Two post hoc checks limit the interpretation. First, 20 of the 120 possible assignments of the five offsets, including the original, produced equal or lower MAE. Second, restricting each comparison to the intersection of the mixture and both parent measurement windows allowed direct averaging of the two measured parent curves. This baseline gave 0.399 V MAE versus 0.292 V for pair-corrected CHGNet. CHGNet won only two cases. The average advantage was driven by Ti–Ni, where direct averaging had 1.293 V error. Calibration improved the observed sample average, but these data cannot establish a general benefit from matching the parent identities.
