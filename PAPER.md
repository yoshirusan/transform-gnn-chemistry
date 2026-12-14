# How the choice of DFT reference affects sodium insertion voltages predicted by pretrained potentials

*Research draft · 14 December 2026 · Retrospective computational study*

## Abstract

Frozen CHGNet and MACE underestimated all 17 full-range sodium insertion voltages in a published layered-oxide dataset by averages of 0.488 and 0.472 V. How much of this difference also occurs between density functional theory (DFT) datasets? We found 31 shared compositions in the Materials Project trajectory archive (MPtrj), including six single-metal reactions with structurally similar endpoints. On these six reactions, archive DFT voltages averaged 0.435 V below the external DFT values. The corresponding CHGNet and MACE differences were −0.514 and −0.553 V. The archive comparison therefore accounts numerically for much of the mean discrepancy, although different relaxed structures and calculation settings prevent causal attribution. In a separate test at fixed chemistry and sodium loading, configurations selected by CHGNet and MACE were on average 9.2 and 17.1 meV per TMO₂ above the lowest available DFT energy, compared with 46.4 meV for uniform selection. These results distinguish agreement with a particular voltage reference from the ability to rank competing configurations. Direct workflow comparisons remain unavailable for the ten mixed-metal reactions.

## 1. Research question

Energy differences from pretrained potentials offer a route to voltage screening in sodium cathodes, as explored by [Thameem et al.](https://doi.org/10.1016/j.mtener.2026.102346). A [comparison of eight potentials](https://doi.org/10.14062/j.issn.0454-5648.20250871) also studied voltage profiles constructed from competing vacancy orderings. Two issues complicate interpretation. A model can reproduce its training convention yet disagree with a different DFT target. A correlation across elements spanning a wide voltage range can also conceal errors in ranking candidates of identical composition.

We ask how much of the observed voltage difference is already present between two DFT datasets, and whether the same models select low-energy configurations at fixed composition. The [original comparison](experiments/012_protocol.md) preceded external scoring. The [workflow and ranking control](experiments/018_protocol.md) was designed after observing those discrepancies. All estimates are descriptive.

## 2. Methods

### 2.1 Data and energy convention

The [Choi et al. preprint, pp. 32–33](https://arxiv.org/pdf/2610.30591) and its [released data](https://github.com/caneparesearch/project_NLO_DFT/tree/0c1754861f4a4151f7283ea0c2c2399c95d7c970/data) provide 117 selected NaₓTMO₂ states across seven single-metal and ten equimolar binary systems. We used the supplied x = 0 and x = 1 endpoints for full reactions. The configuration ranking used all 1,107 supplied candidates before DFT quality filtering. The source used MACE-OMAT-0 in structure preparation. Selection from this screened, DFT-relaxed library does not measure discovery from unrelaxed inputs.

We used [CHGNet 0.3.0](https://doi.org/10.1038/s42256-023-00716-3) and [MACE-MP-0b2 small](https://github.com/ACEsuit/mace-foundations) without fitting to the external data. Both derive from Materials Project calculations. For one electron per Na and energies in eV per TMO₂, the mean voltage in V is

```text
V = E(Na metal) + [E(x₀) − E(x₁)] / (x₁ − x₀).
```

The potentials used their own bcc Na minima from 61 lattice constants between 3.70 and 4.90 Å, −1.28902 and −1.29617 eV/atom. We used the authors’ −1.31 eV/atom for the external DFT and −1.3112556 eV/atom from the lowest retained bcc archive representative for MPtrj. Their 0.00126 V difference is too small to explain the observed gap by itself.

### 2.2 DFT settings and limits of verification

| Setting | Materials Project comparison | External tight relaxation |
|---|---|---|
| Electronic treatment | Selected frames are labeled PBE for Ti-only oxides and Na metal, PBE+U for the other oxides | PBE, PAW PBE_54, MPRelaxSet Hubbard treatment |
| Plane-wave cutoff | 520 eV in the standard MPRelaxSet recipe | 680 eV |
| Sampling and convergence | Standard recipe uses a k-point mesh. Detailed settings vary by historical task and are absent from this extract | KSPACING 0.3 Å⁻¹, electronic tolerance 10⁻⁶ eV/atom, force threshold 0.02 eV/Å |
| Dispersion | No IVDW setting in the standard recipe | D3(BJ), IVDW = 12 |
| Magnetic initialization | Not verified per archive task | Ferromagnetic start |

The [single-metal](https://github.com/caneparesearch/project_NLO_DFT/blob/0c1754861f4a4151f7283ea0c2c2399c95d7c970/scripts/dft_prep_from_mace_singleTM.py) and [mixed-metal](https://github.com/caneparesearch/project_NLO_DFT/blob/0c1754861f4a4151f7283ea0c2c2399c95d7c970/scripts/dft_prep_from_mace_doubleTM.py) input generators inherit the U settings. The [MP oxide values](https://docs.materialsproject.org/methodology/materials-methodology/calculation-details/gga+u-calculations/hubbard-u-values) and [MPRelaxSet configuration](https://github.com/materialsproject/pymatgen/blob/v2024.11.13/src/pymatgen/io/vasp/MPRelaxSet.yaml) give Co 3.32, Cr 3.70, Fe 5.30, Mn 3.90, Ni 6.20 and V 3.25 eV, with no Ti U. We found no documented switch of functional or explicit U override. The archived labels and scripts cannot establish the exact U values, PAW files or settings used in every completed job. The [second-relaxation generator](https://github.com/caneparesearch/project_NLO_DFT/blob/0c1754861f4a4151f7283ea0c2c2399c95d7c970/scripts/dft_generate_2ndrelaxation_run.py) specifies 520 eV **and retains IVDW = 12**. The earlier +0.100 V mean target shift therefore cannot isolate dispersion.

### 2.3 Matching the archive

We screened 1,580,484 frames in the [September 2022 MPtrj archive](https://github.com/materialsproject/public-docs/blob/main/services/ml-and-ai-applications/mptrj.md) by reduced composition. Of 117 states, 31 had composition matches. None passed the earlier strict same-cell test, which required equal atom counts, equal volumes rounded to four decimals and lattice and site agreement within 0.001 Å. That test misses alternative cell representations.

For each task we used the smallest available reverse calculation index and the latest retained ionic step at that index. These are trajectory representatives, with no independent convergence guarantee. We normalized raw cell energies by formula-unit count. First we took the lowest representative energy per shared composition. This can select different polymorphs. We then restricted selection to structurally similar entries using pymatgen StructureMatcher with element matching, primitive reduction, supercells, volume scaling, 20% lattice tolerance, 5° angle tolerance and 0.30 normalized site tolerance. We report the lowest energy passing that filter. A sensitivity check excluded reactions with a volume per atom mismatch above 10% at either endpoint.

For model M, external geometry X and archive geometry A, the following identity separates three signed contributions.

```text
M(X) − DFT_external(X) = [M(A) − DFT_MP(A)]
                      + [M(X) − M(A)]
                      + [DFT_MP(A) − DFT_external(X)].
```

The final term includes both workflow and structure differences. The middle term measures the geometry response of the model. It cannot determine how either DFT method would respond to the same change of geometry. Archive agreement is an in-domain diagnostic because these structures may have contributed to pretraining.

### 2.4 Ranking competing configurations

We retained 1,098 DFT records after excluding seven parse failures and two unconverged jobs. For each system and x with at least two usable candidates, we selected the lowest model energy. We measured the selected candidate’s DFT energy above the minimum in that group. The uniform-selection expectation is the mean excess energy of all candidates. We also assessed the order of candidate pairs separated by more than 10 meV per TMO₂ in DFT, giving half credit for model ties. Each metric is averaged first across eligible loadings within a system, then equally across systems. Neither a sodium reference nor a composition-only voltage offset affects this ordering.

## 3. Results

![Matched voltage discrepancies and energy ranking by chemical system](reports/018/control.png)

**Figure 1.** A shows archive DFT voltages on structurally similar endpoints and model voltages on external endpoints, all relative to external DFT. B compares the excess DFT energy of model selections with uniform selection at fixed composition. The horizontal scale in B is linear near zero and logarithmic above 2 meV per TMO₂. [Vector figure](reports/018/control.svg)

### 3.1 The reference difference is comparable with the model discrepancy

All 17 external full-range voltages exceeded both predictions. The mean absolute errors were 0.488 V for CHGNet and 0.472 V for MACE. The models differed by 0.076 V on average. The archive covered both endpoint compositions for seven single-metal systems and structurally similar endpoints for six. Only the sodiated Ti endpoint matched structurally. Ti–Fe had shared compositions at x = 0 and 0.5 only. No binary system supplied a full archive reaction.

| Structurally matched system | External DFT (V) | Archive DFT (V) | Archive minus external (V) |
|---|---:|---:|---:|
| Co | 3.605 | 3.068 | −0.537 |
| Cr | 3.794 | 3.489 | −0.305 |
| Fe | 4.105 | 3.748 | −0.357 |
| Mn | 3.098 | 2.757 | −0.341 |
| Ni | 3.767 | 3.310 | −0.456 |
| V | 2.977 | 2.367 | −0.610 |

The matched archive difference averaged **−0.435 V**. Omitting one reaction at a time gave −0.460 to −0.400 V. The scaled match for MnO₂ allowed a 38.8% volume mismatch. Removing that reaction gave −0.453 V across five systems. Unrestricted composition minima gave −0.722 V across seven, illustrating the sensitivity to polymorph selection. For these seven full reactions the lowest energies over all saved steps gave the same voltages as the task-representative minima. The archive's corrected-minus-uncorrected cohesive energy adjustments cancel between the chosen endpoints after formula-unit normalization.

| Mean signed term on the same six reactions (V) | CHGNet | MACE |
|---|---:|---:|
| Model minus archive DFT on archive structures | −0.092 | −0.110 |
| Model response to replacing archive with external structures | +0.012 | −0.008 |
| Archive DFT minus external DFT | −0.435 | −0.435 |
| Total model minus external DFT | −0.514 | −0.553 |

Terms are rounded independently. The corresponding model MAEs against archive DFT were 0.143 and 0.187 V. The much larger discrepancy against the external workflow is consistent with transfer of the archive energy convention. There is still residual model error. The data do not support assigning the entire difference to model training or to any single DFT setting.

### 3.2 A fixed-geometry dispersion check

We estimated the periodic two-body [PBE-D3(BJ)](https://www.vasp.at/wiki/index.php/DFT-D3) energy on the external endpoints with [simple-dftd3](https://dftd3.readthedocs.io/en/latest/api/python.html), without three-body terms. We used 50.20 Å for two-body interactions and 21.17 Å for coordination. At fixed published Na reference, the D3 energy of the empty oxide minus that of the full oxide averaged +0.430 V on the six matched systems and +0.448 V on all 17. Including the estimated −0.157 eV/atom D3 energy of the archive bcc Na structure reduced these values to +0.272 and +0.291 V.

The published Na reference is rounded and its separate D3 energy is unavailable. Numerical proximity of the oxide-only term to the observed gap does not identify the cause. Neither convention reproduces a full DFT relaxation with and without dispersion. A decisive comparison requires identical starting structures, PAW files, U values, magnetic states and sodium reference protocol, varying dispersion and relaxation settings separately.

### 3.3 Useful ordering persists at fixed composition

The ranking analysis covered 1,023 configurations in 265 competing groups. Of these groups, 202 contributed 1,698 pairs above the energy-gap threshold.

| Selector | Mean excess energy (meV/TMO₂) | Within 10 meV/TMO₂ | Pairwise accuracy |
|---|---:|---:|---:|
| Uniform selection | 46.4 | — | 50.0% expected |
| CHGNet | 9.2 | 83.0% | 80.9% |
| MACE | 17.1 | 70.9% | 71.3% |

Performance varied by chemistry. In Co–Ni, CHGNet achieved only 56.9% pairwise accuracy and a mean excess energy of 45.4 meV/TMO₂. A second descriptive check ranked four binary partners while holding one constituent fixed. Both models selected the highest-voltage partner in four of five overlapping lists. With Ni fixed, both selected Fe–Ni instead of Ti–Ni. The five lists reuse the same ten mixtures.

## 4. Interpretation and limitations

A **single constant offset captured most of the profile improvement**. In ten mixed-metal systems, a CHGNet shift estimated from five single-metal DFT reactions reduced integrated full-range profile MAE from 0.488 to 0.246 V. A loading-dependent correction reached 0.233 V. Its incremental change was −0.014 V with a paired system resampling interval of [−0.068, +0.040]. These data do not establish a benefit from the extra complexity.

Experimental transfer was weak. The loading-dependent DFT correction improved three of six digitized mixture curves. The change in measured profile MAE was −0.060 V [−0.348, +0.205], and Fe–Ni worsened from 0.116 to 0.557 V. Starting stoichiometry, phase, rate and hysteresis remain uncertain. Subsequent measurement-based adjustments reused inspected systems and do not provide independent validation.

The 17 reactions span seven metals and one external workflow. Mixtures share elements and calibrants. The paired intervals use 10,000 whole-system resamples and describe sensitivity within this dataset. Configuration counts do not increase the number of independent chemistries. The [exploratory record](EXPLORATORY_NOTES.md) retains the other calibration, geometry, relaxation and selection analyses, including null results.

## 5. Conclusion

For six structurally matched single-metal reactions, the archive and external DFT datasets already differ by an amount comparable with the apparent voltage error of the potentials. Fixed-composition energy ranking remains useful in the supplied candidate library. The first priority for validation is a matched DFT calculation on mixed-metal endpoints and bcc sodium under both workflows.

## Data and code

The [reproduction guide](REPRODUCE_TRANSFER.md) links the [matched energies](reports/018/energies.csv), [voltage decomposition](reports/018/voltages.csv), [dispersion estimates](reports/018/dispersion.csv) and [ranking results](reports/018/ordering_systems.csv). The analysis uses existing DFT results and local inference. No new VASP calculations were performed.
