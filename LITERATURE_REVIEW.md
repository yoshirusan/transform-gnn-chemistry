# Sodium-ion cathode voltage prediction

**Literature review for experiments 011–018 · 14 December 2026**

## DFT reference audit for the revised study

The [revised study](PAPER.md) supersedes the original interpretation of a shared model bias. The [MPtrj description](https://github.com/materialsproject/public-docs/blob/main/services/ml-and-ai-applications/mptrj.md) describes an archive of PBE and PBE+U trajectories. The external [Choi et al. methods, pp. 32–33](https://arxiv.org/pdf/2610.30591) specify MPRelaxSet-based PBE with Hubbard corrections, PAW PBE_54, tighter relaxation and D3(BJ). Their [second relaxation code](https://github.com/caneparesearch/project_NLO_DFT/blob/0c1754861f4a4151f7283ea0c2c2399c95d7c970/scripts/dft_generate_2ndrelaxation_run.py) also specifies IVDW = 12. The published setup does not identify a switch to a different exchange-correlation functional. Exact settings for individual archive frames remain uncertain. See the [matched comparison](reports/018/voltages.csv) before interpreting the earlier work below.

## Review of the local Papers folder

The [inventory](reports/016/paper_inventory.csv) lists 93 distinct PDFs totaling 1,151 pages. I checked titles, first pages and searchable text for relevance to sodium cathodes, voltage prediction, crystal structure and model evaluation. I reviewed the relevant sections of the eight papers below in more detail. This was a targeted screening of a local collection. The companion text files do not count as additional papers.

| Paper and pages in the PDF | Relevance and decision |
|---|---|
| [Q. Liu et al., Small](https://doi.org/10.1002/smll.74619), pp. 6, 9, 23–24 | The review links local metal–oxygen geometry to electronic structure, discusses sodium ordering and describes physically motivated features. This motivated testing six-neighbor bond statistics in [016](experiments/016_protocol.md). The specific regression and controls are ours. |
| [M. Liu et al., Green Energy and Intelligent Transportation](https://doi.org/10.1016/j.geits.2025.100299), pp. 11–14 | Their model learns the residual between a simulated whole cell and measured terminal voltage using operating conditions. We adapted the residual idea in [017](experiments/017_protocol.md) using static reference shifts. Cell-level errors and cathode equilibrium errors are different quantities. |
| [T. Chen et al.](https://doi.org/10.1016/j.geits.2025.100294), pp. 4–6 | They evaluate manufacturing predictors using permutation importance. We tested descriptor groups separately and later permuted the five calibration assignments. Our assignments preserve the fact that several mixtures share a metal. |
| [B. Zhang et al.](https://doi.org/10.1002/cnl2.70180), pp. 9–11 | The review concerns cycle life and the effects of material and operating conditions. Keep current, temperature and cycle as explicit metadata in future validation. Cycle life is a different prediction target. |
| [S. Qiao et al.](https://doi.org/10.1016/j.jechem.2026.02.052), pp. 1–3 | The study treats distortion and redox in a cyanide framework. A Prussian blue analogue cannot be represented by the present six-oxygen shell or NaₓTMO₂ energy normalization. |
| [X. Zhang et al.](https://doi.org/10.1016/j.jechem.2026.02.006), pp. 1, 8, 12 | Vanadium phosphate heterostructures combine phases and interfacial effects. A separate benchmark would require phase fractions, active mass normalization and a framework-specific reaction. |
| [Y. Yang et al.](https://doi.org/10.1016/j.jechem.2026.02.004), pp. 1, 9 | Low-temperature polyanion performance depends on interface engineering. Its rate-dependent measurements cannot directly label these layered oxide profiles. |
| [Y. He et al.](https://doi.org/10.1016/j.jechem.2026.03.007), pp. 1–2 | NASICON denotes a solid electrolyte in this paper. Conductivity and interfacial resistance are outside the prediction target. |

I found no additional directly matched structure and measured-voltage dataset for the ten layered mixtures in this folder. The new studies reuse the original public data. The strongest new observation is how much calibration depends on the target and sodium window. The negative result for simple local geometry descriptors limits a claim that adding physical features alone will improve profile fidelity.

## Update following external evaluation

The [2026 comparison of eight pretrained potentials](https://doi.org/10.14062/j.issn.0454-5648.20250871) evaluated vacancy configurations, convex-hull plateaus and integrated errors on four cathodes. It identifies sensitivity to small energy differences between competing orderings. Convex-hull voltage prediction itself is established prior work.

The [Choi et al. preprint](https://arxiv.org/abs/2610.30591) examines phase stability, redox and distortions in sodium layered oxides. Its [released calculations](https://github.com/caneparesearch/project_NLO_DFT/tree/0c1754861f4a4151f7283ea0c2c2399c95d7c970/data) enable a distinct test of whether calibrating potentials on single metals helps predict mixed-metal profiles. We used the supplied, pre-screened candidate pool. The [updated study](PAPER.md) compares calibration against DFT and digitized experimental curves over common sodium windows. Independent validation on new mixtures remains the key gap.

I would target [Computational Materials Science](https://shop.elsevier.com/journals/computational-materials-science/0927-0256) for a computational transfer study. Its scope emphasizes novelty in interpretation and reusable data and code. Before submission, validate the frozen correction externally, document redistribution permissions and archive the reproducible package. The original development review below records the rationale for the experiments.

## Development review for experiment 011

The most useful question for this project is how reliably a model can estimate voltage **before the discharged crystal is known**. A second question is how much accuracy can be recovered by generating and relaxing candidate structures. Both are relevant to screening. The current best result mainly describes a later stage where both geometries are available.

This focused review covers recent journal articles and explicitly marked preprints, including the December 2026 issue of *Energy and AI*. It uses accessible methods, results, abstracts and dataset listings. Where splits or full data were unavailable, the numbers below are attributed to the authors. No external benchmark was rerun.

## Closest papers

| Study | What they did | What it means for this project |
|---|---|---|
| [Thameem et al., Materials Today Energy, August 2026](https://doi.org/10.1016/j.mtener.2026.102346) | Compared dual-branch predictors on Materials Project. A graph transformer led there. For 40 layered oxides checked with additional DFT, relaxed energies from UMA and MACE beat the transformer. UMA reached 0.11 V MAE. They used UMA to screen 35,460 compositions. | Strongest direct precedent for computing voltage from a pretrained potential. The 40 DFT cases and 35,460 predictions have different evidentiary value. Benchmark CHGNet against UMA and MACE on identical inputs. |
| [Shamili, Shibi & Sudha, PCCP, 2026](https://doi.org/10.1039/D6CP00643D) | Combined a three-layer TransformerConv encoder of the discharged crystal with oxidation-state features in a tabular neural network. Across 5,355 multi-ion electrodes, they report 0.39 V overall and 0.41 V for Na on a 70/15/15 split. | Useful single-structure comparator. It needs the discharged state, whereas our fallback uses the host plus both formulas. A split ratio alone does not establish chemical separation. |
| [Akter, Faruque & Momeni, October 2026 revision, preprint](https://arxiv.org/pdf/2605.27229v2) | Started with 292 charged-only cases. Random folds favored classical models. Holding out chemical clusters favored CHGNet and MACE transfer models at 0.70 and 0.71 V MAE. Model disagreement guided 154 new DFT labels. On 101 separate converged DFT cases, MACE improved from 1.253 to 1.027 V. | A harder discovery task. The independent cases were selected across predicted voltage ranges, with 101 of 150 calculations converging. Test the host branch under distribution shift and report failures. |
| [Meng et al., Journal of Physical Chemistry Letters, August 2026](https://doi.org/10.1021/acs.jpclett.6c02595) | Built nonlinear features by symbolic regression and fitted Extra Trees. Reported test R² of 0.90. Investigated Na₅Co₂S₅ with electronic structure and charge analysis. | A practical baseline for small samples. Learn expressions inside training folds. R² depends on the voltage spread and cannot be converted to MAE from the abstract. |
| [Cai et al., Energy Storage Materials, December 2025](https://doi.org/10.1016/j.ensm.2025.104710) | Used matched Li/Na compositions, transfer learning and a model of the voltage shift. Reported 0.07 V MAE and R² of 0.9436 in that setting. | Worth testing when a Li analogue exists. Report analogue availability and hold out matched frameworks together. The reported MAE cannot be assumed for arbitrary Na hosts. |

## How recent papers support a materials claim

- [Nguyen et al., Energy and AI, December 2026](https://doi.org/10.1016/j.egyai.2026.100868) fine-tuned MatterGen using about 12,000 Na-containing structures, generated 56 candidates, relaxed and filtered them, and studied nine by first principles. They examined charge compensation and redox centers. Negative formation energy relative to the elements alone cannot establish stability against decomposition.
- [Advanced Functional Materials, October 2026](https://doi.org/10.1002/adfm.78592) used literature trends in dopant classes to design an Al–B–F co-doped P2 cathode, then measured 142.8 mAh/g at an average 3.53 V. These are material properties, distinct from prediction errors.
- [Vepa, June 2026, preprint](https://arxiv.org/abs/2606.23725) reported 0.67 V raw error against six audited experimental literature cases. Only two had all three of model, database and experimental values. The result motivates checking the reference for each reaction. It cannot establish a universal DFT correction.
- [Gao & Karlsen, March 2026, adjacent Li study](https://journovapublishing.com/journals/ijeics/article/view/7) compared true charged formulas and complete Li removal under chemical-system holdout. Their comparison motivates a specific Na test on partially sodiated charged structures. It is also relevant prior art for a claim about endpoint information.
- [November 2026 review in Batteries](https://www.mdpi.com/2313-0105/12/11/474) provides broader context on graph models, transfer learning and the range of cathode properties used for screening.

## What the existing predictions show

I used [development predictions](reports/011/dev_oof.csv) only. Each value below is a mean over rows and ten out-of-fold repeats. Both models in each row are scored on exactly the same electrodes.

| Subset | Rows | Chemical systems | Host + formulas MAE | Balanced model MAE |
|---|---:|---:|---:|---:|
| Both structures available | 160 | 66 | 0.5074 V | 0.1944 V |
| Incomplete pair | 26 | 15 | 0.3763 V | 0.3763 V |
| Development total | 186 | 80 | 0.4891 V | 0.2198 V |

One chemical system appears in both subsets. The fallback is the same host model, so the identical scores on incomplete pairs are expected. The 0.3130 V difference on complete pairs includes a change of method and input information. It cannot be attributed to geometry alone. The host model still uses both endpoint formulas, which may be unavailable during early discovery.

**Missing structures cluster by chemistry.** Eight of 12 sulfide/selenide rows lack a pair, compared with four of 64 oxides. Two fallback cases, Na0-0.5Nb2(PO4)3 and Na0-1ReO3, account for 37.1% of the fallback's total absolute error. Check their reaction definitions and structures before proposing a correction. Keep them in the evaluation.

**Potential pretraining overlap remains open.** [CHGNet's MPtrj description](https://github.com/CederGroupHub/chgnet#mptrj-dataset) identifies the September 2022 Materials Project release. The 160 complete-pair estimates use a frozen potential and calculated Na reference, so they repeat across folds. Grouping protects the fitted fallback but cannot remove prior exposure of the potential. Check IDs, composition and structure matches. Treat unmatched IDs with uncertain provenance as unknown.

## Proposed experiment for a paper

1. **Fix the question and inputs.** Compare host only, host plus both formulas, generated discharged structures, and database endpoint pairs on the same complete cases. Preserve residual Na in partially charged compounds. Record which geometry was known at prediction time.
2. **Separate model and geometry effects.** Hold CHGNet fixed while changing the source of geometries. Then hold geometries fixed while comparing CHGNet, MACE and UMA. For each potential calculate its own Na reference. Report single-point and relaxed predictions separately, including failed relaxations.
3. **Test the missing-structure problem directly.** Hide the known discharged geometry from the generation workflow. Generate multiple Na arrangements, relax them and choose using predicted energies alone. Report success rate, conditional MAE and overall MAE including fallback. Compare with a host-only model on those same rows.
4. **Freeze an external evaluation.** The [Thameem et al. Figshare listing](https://figshare.com/s/365c4dd123a1997ae29d) is accessible through the article's shared link and lists a 2.24 GB archive. It is marked privately shared. I could not verify individual files or whether paired coordinates and the 40 DFT labels are included. Confirm those fields, sodium ranges, DFT conventions, duplicates and pretraining exposure before using it. The [Akter et al. preprint](https://arxiv.org/abs/2605.27229) describes a second possible test source. Its screened predictions should not be treated as DFT labels.
5. **Report screening utility.** Alongside MAE, RMSE and chemical-system bootstrap intervals, report coverage, error by material family, the fraction of high-voltage predictions confirmed by DFT at a prespecified threshold, and computational cost. Use an independent experimental comparison only for matched compositions, voltage windows and states of charge.

**Defensible current claim.** A balanced CHGNet calculation with a fallback improved development MAE relative to the project's prior ensemble on filtered Materials Project electrodes. Existing papers already calculate voltages from learned energies. A stronger contribution would quantify how much accuracy survives when endpoint geometries must be inferred for unfamiliar chemistry.
