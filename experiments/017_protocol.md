# 017 • Separating the calibration target from the sodium window

Exploratory design after examining the errors from 014 and 016, including the mixed-metal errors. The measured curves have already been inspected. They cannot establish prospective performance. This analysis uses the five single-metal measurements as calibrants for the first time. Do not replace the DFT-only comparisons in 014 or 016.

Freeze CHGNet, MACE and the mean energy predictor, including their candidate selection. No geometry training or relaxation. Use exactly the five single-metal systems from 014. Estimate a constant additive voltage correction as an equal-weight mean of per-system target minus raw model voltage integrated over a window, divided by its width. Compare four choices.

1. Full-range DFT (014 rebuilt).
2. DFT on the same sodium windows as the five single-metal measurements.
3. The five measurements on those windows.
4. The average correction of the two constituent single-metal measurements. Include the paired DFT window control.

Report the uncorrected predictors and DFT as a reference. For each method integrate the absolute error against all six measured mixtures. Compare DFT on those same six windows to separate the effect of changing the target. The main contrast is the five-measurement mean minus the window-matched DFT mean for CHGNet. Report paired 95% intervals by system with seed 17, all cases and sensitivity to omitting one evaluation system. Keep the full aggregation fixed. No fitting on any measured mixture. Also omit each single-metal reference in turn as a calibration sensitivity.

The full-cell modeling paper by M. Liu et al. motivates keeping measurement conditions distinct from equilibrium predictions. A constant offset makes no kinetic or temperature correction. Treat shifts as empirical summaries of the available curves.
