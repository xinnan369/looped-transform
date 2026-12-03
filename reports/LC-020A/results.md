# LC-020A · Frozen-prediction count calibration

**COMPLETE / READY_FOR_REVIEW**. The same internal-only search selected one threshold per arm. Each selected threshold was applied once offline on the same 316 official ledgers. All raw localization scores, candidate coordinates, identities, ownership, order and the strict 0.05 floor were preserved. Local nAP is identical before and after within every arm. The task used zero model forwards and optimizer updates.

## Internal calibration

| Arm | Selected τ | Objective | Cleaned MAE at .30 → selected | Cleaned RMSE at .30 → selected | LOO τ frequencies | LOO MAE / RMSE |
|---|---:|---:|---:|---:|---|---:|
| F4 | 0.31 | 0.981213 | 16.875 → 15.750 | 21.885 → 22.522 | 0.30 × 4, 0.31 × 36 | 17.950 / 25.591 |
| S3+U1 | 0.31 | 0.861753 | 17.300 → 14.000 | 21.987 → 20.102 | 0.31 × 40 | 14.000 / 20.102 |
| U4 | 0.31 | 0.784048 | 19.975 → 13.975 | 26.169 → 22.727 | 0.31 × 40 | 13.975 / 22.727 |

Each LOO fold fits on 39 internal images with fold-specific baseline normalization and scores the excluded image. These folds are descriptive and do not select the official thresholds. Internal original counts incorporate the 11 audited out-of-bounds annotation records. The threshold objective uses the cleaned internal labels.

## Official comparison

| Arm | Count policy | τ | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F4 | original | 0.30 | 20.170886 | 28.028354 | 20.275316 | 28.129841 | 20.275316 | 26.066456 | 33.819620 | 45.553797 | 0.353603 |
| F4 | calibrated | 0.31 | 16.481013 | 26.013872 | 16.484177 | 25.966690 | 16.484177 | 22.034810 | 30.034810 | 41.870253 | 0.353603 |
| S3+U1 | original | 0.30 | 20.186709 | 28.871332 | 20.234177 | 28.943419 | 20.234177 | 25.310127 | 33.234177 | 44.556962 | 0.354639 |
| S3+U1 | calibrated | 0.31 | 17.189873 | 28.639620 | 17.180380 | 28.567874 | 17.180380 | 22.452532 | 30.395570 | 41.458861 | 0.354639 |
| U4 | original | 0.30 | 19.905063 | 27.004336 | 20.015823 | 27.082679 | 20.015823 | 25.015823 | 32.591772 | 44.579114 | 0.354199 |
| U4 | calibrated | 0.31 | 16.449367 | 27.018161 | 16.433544 | 26.944094 | 16.433544 | 21.984177 | 29.579114 | 41.553797 | 0.354199 |

Arms improving both original-label count errors after calibration: **F4, S3+U1**. Calibrated arms beating calibrated U4 on all three point estimates: **none**.

| Prespecified contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |
|---|---:|---:|---:|
| F4:calibrated-original | -3.689873 [-5.414636, -1.911313] | -2.014482 [-5.509362, +1.486156] | +0.000000 [+0.000000, +0.000000] |
| S3+U1:calibrated-original | -2.996835 [-4.768987, -1.091772] | -0.231712 [-3.874239, +3.148161] | +0.000000 [+0.000000, +0.000000] |
| U4:calibrated-original | -3.455696 [-5.075949, -1.648655] | +0.013825 [-3.959868, +3.867443] | +0.000000 [+0.000000, +0.000000] |
| F4:calibrated-U4:original | -3.424051 [-5.085443, -1.651820] | -0.990465 [-4.070882, +2.029586] | -0.000596 [-0.003748, +0.002442] |
| F4:calibrated-U4:calibrated | +0.031646 [-1.088845, +1.170965] | -1.004289 [-2.369269, +0.551761] | -0.000596 [-0.003748, +0.002442] |
| S3+U1:calibrated-U4:original | -2.715190 [-4.702690, -0.553639] | +1.635284 [-2.745885, +5.715189] | +0.000440 [-0.002376, +0.003203] |
| S3+U1:calibrated-U4:calibrated | +0.740506 [-0.411392, +2.012737] | +1.621459 [+0.021481, +3.444987] | +0.000440 [-0.002376, +0.003203] |

Intervals resample paired image IDs 2,000 times with seed 2000, with fixed thresholds and pooled AP recomputed for each draw. They condition on the selected thresholds and one training seed. Original-label spatial GAME(1–3) are unavailable on images with out-of-bounds GT. The cleaned GAME values in the table use the audited labels.

## Error decomposition and tails

| Arm | Count policy | Global bias² | Global residual variance | High bias | High variance | High contribution to global MSE | High top-10 squared-error share | High TP / FP / FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F4 | original | 131.523 | 654.065 | +19.234 | 1320.684 | 572.456 | 42.3% | 16736 / 9826 / 7736 |
| F4 | calibrated | 3.163 | 673.559 | -7.271 | 1524.179 | 534.000 | 60.0% | 15752 / 7974 / 8720 |
| S3+U1 | original | 104.027 | 729.527 | +14.953 | 1591.409 | 614.576 | 46.4% | 16561 / 9543 / 7911 |
| S3+U1 | calibrated | 7.861 | 812.367 | -10.822 | 1909.043 | 686.076 | 65.0% | 15647 / 7699 / 8825 |
| U4 | original | 136.505 | 592.729 | +14.972 | 1167.504 | 471.228 | 43.2% | 16615 / 9491 / 7857 |
| U4 | calibrated | 3.825 | 726.156 | -11.346 | 1590.133 | 582.019 | 65.9% | 15629 / 7661 / 8843 |

| Arm | High ΔTP | High ΔFP | High ΔFN | High Δduplicate FP | High Δnear-localization FP | High Δbackground FP |
|---|---:|---:|---:|---:|---:|---:|
| F4 | -984 | -1852 | +984 | -1499 | -301 | -52 |
| S3+U1 | -914 | -1844 | +914 | -1493 | -306 | -45 |
| U4 | -986 | -1830 | +986 | -1458 | -324 | -48 |

- F4 changes global MSE by -108.867, comprising -128.360 from squared bias and +19.493 from population error variance. The high-density contribution changes by -38.456.
- S3+U1 changes global MSE by -13.326, comprising -96.166 from squared bias and +82.840 from population error variance. The high-density contribution changes by +71.500.
- U4 changes global MSE by +0.747, comprising -132.680 from squared bias and +133.427 from population error variance. The high-density contribution changes by +110.791.

MSE equals squared signed bias plus population error variance. The group contribution divides the group's sum of squared errors by 316. A threshold can remove TP and FP together, and lower mean bias or FP can coexist with an unchanged or larger error variance. Local AP uses the frozen raw pool, so it stays fixed while owned counts can change. The files rank large squared-error contributions descriptively with no image exclusion.

## Interpretation

A scalar count policy can change counting behavior independently of the localization ranking. The remaining high-density errors are descriptive and do not distinguish a feature, geometric or ranking mechanism. A separate count head remains a possible later hypothesis if scalar calibration leaves material counting error, but this analysis supplies no evidence that an added head would outperform calibrated U4. The benchmark was previously exposed and this is a one-seed screening result.

[Frozen thresholds](freeze.json) · [Internal curves](internal_curve.csv) · [LOO](internal_loo.csv) · [Official summary](results/official_summary.csv) · [Per-image counts](results/official_per_image.csv) · [FP changes](results/official_threshold_changes.csv) · [Tail contributions](results/official_paired_error_contributions.csv) · [AP byte-parity evidence](results/raw_ap_invariance.json) · [Paired bootstrap](results/official_paired_bootstrap.csv)
