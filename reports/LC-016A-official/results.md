# LC-016A · SHB official test

**COMPLETE / READY_FOR_REVIEW**. B, C and D each scored 316 images once in serial. A and U use 632 sealed predictions from PRs #84 and #75. The 948 new model-image evaluations added zero updates and downloads.

Evaluation commit `2ee59d89f4c2d90970437a524817812f2e8d5516`. Exit status 0. The five rows use identical image IDs and order. The original policy counts 39,208 GT points, and the cleaned policy removes 87 out-of-bounds points. Raw GAME(1–3) are unavailable because out-of-bounds labels cannot be assigned to grid cells. Raw GAME(0) equals original MAE. Both policies use the same owned count candidates at score > 0.30. Local nAP pools raw native candidates at score > 0.05 and uses cleaned GT following the existing project evaluator.

| Arm | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME(0) | GAME(1) | GAME(2) | GAME(3) | Local nAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 21.012658 | 29.106526 | 21.129747 | 29.230370 | 21.129747 | 26.889241 | 34.351266 | 45.990506 | 0.353881 |
| B | 20.446203 | 28.290816 | 20.601266 | 28.430795 | 20.601266 | 25.898734 | 33.886076 | 45.892405 | 0.347648 |
| C | 21.737342 | 30.100517 | 21.841772 | 30.208558 | 21.841772 | 27.113924 | 34.588608 | 46.386076 | 0.351531 |
| D | 20.958861 | 28.472338 | 21.075949 | 28.615190 | 21.075949 | 25.955696 | 33.715190 | 45.702532 | 0.346593 |
| U | 19.905063 | 27.004336 | 20.015823 | 27.082679 | 20.015823 | 25.015823 | 32.591772 | 44.579114 | 0.354199 |

## Factorial effects and uncertainty

| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |
|---|---:|---:|---:|
| B-A | -0.56646 [-1.82943, 0.69312] | -0.81571 [-2.57426, 0.95268] | -0.00623 [-0.00885, -0.00344] |
| C-A | 0.72468 [-0.27239, 1.75324] | 0.99399 [-0.42741, 2.28644] | -0.00235 [-0.00460, -0.00001] |
| D-B | 0.51266 [-0.51899, 1.51899] | 0.18152 [-1.37827, 1.62308] | -0.00105 [-0.00316, 0.00101] |
| D-C | -0.77848 [-1.99059, 0.42429] | -1.62818 [-3.29315, -0.00673] | -0.00494 [-0.00739, -0.00251] |
| D-A | -0.05380 [-1.34209, 1.20253] | -0.63419 [-2.60857, 1.10490] | -0.00729 [-0.00972, -0.00466] |
| D-B-C+A | -0.21203 [-1.56669, 1.10451] | -0.81247 [-2.58556, 0.97673] | 0.00130 [-0.00184, 0.00460] |
| marginal_remove_shift | -0.67247 [-1.68513, 0.32765] | -1.22194 [-2.74315, 0.31285] | -0.00559 [-0.00754, -0.00354] |
| marginal_remove_HQR | 0.61867 [-0.11250, 1.37184] | 0.58776 [-0.52312, 1.63766] | -0.00170 [-0.00317, -0.00012] |
| A-U | 1.10759 [-0.29763, 2.43679] | 2.10219 [0.21412, 4.18147] | -0.00032 [-0.00326, 0.00237] |
| B-U | 0.54114 [-0.80380, 1.94019] | 1.28648 [-0.85422, 3.55659] | -0.00655 [-0.00960, -0.00361] |
| C-U | 1.83228 [0.54074, 3.17089] | 3.09618 [1.35441, 5.01262] | -0.00267 [-0.00583, 0.00040] |
| D-U | 1.05380 [-0.32919, 2.40522] | 1.46800 [-0.39518, 3.23989] | -0.00761 [-0.01063, -0.00458] |

Errors favor lower values. Local nAP favors higher values. The analysis resamples paired image IDs 2,000 times with seed 2000, recomputing pooled AP for every draw. Marginal removals average over the other factor and all factorial contrasts hold LoopNorm and QP-LCU fixed. Intervals that span zero leave the direction unresolved. These intervals quantify image sampling variation for one trained seed.

## Development and official evaluation

| Arm | Dev MAE / RMSE / nAP | Official cleaned MAE / RMSE / nAP | Params | Dense FLOPs final / four readouts at 512 |
|---|---:|---:|---:|---:|
| A | 17.950000 / 23.834848 / 0.349971 | 21.129747 / 29.230370 / 0.353881 | 1,599,706 | 55,690,395,648 / 84,769,505,280 |
| B | 19.525000 / 24.425908 / 0.344640 | 20.601266 / 28.430795 / 0.347648 | 1,599,706 | 54,941,712,384 / 84,020,822,016 |
| C | 19.025000 / 24.767418 / 0.347184 | 21.841772 / 30.208558 / 0.351531 | 1,598,918 | 41,144,025,088 / 84,743,815,168 |
| D | 18.825000 / 23.617261 / 0.337557 | 21.075949 / 28.615190 / 0.346593 | 1,598,918 | 40,395,341,824 / 83,995,131,904 |
| U | 19.975000 / 26.169161 / 0.353257 | 20.015823 / 27.082679 / 0.354199 | 2,931,206 | 41,144,025,088 / 84,743,815,168 |

The development and cleaned official columns compare different cohorts. The contrast CSV pairs models within each cohort. For development comparisons against U, it reports available point estimates from the historical metrics. A blank field marks an unavailable historical development metric or interval.

## Prior official screening context

| Arm | Original MAE | Original RMSE | Local nAP |
|---|---:|---:|---:|
| M0 | 22.772152 | 30.378623 | 0.347588 |
| M1 | 23.091772 | 31.511451 | 0.350568 |
| M2 | 22.939873 | 31.822540 | 0.351144 |
| M3 | 23.775316 | 32.120274 | 0.352801 |

## Candidate for later SHA review

Propose **B** with fixed comparator U768. A/B/C/D official point-estimate Pareto frontier is A, B. Arms improving both A count errors with nondecreasing nAP are none. The screening rule prioritizes that subset, then lowest original MAE, RMSE and higher nAP, using the Pareto frontier when the subset is empty.

B minus A gives original MAE -0.56646, RMSE -0.81571, and nAP -0.00623. Against U768 the differences are +0.54114, +1.28648, and -0.00655. These are single-seed estimates from a previously exposed architecture-screening benchmark, so candidate selection can capitalize on observed SHB differences. SHB was resealed after this batch. SHA official 182 remains sealed pending a separate fixed protocol.

## Reproduction evidence

[Freeze and ordered hashes](freeze.json) · [Execution binding](results/binding.json) · [Hash inventory](results/evidence.json) · [GPU log](results/execution.log.gz) · [Density, bias and TP/FP/FN](results/official_metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · [Dev vs official rows](results/development_vs_official.csv) · [Dev vs official contrasts](results/development_vs_official_contrasts.csv)

New GPU sweeps including native export took B 25.4 s, C 21.8 s, D 21.6 s. These describe this session only.
