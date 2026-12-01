# LC-009E QP-LCU single-run result

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW / STOP.** The RTX 3090 completed 40 epochs and 7,200 updates in 16m43s. E36–40 EMA final MAE was 17.435 and raw p-only nAP was 0.349467242.

## Frozen E36–40 EMA final gates

| Measure | Result | Gate | Pass |
| --- | ---: | ---: | --- |
| MAE | 17.435 | ≤18.155 | Yes |
| RMSE | 23.662085622 | ≤23.222588272729265 | No |
| Raw p-only nAP | 0.349467242 | >0.3512938785239617 | No |
| Owned FP at δ=.50 | 1641.6 | <1730 | Yes |
| Owned FN at δ=.50 | 1258.2 | <1224.8 | No |
| Sample MAE CV | 3.418274% | <4.555234370687862% | Yes |
| Absolute original final loss drift | 4.123378% | ≤3% | No |
| High-density owned FN at δ=.50 | 739.4 | ≤726.4 | No |

[Joint decision](training_results/decision.json)

| Objective | E31–35 | E36–40 | Relative change |
| --- | ---: | ---: | ---: |
| Original final binary and regression | 0.267367870 | 0.256343281 | -4.123378% |
| HQR total final | 0.286696893 | 0.274136984 | -4.380902% |
| QP-LCU total final | 0.295416737 | 0.282469362 | -4.382749% |

## Comparison within the same epoch window

| Reference | QP-LCU minus reference MAE | RMSE | Raw nAP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| HQR | -0.720 | +0.439497 | +0.003265884 | -119.8 | +29.4 |
| U768 | -1.725 | -2.311709 | -0.001826637 | -88.4 | +33.4 |
| HQR-PRS | -1.060 | +0.244488 | +0.003038018 | -119.2 | +40.8 |
| S768-LN | -1.480 | -1.013111 | +0.003768189 | -117.8 | +45.4 |
| S768 | -2.265 | -2.305496 | +0.003270916 | -119.0 | +30.0 |
| LCSR | -3.370 | -3.034399 | +0.000093230 | -190.2 | +72.2 |
| QACS | -2.920 | -9.270049 | +0.003602326 | +593.0 | -374.2 |
| DQS | -2.850 | -2.470723 | +0.002998346 | -128.4 | +32.0 |
| LCPR | -4.455 | -4.714723 | +0.003959969 | -245.4 | +50.4 |

High-density raw nAP averaged 0.325186316, versus HQR 0.327253938. The comparisons use historical runs on the same internal validation cohort and seed. [All endpoints](training_results/endpoints.csv)

## Training pair signal

E36–40 mean selected adjacent negatives were 112.672 per batch out of 3,103.787 enumerated slots. Inactive crops averaged 0.000%. Mean QP-LCU loss was 0.416621. The selected anchor and negative probabilities averaged 0.442269 and 0.275517. 40 of 40 epochs recorded selected pairs. Selection operates on the training GT and the original model readouts. [Training telemetry](training_results/training.csv)

| Disjoint reason | E36–40 batch mean |
| --- | ---: |
| invalid | 46.5044 |
| assigned | 47.5822 |
| outside frame | 0.0000 |
| anchor cutoff | 1136.2467 |
| no gt | 133.6789 |
| ambiguous | 274.6067 |
| other gt | 89.0867 |
| distance tie | 0.0000 |
| negative better | 45.3222 |
| eligible | 1330.7589 |

Additional overflow and outside-crop eligibility flags averaged 0.0900 and 2.2989 edges per batch. The selected score and distance tier histograms are reported per epoch.

## E40 localization, duplicate competition and retention

| Reference | Density | Delta | QP-LCU minus reference raw AP | Paired 95% interval |
| --- | --- | --- | ---: | ---: |
| HQR | all | 0.05 | +0.000346483 | [-0.002545085, +0.002953369] |
| HQR | all | 0.10 | +0.001168912 | [-0.004047372, +0.005684559] |
| HQR | all | 0.15 | +0.002417775 | [-0.003968746, +0.007478540] |
| HQR | all | nAP | +0.003596417 | [-0.001984650, +0.007897158] |
| U768 | all | 0.05 | -0.000431682 | [-0.004163155, +0.002794783] |
| U768 | all | 0.10 | -0.002840424 | [-0.010502643, +0.005074786] |
| U768 | all | 0.15 | -0.003426326 | [-0.013169890, +0.005847313] |
| U768 | all | nAP | -0.003285802 | [-0.009499197, +0.002769291] |
| HQR | high | 0.05 | +0.001364445 | [-0.001315083, +0.004521307] |
| HQR | high | 0.10 | -0.000751972 | [-0.005962621, +0.005092639] |
| HQR | high | 0.15 | +0.000073690 | [-0.005299728, +0.005592630] |
| HQR | high | nAP | -0.001676854 | [-0.006788685, +0.004476555] |
| U768 | high | 0.05 | +0.002450514 | [-0.001331519, +0.006139624] |
| U768 | high | 0.10 | -0.001038993 | [-0.009144544, +0.006232702] |
| U768 | high | 0.15 | +0.003365933 | [-0.010064177, +0.015279081] |
| U768 | high | nAP | -0.002820877 | [-0.010188730, +0.005785801] |

The paired intervals use 2,000 common image-cluster draws with seed 2000. They describe the observed cohort and seed. [Paired raw AP](training_results/e40_qp_paired_final_raw_ap.csv)

| E40 high density owned δ=.50 | Retained GT | Recovered GT | Lost GT | Net |
| --- | ---: | ---: | ---: | ---: |
| QP-LCU | 1465 | 28 | 72 | -44 |
| HQR | 1486 | 20 | 82 | -62 |
| HQR-PRS | 1460 | 23 | 86 | -63 |
| U768 | 1362 | 127 | 66 | 61 |

| E40 final owned δ=.50 | Overall adjacent-cell duplicate FP |
| --- | ---: |
| QP-LCU | 1180 |
| HQR | 1276 |
| HQR-PRS | 1277 |
| U768 | 1203 |

Candidate IDs, ambiguity and original greedy outcomes follow the LC-009D reducer. Pair exposure in training and duplicate competition in validation summarize separate cohorts. [Taxonomy](training_results/e40_qp_duplicate_groups.csv) · [Last-loop retention](training_results/e40_qp_retention_groups.csv) · [Nested deficits](training_results/e40_nested_density.csv) · [Geometry](training_results/e40_geometry_bootstrap.csv)

## Execution

The run started 2026-12-01T19:17:43+08:00 and ended 2026-12-01T19:34:26+08:00 Asia/Shanghai. Charged time was 995.961 seconds and peak process reservation was 1696 MiB. Asset downloads were zero. The native E40 candidates and checkpoint are retained in WSL. [Artifact index](training_results/index.json) · [Runner log](training_results/runner.log.gz) · [Authorization](execution_authorization.md)
