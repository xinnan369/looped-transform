# LC-009F QPR single-run result

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW / STOP.** The RTX 3090 completed 40 epochs and 7,200 updates in 19m05s. E36–40 EMA final MAE was 18.100 and raw p-only nAP was 0.350550277.

## Frozen E36–40 EMA final gates

| Measure | Result | Gate | Pass |
| --- | ---: | ---: | --- |
| MAE | 18.100 | ≤18.155 | Yes |
| RMSE | 23.859851073 | ≤23.222588272729265 | No |
| Raw p-only nAP | 0.350550277 | >0.3512938785239617 | No |
| Owned FP at δ=.50 | 1687.8 | <1730 | Yes |
| Owned FN at δ=.50 | 1227.0 | <1224.8 | No |
| Sample MAE CV | 2.168552% | <4.555234370687862% | Yes |
| Absolute original final loss drift | 4.134104% | ≤3% | No |
| High-density owned FN at δ=.50 | 724.4 | ≤726.4 | Yes |

[Joint decision](training_results/decision.json)

| Objective | E31–35 | E36–40 | Relative change |
| --- | ---: | ---: | ---: |
| Original final binary and regression | 0.268341869 | 0.257248336 | -4.134104% |
| HQR total final | 0.287833583 | 0.275184321 | -4.394644% |
| QP-LCU total final | 0.296570665 | 0.283527523 | -4.397988% |
| QPR total final | 0.296658838 | 0.283624834 | -4.393600% |

## Comparison within the same epoch window

| Reference | QPR minus reference MAE | RMSE | Raw nAP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| QP-LCU | +0.665 | +0.197765 | +0.001083036 | +46.2 | -31.2 |
| HQR | -0.055 | +0.637263 | +0.004348920 | -73.6 | -1.8 |
| U768 | -1.060 | -2.113943 | -0.000743601 | -42.2 | +2.2 |
| HQR-PRS | -0.395 | +0.442253 | +0.004121054 | -73.0 | +9.6 |
| S768-LN | -0.815 | -0.815346 | +0.004851225 | -71.6 | +14.2 |
| S768 | -1.600 | -2.107731 | +0.004353952 | -72.8 | -1.2 |
| LCSR | -2.705 | -2.836634 | +0.001176266 | -144.0 | +41.0 |
| QACS | -2.255 | -9.072283 | +0.004685362 | +639.2 | -405.4 |
| DQS | -2.185 | -2.272958 | +0.004081381 | -82.2 | +0.8 |
| LCPR | -3.790 | -4.516958 | +0.005043004 | -199.2 | +19.2 |

High-density raw nAP averaged 0.330197174, versus HQR 0.327253938. The comparisons use historical runs on the same internal validation cohort and seed. [All endpoints](training_results/endpoints.csv)

## Training pair signal

E36–40 mean selected adjacent negatives were 112.870 per batch out of 3,103.787 enumerated slots. Inactive crops averaged 0.000%. Mean QP-LCU loss was 0.417160. The selected anchor and negative probabilities averaged 0.442436 and 0.275793. 40 of 40 epochs recorded selected pairs. Selection operates on the training GT and the original model readouts. [Training telemetry](training_results/training.csv)

| Disjoint reason | E36–40 batch mean |
| --- | ---: |
| invalid | 46.5044 |
| assigned | 47.5822 |
| outside frame | 0.0000 |
| anchor cutoff | 1133.4845 |
| no gt | 133.0567 |
| ambiguous | 274.8922 |
| other gt | 88.6878 |
| distance tie | 0.0000 |
| negative better | 45.7800 |
| eligible | 1333.7989 |

Additional overflow and outside-crop eligibility flags averaged 0.0833 and 2.2544 edges per batch. The selected score and distance tier histograms are reported per epoch.

## QPR positive floor telemetry

| Eligible case | E36–40 eligible anchors per batch | Below floor per batch | Nonzero epochs | Floor p | Final p | Final minus teacher logit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| retention | 102.732 | 56.084 | 40 | 0.441481 | 0.439221 | -0.009927 |
| recovery | 1.787 | 1.737 | 40 | 0.177000 | 0.127666 | -0.013344 |

Batch means used eligible anchors within each case, with zero contribution from empty cases. Mean QPR loss was 0.004866, with 0.000% inactive crops. Out of 193.987 assigned anchors per batch, 70.161 had weak stage-3 scores and 105.554 were confident with exact usable stage-3 geometry. All reason partitions and both stages' quality histograms are recorded by epoch. [Raw telemetry](training_results/training.csv)

## E40 localization, duplicate competition and retention

| Reference | Density | Delta | QPR minus reference raw AP | Paired 95% interval |
| --- | --- | --- | ---: | ---: |
| HQR | all | 0.05 | +0.000263517 | [-0.003563042, +0.003992183] |
| HQR | all | 0.10 | +0.004876458 | [-0.001193961, +0.011052665] |
| HQR | all | 0.15 | +0.002987060 | [-0.003622512, +0.009982705] |
| HQR | all | nAP | +0.004438879 | [-0.001135939, +0.009503650] |
| U768 | all | 0.05 | -0.000514649 | [-0.004525020, +0.003421825] |
| U768 | all | 0.10 | +0.000867123 | [-0.006724347, +0.009693414] |
| U768 | all | 0.15 | -0.002857041 | [-0.011443061, +0.006002000] |
| U768 | all | nAP | -0.002443341 | [-0.009111081, +0.004581550] |
| QP-LCU | all | 0.05 | -0.000082967 | [-0.002832168, +0.002910735] |
| QP-LCU | all | 0.10 | +0.003707547 | [-0.001691190, +0.010294901] |
| QP-LCU | all | 0.15 | +0.000569285 | [-0.006596047, +0.009123167] |
| QP-LCU | all | nAP | +0.000842462 | [-0.004594911, +0.007394392] |
| HQR | high | 0.05 | +0.000966057 | [-0.002703167, +0.005194366] |
| HQR | high | 0.10 | +0.005513229 | [-0.000805465, +0.011984473] |
| HQR | high | 0.15 | -0.000054613 | [-0.007332042, +0.008344661] |
| HQR | high | nAP | +0.006039242 | [+0.000312268, +0.012480966] |
| U768 | high | 0.05 | +0.002052126 | [-0.001934313, +0.006725902] |
| U768 | high | 0.10 | +0.005226207 | [-0.001773048, +0.012217012] |
| U768 | high | 0.15 | +0.003237629 | [-0.005824313, +0.011853181] |
| U768 | high | nAP | +0.004895219 | [-0.001652409, +0.010460337] |
| QP-LCU | high | 0.05 | -0.000398388 | [-0.002927443, +0.002256007] |
| QP-LCU | high | 0.10 | +0.006265200 | [+0.000304998, +0.013701943] |
| QP-LCU | high | 0.15 | -0.000128304 | [-0.008633837, +0.009074414] |
| QP-LCU | high | nAP | +0.007716096 | [+0.001483847, +0.013204126] |

The paired intervals use 2,000 common image-cluster draws with seed 2000. They describe the observed cohort and seed. [Paired raw AP](training_results/e40_qp_paired_final_raw_ap.csv)

| E40 high density owned δ=.50 | Retained GT | Recovered GT | Lost GT | Net |
| --- | ---: | ---: | ---: | ---: |
| QPR | 1476 | 31 | 71 | -40 |
| HQR | 1486 | 20 | 82 | -62 |
| HQR-PRS | 1460 | 23 | 86 | -63 |
| U768 | 1362 | 127 | 66 | 61 |
| QP-LCU | 1465 | 28 | 72 | -44 |

| E40 final owned δ=.50 | Overall adjacent-cell duplicate FP |
| --- | ---: |
| QPR | 1193 |
| HQR | 1276 |
| HQR-PRS | 1277 |
| U768 | 1203 |
| QP-LCU | 1180 |

Candidate IDs, ambiguity and original greedy outcomes follow the LC-009D reducer. Pair exposure in training and duplicate competition in validation summarize separate cohorts. [Taxonomy](training_results/e40_qp_duplicate_groups.csv) · [Last-loop retention](training_results/e40_qp_retention_groups.csv) · [Nested deficits](training_results/e40_nested_density.csv) · [Geometry](training_results/e40_geometry_bootstrap.csv)

## Execution

The run started 2026-12-01T21:45:31+08:00 and ended 2026-12-01T22:04:36+08:00 Asia/Shanghai. Charged time was 1110.056 seconds and peak process reservation was 1730 MiB. Asset downloads were zero. The native E40 candidates and checkpoint are retained in WSL. [Artifact index](training_results/index.json) · [Runner log](training_results/runner.log.gz) · [Authorization](execution_authorization.md)
