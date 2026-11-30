# LC-008E DQS single-run result

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW.** The RTX 3090 completed 40 epochs and 7,200 updates. E36–40 EMA final MAE was **20.285** and p-only nAP was **0.346469**. The formal Shared-2 baseline remains the recorded baseline. [Joint decision](training_results/decision.json) · [Execution evidence](training_results/evidence.json)

## Frozen E36–40 EMA gates

| Final metric | Measured | Threshold | Pass |
| --- | ---: | ---: | --- |
| MAE | 20.285 | ≤18.5852 | No |
| Raw p-only nAP | 0.346468896 | >0.3512938785239617 | No |
| MAE sample CV | 5.02% | ≤10% | Yes |
| Absolute original final loss drift | 3.99% | ≤3% | No |
| RMSE | 26.1328 | ≤26.7530 | Yes |
| Owned FP at δ=.50 | 1770.0 | ≤1816.5 | Yes |
| Owned FN at δ=.50 | 1226.2 | ≤1286.04 | Yes |

Original final classification plus regression changed −3.99% (0.272311 to 0.261453). Total final objective including quality changed −3.79% (0.293468 to 0.282351). Loss comparisons use E31–35 and E36–40. Both raw improvement checks missed their thresholds, MAE <18.915 and p-only nAP >0.3512938785239617. [Training records](training_results/training.csv)

| Historical arm | DQS minus arm MAE | DQS minus arm p-only nAP | DQS minus arm FP | DQS minus arm FN |
| --- | ---: | ---: | ---: | ---: |
| S768 | +0.585 | +0.000273 | +9.4 | -2.0 |
| U768 | +1.125 | -0.004825 | +40.0 | +1.4 |
| S768-LN | +1.370 | +0.000770 | +10.6 | +13.4 |
| LCSR | -0.520 | -0.002905 | -61.8 | +40.2 |
| QACS | -0.070 | +0.000604 | +721.4 | -406.2 |

Historical controls are noncontemporaneous and share one seed and cohort. [All endpoints](training_results/endpoints.csv)

## Density and secondary fusion

| E36–40 EMA final | DQS p-only MAE | S768-LN MAE | QACS MAE | DQS p-only nAP | DQS fused nAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 20.285 | 18.915 | 20.355 | 0.346469 | 0.339777 |
| low | 11.185 | 10.723 | 6.723 | 0.455537 | 0.454673 |
| mid | 22.312 | 19.925 | 10.713 | 0.353046 | 0.359421 |
| high | 28.091 | 27.127 | 50.491 | 0.322057 | 0.306565 |

High-density MAE was 22.400 points lower than QACS and 0.964 points higher than S768-LN. Fusion ranks the same raw p-floor population with p×q using the original coordinates and candidate IDs. Its AP is secondary.

E40 all fused-minus-p nAP was -0.007249 with image-cluster interval [-0.013415, +0.001015]. E40 high fused-minus-p nAP was -0.015565 with image-cluster interval [-0.018559, -0.009783]. The intervals condition on the observed seed and images. [Fusion by image](training_results/e40_fusion_per_image.csv) · [Fusion by density](training_results/e40_fusion_grouped.csv) · [Fusion intervals](training_results/e40_fusion_bootstrap.csv)

## E40 high-density retention

| δ=.50 deficit | DQS | DQS minus LN and paired 95% interval |
| --- | ---: | ---: |
| raw deficit | 30 | +9 [+4.0, +15.0] |
| ownership deficit | 6 | -1 [-5.0, +3.0] |
| cutoff deficit | 696 | +13 [-14.0, +43.0] |
| greedy deficit | 12 | +4 [-5.0, +13.0] |
| owned30 fn | 744 | +25 [-3.0, +55.0] |

The native stage 3 to final owned transition retained 1,428 matches, recovered 46, lost 54 and still missed 690. These are greedy assignment outcomes. Nested oracle components describe cardinality gaps without identifying a common GT assignment. [Nested counts](training_results/e40_nested_oracle.csv) · [Retention](training_results/e40_retention.csv) · [Factorial and paired results](training_results/e40_paired_bootstrap.csv)

## Execution

The single attempt ran from 21:43:59 to 21:58:49 Asia/Shanghai on 2026-11-30, wall time 14m50s. Accounted phases took 888.761 seconds. Peak process reservation was 1696 MiB. Zero asset downloads. The exact execution revision was `226a487b549091243ab6b0a653f94090911b6d6c`. The technical comment on the frozen CPU head came from the PR author account. The owner's subsequent DQS-specific instruction was recorded as direct authorization for the new execution commit. [Technical review](https://github.com/xinnan369/looped-transform/pull/54#pullrequestreview-6113166432)

The checkpoint and 40 native NPZ files are retained in WSL. Their hashes, the per-image counts, bootstrap diagnostics and lossless runner log accompany this report. [Artifact index](training_results/index.json) · [E40 seal](training_results/e40_seal.json) · [Runner log](training_results/runner.log.gz)
