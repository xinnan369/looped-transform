# LC-009B HQR-PRS single-run result

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW / STOP.** The RTX 3090 run completed 40 epochs and 7,200 updates in 16m02s. E36–40 EMA final MAE was 18.495 and raw p-only nAP was 0.346429.

## Frozen E36–40 EMA final gates

| Measure | Result | Gate | Pass |
| --- | ---: | ---: | --- |
| MAE | 18.495 | ≤18.155 | No |
| RMSE | 23.417597594 | ≤23.222588272729265 | No |
| Raw p-only nAP | 0.346429224 | >0.3512938785239617 | No |
| Owned FP at δ=.50 | 1760.8 | <1730 | No |
| Owned FN at δ=.50 | 1217.4 | <1224.8 | Yes |
| Sample MAE CV | 6.482183% | <4.555234370687862% | No |
| Absolute original final loss drift | 4.060733% | ≤3% | No |

[Joint decision](training_results/decision.json)

| Loss components | E31–35 | E36–40 | Relative change |
| --- | ---: | ---: | ---: |
| Original binary plus regression | 0.267415529 | 0.256556499 | -4.060733% |
| HQR total final | 0.286566162 | 0.274266380 | -4.292126% |
| PRS total final | 0.300592154 | 0.288050777 | -4.172224% |

## Comparison with archived controls

| Historical arm | PRS minus arm MAE | RMSE | Raw nAP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| HQR | +0.340 | +0.195009 | +0.000228 | -0.6 | -11.4 |
| S768-LN | -0.420 | -1.257599 | +0.000730 | +1.4 | +4.6 |
| U768 | -0.665 | -2.556197 | -0.004865 | +30.8 | -7.4 |
| S768 | -1.205 | -2.549984 | +0.000233 | +0.2 | -10.8 |
| LCSR | -2.310 | -3.278887 | -0.002945 | -71.0 | +31.4 |
| QACS | -1.860 | -9.514537 | +0.000564 | +712.2 | -415.0 |
| DQS | -1.790 | -2.715211 | -0.000040 | -9.2 | -8.8 |
| LCPR | -3.395 | -4.959211 | +0.000922 | -126.2 | +9.6 |

The historical runs share the seed, split and comparison policy. They ran at different times. The contrasts describe one seed on internal validation. [Endpoint tables](training_results/endpoints.csv)

| E36–40 EMA final group | PRS MAE | HQR MAE | U768 MAE | PRS nAP | HQR nAP | U768 nAP | PRS FN | HQR FN | U768 FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 11.815 | 11.308 | 9.000 | 0.448456 | 0.443113 | 0.459392 | 123.8 | 128.8 | 131.6 |
| mid | 19.613 | 18.512 | 19.500 | 0.357147 | 0.350465 | 0.360166 | 359.8 | 373.6 | 348.0 |
| high | 24.764 | 25.727 | 30.673 | 0.319703 | 0.327254 | 0.325759 | 733.8 | 726.4 | 745.2 |
Against HQR the E36–40 overall change was +0.000228 raw nAP, +0.340 MAE and -11.4 owned FN. The density rows show where ranking and cutoff outcomes changed. The training telemetry does not provide a same-image HQR counterfactual for the learned effect.


## Training sorting signal

E36–40 averaged 193.99 assigned positives, 16,714.2 eligible pairs and 3,659.5 total pair weight per batch. Mean sorting loss was 0.689219. The mean ordered, inverted and tied fractions were 54.052%, 41.481% and 1.022%. Their sum is the fraction of pair-active batches, 96.556%. The per-batch mean occupied-high and occupied-low logits were -0.5590 and -0.8717. Mean tier counts 0–10 were 0.49, 0.37, 0.68, 1.13, 1.98, 3.29, 5.70, 10.40, 20.49, 47.47, 101.98.

Original HQR telemetry for the same window gives 0.9289 mean quality, 0.354198 background rank loss and 0.061396 mean absolute coordinate logit residual. The training signal reports comparisons within the assigned training positives. [Raw per-epoch telemetry](training_results/training.csv)

## E40 candidate diagnostics

| Density | Fixed-common final geometry raw nAP difference | Paired 95% interval |
| --- | ---: | ---: |
| all | +0.000399 | [+0.000106, +0.000647] |
| low | +0.000283 | [-0.000339, +0.001073] |
| mid | +0.000277 | [-0.000220, +0.000564] |
| high | +0.000519 | [+0.000077, +0.000924] |

The geometry contrast uses the same trained checkpoint, candidate IDs and presence scores. [Geometry bootstrap](training_results/e40_geometry_bootstrap.csv) · [Fixed-common factorial](training_results/e40_paired_bootstrap.csv)

Final E40 all δ=.50 deficits from raw coverage, ownership, cutoff and greedy matching were 57/5/1,145/21.

Final E40 high δ=.50 deficits from raw coverage, ownership, cutoff and greedy matching were 24/5/690/16.

Midpoint to stage 3 at high density retained 1,389, recovered 157 and lost 24 GT. [Midpoint to stage 3](training_results/e40_early_retention.csv)

Stage 3 to final at high density retained 1,460, recovered 23 and lost 86 GT. [Stage 3 to final](training_results/e40_retention.csv)

| E40 high-density raw matched TP at δ=.50 | Normalized distance | TP | Mean score | Owned TP above cutoff |
| --- | --- | ---: | ---: | ---: |
| HQR-PRS | [0, .10) | 734 | 0.39354 | 431/495 |
| HQR-PRS | [.30, .50) | 505 | 0.29098 | 160/337 |
| HQR | [0, .10) | 736 | 0.39685 | 437/513 |
| HQR | [.30, .50) | 497 | 0.29289 | 168/336 |

These comparisons use validation greedy matches, whose assignments depend on p. They support descriptive score–distance and cutoff analysis without a training-target or causal interpretation. [Grouped matched TP](training_results/e40_final_raw_matched_tp_groups.csv) · [Per-image matched TP](training_results/e40_final_raw_matched_tp_by_distance.csv) · [Density and FP profiles](training_results/e40_density.csv) · [Nested deficits](training_results/e40_nested_density.csv)

## Final raw AP across checkpoints

| Archived reference | Validation density | E40 PRS minus reference raw nAP | Paired 95% interval |
| --- | --- | ---: | ---: |
| S768-LN | all | +0.002463 | [-0.003725, +0.008785] |
| S768-LN | low | -0.001475 | [-0.018819, +0.014048] |
| S768-LN | mid | +0.010008 | [-0.002643, +0.019725] |
| S768-LN | high | -0.003044 | [-0.010265, +0.003700] |
| U768 | all | -0.005791 | [-0.012739, +0.000975] |
| U768 | low | -0.018147 | [-0.038088, +0.001260] |
| U768 | mid | -0.002510 | [-0.013881, +0.008679] |
| U768 | high | -0.006578 | [-0.015533, +0.001052] |
| HQR | all | +0.001091 | [-0.005339, +0.006707] |
| HQR | low | +0.002084 | [-0.024462, +0.019258] |
| HQR | mid | +0.007806 | [-0.003169, +0.016082] |
| HQR | high | -0.005434 | [-0.010516, -0.001177] |

The direct final-output comparison uses all ten AP thresholds under the same raw-pool convention. Each interval resamples the same validation images on both sides using seed 2000 and 2,000 draws. It measures uncertainty across the observed images for this seed and historical training runs. [All reference and threshold comparisons](training_results/e40_final_ap_comparisons.csv) · [Duplicate and background FP](training_results/e40_final_fp_comparisons.csv) · [Comparison provenance](training_results/e40_final_ap_comparisons_metadata.json)

## Execution

The run started 2026-12-01T11:16:02+08:00 and ended 2026-12-01T11:32:04+08:00 Asia/Shanghai. Charged time was 955.697 s and peak process reservation was 1694 MiB. Asset downloads were zero. The reviewed execution revision was `de9246a763a72dc928eb0feaafac67c2026d0507`. [Authorization](execution_authorization.md) · [Raw log](training_results/runner.log.gz) · [Asset hashes](training_results/index.json)

| Charged phase | PRS seconds | Archived HQR seconds |
| --- | ---: | ---: |
| training | 445.518 | 521.263 |
| validation live | 247.996 | 247.119 |
| validation ema | 251.818 | 249.610 |
| checkpoint | 2.001 | 1.982 |

Phase timings come from separate runs. PRS adds no inference computation to HQR. [Resource assumptions](resource_plan.md)

The frozen protocol stops after this single attempt. The trained checkpoint and 40 sealed native E40 candidate files are retained in WSL. [Seal](training_results/e40_seal.json)
