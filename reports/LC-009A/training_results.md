# LC-009A final HQR single-run result

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW / STOP.** The single RTX 3090 run completed 40 epochs and 7,200 updates in 17m15s. E36–40 EMA final MAE was 18.155 and p-only nAP was 0.346201. [Decision](training_results/decision.json) · [Execution evidence](training_results/evidence.json)

## Frozen E36–40 EMA final gates

| Metric | Result | Gate | Pass |
| --- | ---: | ---: | --- |
| MAE | 18.155 | ≤18.5852 | Yes |
| Raw p-only nAP | 0.346201357 | >0.3512938785239617 | No |
| Sample MAE CV | 6.57% | <4.5552344% (and ≤10%) | No |
| Absolute final loss drift | 4.13% | ≤3% | No |
| RMSE | 23.2226 | <25.973794355869085 | Yes |
| Owned FP at δ=.50 | 1761.4 | <1730 | No |
| Owned FN at δ=.50 | 1228.8 | <1224.8 | No |

Final original classification plus regression changed -4.13% from E31–35 to E36–40. Total final loss including ranking changed -4.37%. Compared with U768, MAE CV changed +2.010 percentage points and absolute original loss drift changed -0.847 percentage points. The frozen raw checks were MAE <18.915 and nAP >0.3512938785239617. Their outcomes were pass and fail, respectively. [Per-epoch training metrics](training_results/training.csv)

| Historical arm | HQR minus arm MAE | HQR minus arm nAP | HQR minus arm FP | HQR minus arm FN |
| --- | ---: | ---: | ---: | ---: |
| S768 | -1.545 | +0.000005 | +0.8 | +0.6 |
| S768-LN | -0.760 | +0.000502 | +2.0 | +16.0 |
| U768 | -1.005 | -0.005093 | +31.4 | +4.0 |
| LCSR | -2.650 | -0.003173 | -70.4 | +42.8 |
| QACS | -2.200 | +0.000336 | +712.8 | -403.6 |
| DQS | -2.130 | -0.000268 | -8.6 | +2.6 |
| LCPR | -3.735 | +0.000694 | -125.6 | +21.0 |

Compared with U768, MAE fell by 1.005 and RMSE fell by 2.751. The remaining joint-gate gaps include 0.005093 raw nAP, 31.4 extra FP and 4.0 extra FN. Historical controls share a seed and image cohort and were trained at different times. This run measures the integrated candidate. Its two training changes have no separate estimates. [All endpoints](training_results/endpoints.csv)

## Density and E40 coordinate diagnostics

| E36–40 final group | HQR MAE | LN MAE | U768 MAE | HQR raw nAP |
| --- | ---: | ---: | ---: | ---: |
| low | 11.308 | 10.723 | 9.000 | 0.443113 |
| mid | 18.512 | 19.925 | 19.500 | 0.350465 |
| high | 25.727 | 27.127 | 30.673 | 0.327254 |

| Stage and group | Native same-forward geometry contrast | Raw nAP difference [paired 95% interval] |
| --- | --- | ---: |
| final all | Full-pool | +0.000681 [+0.000303, +0.001081] |
| final all | Fixed common IDs | +0.000681 [+0.000303, +0.001081] |
| final high | Full-pool | +0.000650 [+0.000080, +0.001181] |
| final high | Fixed common IDs | +0.000650 [+0.000080, +0.001181] |

The geometry contrast uses the recurrent and counterfactual native offsets from the same trained checkpoint, with shared p and original ID order. The E40 diagnostics are conditional on the observed seed and cohort. [Geometry intervals](training_results/e40_geometry_bootstrap.csv) · [Nested counts](training_results/e40_nested_density.csv) · [Paired factorial](training_results/e40_paired_bootstrap.csv)

Midpoint to stage 3 at high density retained 1,391 GT, recovered 177, lost 27 and still missed 623. [Midpoint to stage 3 rows](training_results/e40_early_retention.csv)

Stage 3 to final at high density retained 1,486 GT, recovered 20, lost 82 and still missed 630. [Stage 3 to final rows](training_results/e40_retention.csv)

## Ranking and residual telemetry

Across E36–40, the average batch contained 194.0 assigned positives, 144375.0 eligible background slots and 194.0 selected background slots. Empty crops averaged 0.000 per batch. The mean positive quality and weight were 0.9291 and 0.9646. Mean weighted positive and selected-background logits were -0.5157 and -1.6497. Mean rank loss was 0.353334. Mean absolute coordinate residual was 0.063115 logits. [Training metrics](training_results/training.csv)

## Execution and stop

The run began 2026-12-01T09:06:00+08:00 and ended 2026-12-01T09:23:15+08:00 Asia/Shanghai. Charged phases totalled 1028.478 seconds and peak process reservation was 1694 MiB. The execution revision was `46e9267cc2ef2f6296adc662dbecbf7f9f27c3f8`. The exact-head technical comment and separate owner authorization are recorded. Zero asset downloads and one GPU attempt. [Authorization record](execution_authorization.md) · [Artifact hashes](training_results/index.json)

## Measured phase cost versus U768

| Charged phase | HQR seconds | Historical U768 seconds |
| --- | ---: | ---: |
| training | 521.263 | 643.027 |
| validation live | 247.119 | 307.634 |
| validation ema | 249.610 | 319.470 |
| checkpoint | 1.982 | 2.861 |

Process peak reservation was 1694 MiB for HQR and 1686 MiB for the archived U768 run. Phase times are from separate runs with their own host conditions. HQR has 1,599,706 parameters versus U768's 2,931,206. Final-only arithmetic is 55.690 versus 41.144 estimated dense GFLOPs per 512-pixel tile. This run measured the scheduled four-stage GPU validation path. Final-only latency was measured on generated CPU inputs for the freeze. [Resource comparison](resource_plan.md) · [U768 execution](../LC-007K/training_results/run_evidence.json)

The final screen missed the joint gate and closes this HQR task. The formal Shared-2 aux+EMA baseline remains recorded. The checkpoint and 40 sealed native candidate files are retained in WSL. [Seal](training_results/e40_seal.json) · [Runner log](training_results/runner.log.gz)
