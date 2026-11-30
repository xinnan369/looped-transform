# LC-008F final LCPR single-run result

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW / STOP.** The single RTX 3090 run completed 40 epochs and 7,200 updates in 17m15s. E36–40 EMA final MAE was 21.890 and p-only nAP was 0.345507. [Decision](training_results/decision.json) · [Execution evidence](training_results/evidence.json)

## Frozen E36–40 EMA final gates

| Metric | Result | Gate | Pass |
| --- | ---: | ---: | --- |
| MAE | 21.890 | ≤18.5852 | No |
| Raw p-only nAP | 0.345507273 | >0.3512938785239617 | No |
| Sample MAE CV | 5.99% | ≤10% | Yes |
| Absolute final loss drift | 4.09% | ≤3% | No |
| RMSE | 28.3768 | ≤26.7530 | No |
| Owned FP at δ=.50 | 1887.0 | ≤1816.5 | No |
| Owned FN at δ=.50 | 1207.8 | ≤1286.04 | Yes |

Final original classification plus regression changed −4.09% from E31–35 to E36–40. The run missed both raw improvement checks, MAE <18.915 and nAP >0.3512938785239617. [Per-epoch training metrics](training_results/training.csv)

| Historical arm | LCPR minus arm MAE | LCPR minus arm nAP | LCPR minus arm FP | LCPR minus arm FN |
| --- | ---: | ---: | ---: | ---: |
| S768 | +2.190 | -0.000689 | +126.4 | -20.4 |
| S768-LN | +2.975 | -0.000192 | +127.6 | -5.0 |
| U768 | +2.730 | -0.005787 | +157.0 | -17.0 |
| LCSR | +1.085 | -0.003867 | +55.2 | +21.8 |
| QACS | +1.535 | -0.000358 | +838.4 | -424.6 |
| DQS | +1.605 | -0.000962 | +117.0 | -18.4 |

Among the exploratory runs, S768-LN recorded the lowest MAE at 18.915 and U768 recorded the highest raw nAP at 0.351294. The historical controls share a seed and image cohort and were trained at different times. [All endpoints](training_results/endpoints.csv)

## Density and E40 coordinate diagnostics

| E36–40 final group | LCPR MAE | LN MAE | U768 MAE | LCPR raw nAP |
| --- | ---: | ---: | ---: | ---: |
| low | 10.969 | 10.723 | 9.000 | 0.448151 |
| mid | 23.175 | 19.925 | 19.500 | 0.347654 |
| high | 32.927 | 27.127 | 30.673 | 0.325437 |

| Stage and group | Native same-forward geometry contrast | Raw nAP difference [paired 95% interval] |
| --- | --- | ---: |
| stage3 all | Full-pool | +0.000791 [-0.000049, +0.001485] |
| stage3 all | Fixed common IDs | +0.000791 [-0.000049, +0.001485] |
| stage3 high | Full-pool | +0.001523 [+0.000200, +0.002706] |
| stage3 high | Fixed common IDs | +0.001523 [+0.000200, +0.002706] |
| final all | Full-pool | +0.001296 [+0.000266, +0.002311] |
| final all | Fixed common IDs | +0.001296 [+0.000266, +0.002311] |
| final high | Full-pool | +0.001735 [-0.000050, +0.003294] |
| final high | Fixed common IDs | +0.001735 [-0.000050, +0.003294] |

The geometry contrast uses the recurrent and counterfactual native offsets from the same trained checkpoint, with shared p and original ID order. The E40 diagnostics are conditional on the observed seed and cohort. [Geometry intervals](training_results/e40_geometry_bootstrap.csv) · [Nested counts](training_results/e40_nested_density.csv) · [Paired factorial](training_results/e40_paired_bootstrap.csv)

Midpoint to stage 3 at high density retained 1,370 GT, recovered 132, lost 22 and still missed 694. [Midpoint to stage 3 rows](training_results/e40_early_retention.csv)

Stage 3 to final at high density retained 1,449 GT, recovered 42, lost 53 and still missed 674. [Stage 3 to final rows](training_results/e40_retention.csv)

## Execution and stop

The run began 2026-11-30T23:31:04+08:00 and ended 2026-11-30T23:48:19+08:00 Asia/Shanghai. Charged phases totalled 991.954 seconds and peak process reservation was 1918 MiB. The execution revision was `e7acf12a6bc46c4f897e3c018eb3f8ea0914de4f`. The exact-head technical comment and separate owner authorization are recorded. Zero asset downloads and one GPU attempt. [Authorization record](execution_authorization.md) · [Artifact hashes](training_results/index.json)

The final screen missed the joint gate and closes this mechanism research line. The formal Shared-2 aux+EMA baseline remains recorded. The checkpoint and 40 sealed native candidate files are retained in WSL. [Seal](training_results/e40_seal.json) · [Runner log](training_results/runner.log.gz)
