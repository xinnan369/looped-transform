# LC-008C QACS single-run result

**TRAINING COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW.** The owner-directed RTX 3090 screen completed all 40 epochs and 7,200 updates. The E36–40 EMA final mean MAE was **20.355** and raw nAP was **0.345865**. The formal Shared-2 baseline remains in place. [Decision and controls](training_results/decision.json) · [Run evidence](training_results/evidence.json)

## Frozen primary gates

| E36–40 EMA final | Result | Threshold | Pass |
| --- | ---: | ---: | --- |
| MAE | 20.355 | ≤18.5852 | No |
| Raw nAP | 0.345864916 | >.3512938785239617 | No |
| MAE sample CV | 1.64% | ≤10% | Yes |
| Absolute relative within-run final-loss change | 3.86% | ≤3% | No |
| RMSE | 32.9321 | ≤26.7530 | No |
| Owned FP at δ=.50 | 1048.6 | ≤1816.5 | Yes |
| Owned FN at δ=.50 | 1632.4 | ≤1286.04 | No |

Against historical S768-LN, the changes were MAE +1.440 and raw nAP +0.000166. Against U768 they were +1.195 and -0.005429. Against LCSR they were -0.450 and -0.003509. The run missed both raw improvement requirements, MAE <18.915 and nAP >.3512938785239617. These are noncontemporaneous controls. Final-loss change uses within-run values for the frozen objective. [All stage endpoints](training_results/endpoints.csv)

## Secondary E40 EMA diagnostics

| Stage | Owned MAE | Raw nAP |
| --- | ---: | ---: |
| stage1 | 69.850 | 0.301501 |
| early | 18.075 | 0.340495 |
| stage3 | 16.375 | 0.344631 |
| final | 20.500 | 0.345151 |

Full raw nAP changed +0.000520 from stage 3 to final. At δ=.50 the owned transition retained 2644 matches, recovered 26 and lost 275. These are observed assignment outcomes. The fixed common pools and paired draws hold each model's native row order and matched image cohort. Intervals are conditional on the single seed and 40 E40 validation images.

| Raw common nAP effect or contrast | Score effect and 95% interval | Coordinate effect and 95% interval |
| --- | --- | --- |
| QACS | +0.000763 [-0.001881, +0.002638] | -0.000126 [-0.000491, +0.000215] |
| QACS minus S768-LN | -0.000201 [-0.002737, +0.002056] | +0.000272 [-0.000194, +0.000707] |
| QACS minus U768 | -0.010121 [-0.014731, -0.005623] | -0.000887 [-0.001602, -0.000205] |
| QACS minus LCSR | -0.001384 [-0.004211, +0.001028] | +0.000259 [-0.000200, +0.000696] |

The QACS raw common-pool score effect and its contrast with S768-LN both had intervals spanning zero. The owned MAE rose by 4.125 from stage 3 to final while the matching transition lost 249 more ground-truth matches than it recovered. The archive verifies official AP and counts from all four readouts in the same E40 EMA validation forward. [Grouped attribution](training_results/mechanism_summary.json) · [Full diagnostics](training_results/mechanism.json.gz)

## Execution and preservation

The run started at 15:29:36 and exited at 15:47:46 on 2026-11-30 Asia/Shanghai. Wall elapsed time was 18m10s, accounted phases totalled 1087.699 s, and peak reservation was 1558 MiB. The executing revision was `46869ba60dac7f13550361ee042449f5fdbdf3da`. The single attempt downloaded zero assets. The sealed checkpoint and 40 native candidate files remain in WSL. The result artifacts include their hashes, per-epoch and per-image metrics, the phase ledger and the lossless runner log. [Artifact index](training_results/index.json) · [E40 checkpoint seal](training_results/e40_seal.json) · [Run phases](training_results/gpu_phases.jsonl) · [Runner log](training_results/runner.log.gz)
