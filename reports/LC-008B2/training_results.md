# LC-008B2 single-run result

**TRAINING COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW.** The owner-directed seed-42 LCSR run completed all 40 epochs and 7,200 updates on the RTX 3090. The primary E36–40 EMA mean MAE was **20.805** and raw nAP was **.349374**. Both missed the frozen U768 joint thresholds. Shared-2 stays the formal baseline. [Primary decision and all historical controls](training_results/decision.json) · [Execution and verification](training_results/evidence.json)

## Frozen primary gates

| E36–40 EMA final | Result | Frozen gate | Pass |
| --- | ---: | ---: | --- |
| MAE | 20.805 | ≤18.5852 | No |
| Raw nAP | .349374 | >.351294 | No |
| MAE sample CV | 5.88% | ≤10% | Yes |
| Absolute relative final-loss change | 4.04% | ≤3% | No |
| RMSE | 26.6965 | ≤26.7530 | Yes |
| Owned FP at δ=.50 | 1,831.8 | ≤1,816.5 | No |
| Owned FN at δ=.50 | 1,186.0 | ≤1,286.04 | Yes |

Against historical S768-LN, MAE increased 1.890 and nAP increased .003675. Against U768, MAE increased 1.645 and nAP fell .001920. The two separate raw-improvement thresholds also failed. The runs are noncontemporaneous. All four E36–40 average MAEs were 80.370, 18.100, 19.595 and 20.805, and the corresponding raw nAPs were .299089, .342628, .347879 and .349374. [Epoch metrics](training_results/metrics.csv) · [All density and stage endpoints](training_results/endpoints.csv)

## E40 EMA score attribution

The refined final stage reached raw nAP .349056, 0.001755 above stage3. The corresponding historical LN late gain was .000547. The E40 raw common-pool stage3→final score effect versus historical LN differed by +.001183, with a paired 95% percentile interval [−.000767, +.003374] using the frozen 2,000 bootstrap draws. The owned-pool contrast was +.001052 [−.000993, +.003300]. These intervals are conditional on these 40 images and one checkpoint per arm.

Within the trained LCSR checkpoint, the native final and refined final views obtained raw nAP .348466 and .349056, respectively. The raw nAP difference was +.000590 overall and +.000571 on the same candidate IDs. The refined score added 2,675 raw candidates above .05 and 327 owned count candidates above .30. Final owned FP/FN moved from 1,619/1,254 to 1,850/1,158. MAE moved from 16.575 to 22.100. The +.010550 owned-pool nAP difference fell to −.000103 on the same IDs, indicating that the gain in the full owned pool came chiefly from threshold membership. These native vs refined comparisons share one trained checkpoint and are descriptive. On the official owned stage3→final comparison, 113 GT were recovered and 71 lost at δ=.50. [Attribution summary](training_results/attribution_summary.json) · [Full per-image attribution](training_results/score_attribution.json.gz)

## Execution and archive

The run started at 13:49:14 and exited normally at 14:06:08 on 2026-11-30 (Asia/Shanghai), 16m54s end to end. Accounted launcher phases totalled 946.913 s under the 1,800 s limit. Peak allocator reservation was 1,588 MiB. No further attempt or asset download occurred. This run used the directly authorized execution commit `31c4e0ff8a89b14ff6ba111850371277d2a52904`. The frozen archive recomputed original E40 view metrics and validated the 40 per-image files, associated ledger and checkpoint. The GitHub artifacts are compact verification records, full per-epoch/per-image metrics, phase records and attribution. The native NPZ and checkpoint remain in local WSL and are referenced by SHA-256. [Checksums and local artifact locations](training_results/index.json) · [E40 checkpoint seal](training_results/e40_seal.json) · [GPU phase ledger](training_results/gpu_phases.jsonl)
