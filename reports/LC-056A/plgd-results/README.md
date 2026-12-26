# LC-056A R2: owner-selected BJ-PLG-D closeout

**Selected scope: COMPLETE_SELECTED. Original 12-cell design: PARTIAL (6 completed, 6 deliberately not run).** On the primary native512 protocol, PLG-D lowers MAE vs its direct BJ-PLG parent on all three observed cohorts. This is not an overall win on every measure: NWPU RMSE worsens substantially; the secondary adaptive protocol reverses the MAE direction on SHB.

The four completed SHA arms and unsuccessful strict <70 native512 checkpoint remain [unchanged](../sha-stage/README.md). The owner then selected only BJ-PLG-D for SHB and NWPU. Neither selection nor this comparison is an independent replication. No new SHA inference, selection of epoch, additional seed, or hidden NWPU test. No proposal to declare the winner of the incomplete four-arm matrix.

## Primary and secondary outcomes

Rows use all images and original GT counts. D = BJ-PLG-D; parent = BJ-PLG. Negative paired differences favor D. No mixing of protocols. Intervals: percentile, 2,000 paired draws of sorted image IDs, seed 2000; conditional on training seed 42.

### native512

| Domain (n) | D MAE / RMSE | Parent MAE / RMSE | D minus parent MAE [95% CI] | D minus parent RMSE [95% CI] | D minus common BJ-P MAE |
|---|---:|---:|---:|---:|---:|
| SHA (182) | 71.7630 / 114.8179 | 72.0275 / 116.8064 | -0.2645 [-1.4761, +0.8762] | -1.9884 [-4.9201, +0.5258] | -1.0105 |
| SHB (316) | 10.3997 / 20.0781 | 10.6627 / 20.9407 | -0.2631 [-0.5203, +0.0018] | -0.8625 [-1.2766, -0.4148] | -0.1341 |
| NWPU (500) | 73.5760 / 431.1361 | 75.2960 / 360.6945 | -1.7199 [-9.9186, +10.0429] | +70.4416 [-63.7493, +166.3896] | -26.4595 |

### adaptive

| Domain (n) | D MAE / RMSE | Parent MAE / RMSE | D minus parent MAE [95% CI] | D minus parent RMSE [95% CI] | D minus common BJ-P MAE |
|---|---:|---:|---:|---:|---:|
| SHA (182) | 70.0315 / 110.4925 | 71.1590 / 112.9446 | -1.1274 [-2.4052, +0.0638] | -2.4521 [-4.8254, -0.2545] | -1.0017 |
| SHB (316) | 8.9642 / 13.7343 | 8.5810 / 13.5024 | +0.3831 [-0.0862, +0.8802] | +0.2319 [-0.8961, +1.2880] | +0.1177 |
| NWPU (500) | 73.5719 / 431.1361 | 75.2742 / 360.6941 | -1.7024 [-9.9110, +10.0788] | +70.4420 [-63.7489, +166.3901] | -26.4606 |

## What changes, and what does not

- SHA: D does not reach the registered native512 <70 checkpoint; secondary performance cannot pass a primary threshold. SHB: D beats its parent in native512 MAE but not the historical BJ-PG, and worsens vs its parent in adaptive MAE and RMSE.
- NWPU: the registered public 500-image cohort is primary. The large native RMSE increase is material despite the lower MAE. Six images trigger the adaptive route; the other 494 outputs are exact 512 reuses, **not** a second timed measurement.

- NWPU native512: on the predeclared 495-image sensitivity subset, D vs parent MAE 47.1129 vs 49.5368, RMSE 108.7258 vs 112.9674. The remaining five >5,000-person images contribute +0.6797 to the full-cohort D-minus-parent MAE. Across 35 empty images D predicts mean 17.3768, median 1.0679, maximum 349.7611 (all retained in the primary result).
- NWPU adaptive: on the predeclared 495-image sensitivity subset, D vs parent MAE 47.1087 vs 49.5148, RMSE 108.7257 vs 112.9663. The remaining five >5,000-person images contribute +0.6797 to the full-cohort D-minus-parent MAE. Across 35 empty images D predicts mean 17.3172, median 1.0679, maximum 349.7611 (all retained in the primary result).

[All metrics, including GAME/NAE/bias/latency](matrix.csv) · [paired comparisons, intervals and fractions with lower absolute error](paired.csv) · [strata and signed contributions](strata.csv) · [NWPU sensitivities](nwpu.csv) · [same-model protocol deltas](protocol_delta.csv). [Within-domain descriptive ranks](rank_domain.csv) and [three-domain equal-weight descriptive ordering](rank_unified.csv) include **available models only**. For SHB/NWPU the three absent variants have no outcomes; do not infer a four-way winner, launch further training, or claim between-seed robustness.

## Execution and reproducibility

- One seed (42), E80 endpoints only; 1,637,505 deployment parameters. SHA: four fits, 12,160 updates, 1,456 rows. Selected continuation: two fits, 35,120 updates, 1,632 rows. Combined: six fits, 480 epochs, 47,280 updates, 3,088 rows, zero AMP skips. Six excluded cells are marked `NOT_RUN_OWNER_SCOPE` rather than numerical failures. In total 1,544 native512 predictions and 1,050 distinct 1024 evaluations; 494 exact reuses. GPU time incl. scoring: 14101.31 s; NWPU D train+eval: 10501.16 s / 10,800 s budget.
- [Twelve-cell disposition](groups.csv), [stage clocks and source log digests](phase_ledger.csv), [two new groups' per-image tables, training summaries, per-step ledgers, intervention distributions, endpoint and evaluation receipts](groups/), [initial SHA-stage records](../sha-stage/), [two new intervention rates](extra_interventions.csv), [telemetry summary](extra_gpu_telemetry.csv), [terminal receipt](terminal.json), [independent numeric checks](independent_checks.csv), [file hashes](evidence.json).
- Deployment and input hashes, row uniqueness, geometry/GT against frozen historical controls, adaptive reuse, 80-epoch image/crop/LR histories and phase ordering were checked before scoring. The 35-empty, 495-image and density strata do not replace the all-image analysis. No raw images, annotations, training/private archives or checkpoints are included.

For a statistics-only reproduction from a full repository checkout, see [recompute.py](recompute.py). Full local evidence export: use the pinned project Python with bytecode off and CUDA disabled, then run export_scope.py with --frozen (the original execution checkout), --run (completed local run), --previous (unaltered sha-stage publication), and --output (new directory). Use an unchanged source copy and available pinned dependencies. This is CPU-only; it does not launch training or inference.
