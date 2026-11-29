# LC-008B1 prospective screen protocol

This CPU freeze covers one opt-in change. `configs/lc008b1_lcsr.json` equals the accepted LC-007L normalized recipe plus `lcsr: true`. The canonical recipe digest is `f501f8af8e1460cae0aa4682228e88644c89a224062a2a7b76f3bc569af8b084`. The initialization audit binds the recipe file and canonical JSON digests, baseline digest, source file hashes and exact initial tensor and RNG fingerprints. The future screen requires one fresh S4-shift-768-LN-LCSR run at seed 42, starting from the same cached ResNet18 and common model initialization. Existing E40 files are historical controls. The recipe uses batch 2 BF16, 40 epochs × 180 successful updates, 360 warmup steps, native crop 768, original augmentation/sampler, AdamW/warmup-cosine schedule, live BN and FP32 parameter EMA at .99. Use only 360 train and 40 internal-val images from manifest `de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482` and pretrained cache SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Reconcile all 40 crop/image-order/LR digests and exposure counts with the audit. Retain final focal classification and coordinate loss using refined final logits plus .25 times the unchanged midpoint loss. [Recipe](../../configs/lc008b1_lcsr.json) · [Train-only audit](initialization_audit.json)

## Primary gates

Evaluate on native 512 px tiles with overlap 128, exactly the existing ordered validation list, stable score/GT ties and pooled normalized AP at all ten strict δ values .05 through .50. Raw AP uses scores >.05. The owned count pool uses >.30 and original ownership. Keep original coordinate and matching rules with no NMS or score calibration. The primary statistic is the arithmetic mean of the all-image EMA metrics over fixed epochs 36–40, after pooling each epoch's AP across images. Count sample CV is the sample standard deviation divided by mean of the five epoch MAEs. For final loss, use the absolute relative change of the mean E36–40 training final loss versus the E31–35 mean. Require all the following in the same run.

| Gate | Frozen rule |
| --- | --- |
| MAE | ≤18.5852 |
| Raw nAP | >.3512938785239617 |
| Late sample MAE CV | ≤.10 |
| Absolute relative final loss change | ≤.03 |
| RMSE | ≤1.03 × U768 historical 25.973794355869085 |
| FP, FN (owned δ=.50) | Each ≤1.05 × U768 historical 1730.0 / 1224.8 |

Report separately MAE <18.915 and nAP >.3512938785, actual costs/parameters, and differences to all historical S768, U768 and S768-LN arms including LN's stability, RMSE, FP/FN and stage trajectory. These are noncontemporaneous controls. Keep the formal Shared-2 baseline regardless of the one-seed screen. Use all original stage values, including negative effects. The fixed E40 diagnostics supplement the primary gates. [Historical LC-007L decision](../LC-007L/training_results/research_decision.json)

## Predeclared diagnostics and schema

- For each fixed epoch, EMA/live policy, image and stage 1/2/3/4, retain `case, epoch, ema_step, policy, image_id, density_group, stage, gt, predicted, signed_error, absolute_error, squared_error, local_tp, local_fp, local_fn`. Preserve dependence on the original train-only density boundaries and record the all-image/stratum aggregates, MAE, RMSE, AP at all ten deltas, nAP and count metrics. Stage 3 is unsupervised. Keep all four trajectories since a large 3→4 gain could coexist with worse early stages.
- From the existing E40 EMA tiled forward, retain ordinary native slot identities, raw scores, coordinates, ownership and in-frame flags for four readouts. The detail fields are `case, epoch, policy, image_id, stage, tile, row, col, slot, x, y, score, owned` with a manifest-ordered GT table and per-file hashes. Retain out-of-frame IDs above the floor separately. The future launcher threads the optional native-final collector through E40 EMA validation to obtain native z4 from the same tiled forward, with identical xy and unchanged scoring thresholds. Label this view `native_final`; the primary `final` uses refined z4.
- Report 3→4 full raw nAP gain and the score-only change from the LC-008A2 ordered common-ID factorial at each delta and nAP. Each model uses its own stage3/final intersection and earlier native tie order. Score effect is AP(stage3 XY, final score) minus AP(stage3 XY, stage3 score). The primary diagnostic contrast subtracts the previously accepted S768-LN E40 effect, with the same 40 paired images, 2,000 image-cluster draws at seed 2000 and repeat-instance order preserved. [Reference fixed-pool table](../LC-008A2/fixed_pool_factorial.csv) · [Reference resampling](../LC-008A2/paired_bootstrap.csv)
- At δ=.50 report owned GT recovered, retained, lost, still missed, original count errors and changes in background, within-tile and cross-tile duplicates. Keep explicit denominators and floor/threshold membership events. Compare refined and native final z4 in the same checkpoint on unchanged XY, with exact poses and ties. This is within-checkpoint attribution because the final native branch has co-adapted during training. It does not represent an independently trained ablation.

Future execution requires a separate scope and review. No control rerun, additional seed, checkpoint/threshold tuning, official test, NWPU, WiderPerson, Stage2 or retry is part of the proposed screen.
