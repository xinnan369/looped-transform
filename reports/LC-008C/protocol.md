# LC-008C frozen prospective protocol

One fresh S4-shift-768-LN-QACS seed-42 run. Use the existing 360 train and 40 internal-val ShanghaiTech B images, native training crop 768, batch 2 BF16, 40×180=7,200 updates. Keep the original AdamW, warmup cosine schedule, augmentation, live BN, EMA .99 and four depth readouts. Evaluation uses tile 512/overlap 128, raw score >.05, owned count score >.30 and the ten strict δ points from .05 to .50. The frozen manifest SHA-256 is `de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482`. Cache SHA-256 is `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. The canonical recipe digest is `18b4d3677384a6f816f65830da80a0fa7ddbfa25d3178b433c172d8bb38c064a`. Reconcile all 40 planned crops, image order, LR and exposure rows before launch. [Recipe](../../configs/lc008c_qacs.json) · [Audit](initialization_audit.json)

Require all frozen E36–40 EMA final gates.

| Gate | Threshold |
| --- | --- |
| MAE | ≤18.5852 |
| Raw nAP | >.3512938785239617 |
| Sample MAE CV | ≤.10 |
| Absolute relative final-loss change, mean E31–35 to E36–40 | ≤.03 |
| RMSE | ≤1.03×25.973794355869085 |
| Owned FP and FN at δ=.50 | ≤1816.5 and ≤1286.04 |

Report raw MAE <18.915 and nAP >.3512938785239617 separately. Use the same within-run relative loss stability calculation. Absolute loss values across objectives are descriptive and differ by definition. Historical S768/U768/LN and LCSR comparisons are noncontemporaneous. E40 attribution is secondary and applies to the fixed images and single seed. Retain all stages, including any earlier-stage regression. [Frozen launch and gate config](../../configs/lc008c_launch.json) · [Secondary diagnostics](diagnostic_schema.md)

One future attempt, no baseline reruns, trial variants, alternative scales, calibration, threshold/prefix/epoch selection, official test, NWPU or WiderPerson. The current issue freezes CPU evidence and stops at the draft for technical acceptance. The actual run needs a separately scoped authorization on the exact future reviewed execution head. [Launch envelope](resource_plan.md)
