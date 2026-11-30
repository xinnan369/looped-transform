# LC-008E prospective DQS screen

Issue #53 authorizes CPU preparation on PR #52 result `863fb5f154f1c7cf3766a10ba0633cd906492ca3`, review 6112574417. LC-008D attributed 246 of 251 excess high-density QACS FN versus S768-LN to the count cutoff within the retained pools, paired 95% interval [183.975, 309.025]. The raw QACS score-effect contrast versus U768 remained negative. These observations motivate testing decoupled supervision on S768-LN. The earlier LC-008A2 `NONE`, negative LCSR and QACS results, and Shared-2 aux+EMA formal baseline remain recorded. [Prior diagnosis](../LC-008D/mechanism_decision.md) · [Frozen loss](loss_design.md)

The prospective screen is one fresh seed-42 S4-shift-768-LN-DQS run. Batch two, BF16, native 768 training crops, eval tiles 512 with overlap 128, original 360/40 ShanghaiTech B train/internal-val split, EMA .99 with live BN buffers, original AdamW and 7,200 updates across 40 epochs. The native crop path translates coordinates without scaling or flipping. The historical controls are noncontemporaneous. The screen excludes control reruns, other datasets, official test data, stage or checkpoint selection and threshold adjustment. [Recipe](../../configs/lc008e_dqs.json) · [Launch plan](../../configs/lc008e_launch.json)

| Frozen E36–40 EMA joint gate | Threshold |
| --- | ---: |
| Final MAE | ≤18.5852 |
| Raw p-only nAP | >0.3512938785239617 |
| MAE sample CV | ≤0.10 |
| Absolute relative final binary classification+regression loss drift from E31–35 to E36–40 | ≤0.03 |
| RMSE | ≤1.03 × 25.973794355869085 |
| Owned FP | ≤1816.5 |
| Owned FN | ≤1286.04 |

Report raw improvement checks MAE <18.915 and p-only nAP >0.3512938785239617, counts and AP for all fixed density strata, and the same original endpoints for S768, U768, S768-LN, LCSR and QACS. Also report the separately versioned fused nAP and total final loss including the quality term. Fused AP uses a different ranking definition and has no primary gate. E40 provides secondary transition evidence on one seed and 40 images. [Diagnostic schema](diagnostic_schema.md)
