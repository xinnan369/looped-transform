# LC-025A · Quality-weighted positive confidence

This is one fresh, training-only F4-B intervention on the reviewed LC-024A recipe. The base is PR #104 at `9952c2fcb78cbfcbe18a3e67859135f280fe1362`. F4-B remains the selected architecture.

## Prior objective audit

| Mechanism | Actual supervision |
|---|---|
| [HQR](../../src/loopcrowd/hqr.py) | Quality weights .5+.5q on assigned positives in a ranking margin against selected background. |
| [QP-LCU](../../src/loopcrowd/qp_lcu.py) | Softplus penalty on a selected unassigned competitor relative to a detached positive anchor. |
| [QACS](../LC-008C/training_results.md) | Quality replaces the binary classification target. The reported joint gate failed. |
| [DQS](../LC-008E/training_results.md) | Separate quality logits receive quality targets and an auxiliary negative term. The reported joint gate failed. |
| [PRS](../../src/loopcrowd/prs.py) | Pairwise sorting among assigned positives. The reported joint gate failed. |
| [QPR](../LC-009F/design.md) | Detached stage-three or fixed absolute floor under quality and retention/recovery conditions. The [paired archive](../LC-009G/training_results.md) reports mixed endpoint gates. |
| [QPC](../../src/loopcrowd/qpc.py) | Detached quality weights an absolute softplus penalty on final binary presence logits at every valid assigned slot. |

The target, HQR, QP-LCU, QPR and PRS implementations and the historical confidence protocols were checked for an exact match to the registered objective. None implements this absolute, positive-only term with per-crop positive-count normalization. This establishes a distinct intervention within this repository. LC-023A's raw-pool matching found geometry for roughly 98.6% of fixed-rule misses amid many more false positives. QPC tests whether useful assigned positives move up in confidence while preserving ranking and count accuracy.

## Objective and execution

Keep the existing binary focal and offset losses, .25 midpoint loss, .05 HQR and .02 QP-LCU. Add .05 times the mean across **all** crops of the sum of `q * softplus(-final_logit)` over valid assigned slots, divided by the greater of one and that crop's valid assigned count. The detached q is the fraction of the existing ten strict normalized distance tiers hit by the final offsets. Empty crops contribute connected zeros. QPC introduces no direct gradient to offsets, early logits or negatives. It adds no forward, parameter, output or postprocessing. The only config change is `qpc: true`.

Use the same 299 train and 182 official image IDs and assets, crop768, batch 8, 80 epochs, seed 42, AdamW, BF16, and EMA .99 with live BN. Each epoch uses 37 full batches and one batch of three. All 80 crop, image and LR hashes must match the B80 freeze. The one-arm cap is 3,040 optimizer updates and 5,400 combined GPU seconds. Require at least 12 GiB free before launch. Any training or budget failure stops the run and preserves the partial evidence.

After the E80 checkpoint seals, run one official 182-image sweep with the original evaluator, tile512 overlap128, count >.31 and raw >.05. Compare to B80 and U80 from their saved native arrays. The primary gate requires better MAE, RMSE and local nAP than B80 at the point estimates. The secondary gate uses the same three requirements against U80. Use paired image bootstrap with 2,000 replicates and seed 2000, plus descriptive confidence bins and raw-owned matching. The official set has been observed in previous work. No threshold selection, follow-up run or architecture adoption is part of this experiment.
