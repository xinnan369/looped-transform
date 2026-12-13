# LC-043A · Empty-aware hybrid count supervision

Issue #143, stacked on PR #142 at 06cf336a6706817a3de9fae6afe316a9b0323393. Retain the earlier practical failures, BJ-P and V8. NWPU public validation has already been observed. This is a single-seed development screen.

## Intervention

Use the original BJ seed-42 ImageNet initialization, identical to BJ-L. Keep zero projection weights, the original bias and the complete shared K4 point objective with HQR, QP-LCU and QPC. No density prior or progressive schedule.

For each crop and each readout, sum predictions P and detached Gaussian targets T over valid stride-four cells in FP32. When T equals zero exactly, set r to P. Otherwise use log1p(P) minus log1p(T). A mismatch between zero mass and zero annotated heads fails the pre-update finite check. Average the original spatial loss plus 0.1 times SmoothL1(r, beta 1) across crops together. Use midpoint 0.25 and final 1. There is no square-root penalty or added inference operation.

The log-only residual attenuates the high-mass empty count derivative. Test whether the linear residual improves background behavior while preserving mass recovery. Record absolute count slopes with respect to P analytically, before objective weights and reduction. These detached diagnostics use the existing forwards and cannot establish a learned mechanism.

## Design

CPU tests, scripts.audit_lc041a and scripts.run_lc043a freeze precede the single scripts/worker_lc043a.sh attempt. Bind the existing train-only manifest, cached weights, all 3109 training and 500 public validation hashes and the historical 80-epoch exposure schedule. Train one RTX 3090 with at least 12 GiB free and a combined 10800-second cap. Crop 768, batch 8 with final 5, workers 4, BF16, AdamW LR 0.0002 WD 0.01, warmup 1556 and cosine floor 0.00002. E80 has 31120 updates and 248720 crops. No resume, retry, validation during training or model selection.

Seal E80 EMA 0.99 with live BN before pruning six point-only keys to the original BD deployment. Require 1639451 trainable and 1637505 deployed parameters, 40364195840 nominal final FLOPs and synthetic FP32/BF16 parity. Use one native 512 overlap 128 K4 BF16 batch-one public sweep with fractional ownership. No hidden split, submissions, downloads, extra arms, calibration, fusion or automatic follow-up.

## Decision

Freeze the seven original BJ gates and four separate ideal candidate gates from LC-042A at full precision. Report MAE below 80 separately. Compare E40 and E80 final mass ratios to BJ-L using weighted sums over the actual batch sizes. Report empty-crop absolute errors and masses on matched crops.

Keep all 500 images for overall scores, including 35 empty images and ID 3348. Leave-one-out means are descriptive only. The secondary 495-case analysis excludes only 3146, 3234, 3353, 3408 and 3587. Report the >500 group separately. Count errors use original GT and GAME uses cleaned coordinates. Use the same 2000 paired image resamples with seed 2000 for BJ-LH minus BJ-L, BJ-R and BJ. Recompute nonlinear metrics per draw and report nominal percentile 95% intervals conditional on seed 42. BJ-I is additional context and UJ, BD and BD-R are descriptive. Stop for review.
