# LC-042A · NWPU density prior × count residual

Issue #141 on accepted PR #140 at 51e3d733905dd6d9b775dd67ac2d67d4f06ee7ee. LC-041A remains technically accepted with 6/7 practical gates. Preserve BJ-P and V8. Previously observed public development cohort, seed 42 only.

| Cell | Initial density bias | Count residual | Source |
|---|---|---|---|
| BJ | Original | Relative | LC-032A |
| BJ-I | E1 prior | Relative | New |
| BJ-L | Original | Log | New |
| BJ-R | E1 prior | Log | LC-041A |

E1 training crops contain 182245 heads in 113909592 valid stride-four cells. Inverse softplus of their ratio gives −6.437008363206203. The projection weights start at zero. Counts P and T are valid FP32 masses per crop. Relative uses (P−T)/max(T,1) and log uses log1p(P)−log1p(T). Apply SmoothL1 beta 1 at weight 0.1 plus the original spatial loss, averaging over crops. Final weight 1, midpoint 0.25, original BJ point objective with HQR, QP-LCU and QPC, no scheduling, extra losses or calibration.

## Execution

Run the CPU synthetic suite, scripts.audit_lc041a on train and val only, and scripts.run_lc042a freeze. Verify every ID, annotation, original and cleaned count, image hash, cached initialization, exposure and LR trace. A fresh private directory and scripts/worker_lc042a.sh run BJ-I then BJ-L once on a single RTX 3090 with at least 12 GiB free before each. Combined wall guard 21600 seconds including evaluation. No retries, resume or concurrent arms.

Each arm uses the original seed-42 ImageNet start, 3109 training images, crop 768, batch 8 with last 5, workers 4, BF16, AdamW LR 0.0002 WD 0.01, warmup 1556 then cosine to 0.00002. E80 gives 31120 updates and 248720 crops per arm. Sum predicted and target mass with actual batch sizes before division. Collect detached telemetry from the existing forwards. Seal both final EMA 0.99 states with live BN before either evaluation. Remove six point-only keys into the original BD graph, 1639451 trainable to 1637505 deployed and 40364195840 nominal FLOPs.

## Screen

One pruned density-only K4 BF16 batch-one native 512 sweep per new arm, overlap 128 with fractional ownership. Original counts determine strata, cleaned points determine GAME. All 500 images count for primary MAE. Retain all 35 empty images including 3348. Report leave-one-out means descriptively. The 495 sensitivity slice excludes only 3146, 3234, 3353, 3408 and 3587. Separate the >500 threshold from the >5000 band.

Use the seven full-precision LC-041A BJ gates unchanged for each arm. Independently report the secondary MAE ceiling at 1.05 times BJ-R, the original empty ceiling and BJ-R RMSE and GAME3 ceilings. BD, BD-R and UJ are descriptive only. Freeze limits before training.

All four cells share 2000 paired resamples of the ordered 500 IDs, NumPy seed 2000. Recompute subgroup means and nonlinear metrics within each draw. Report nominal percentile 95% intervals, conditional differences and R−I−L+BJ interaction. Signed bias is directional. No causal mechanism, seed-level inference, final winner, hidden split, submission or follow-up.
