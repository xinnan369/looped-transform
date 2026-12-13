# LC-047A · Complete four missing candidate cells

Issue #151, accepted parent 2ab491b2. Single local attempt, one RTX 3090, at least 12 GiB free per arm. No downloads, CI, hidden NWPU split, retries, resume, new seeds, calibration, selection, search or automatic follow-up. Keep V8 unchanged.

## Registration

Run scripts.prepare_lc047a assets and scripts.prepare_lc047a ../lc047a-plans.json on CPU before freezing. The plan digest binds the verified replay to the unified freeze. Each arm starts from fresh cached weights. Original seed 42, UJ independent core streams 42/42002/42003/42004. Keep unshifted K4, truncated R18, width 192, six heads, window 8, LoopNorm and continuous time. Batch 8, four workers, BF16, 768 crops, AdamW 0.0002 with decay 0.01, 5% warmup and cosine to 0.00002, EMA 0.99 with live BN.

1. NWPU BJ-P then UJ-P. Each uses 3,109 train images, 389 steps per epoch ending in five crops, 31,120 updates. Each has its own 10,800 second cap including public scoring. Retain original relative density residual. Multiply the complete point objective (final, HQR × .05, QP-LCU × .02, QPC × .05 and midpoint × .25 in original order) by 1 through E40, .1 + .45 × (1 + cos(π(e−40)/30)) at E41–69 and .1 through E80. Compare with the respective LC-032A prefix. Abort if E1–40 epoch loss or mean batch predicted mass differs by over 1% plus 1e-6. Report gradient differences descriptively.
2. SHB then SHA BJ-R. 400 and 299 train images, 4,000 and 3,040 updates respectively, SHA ends with three crops. Combined cap 5,400 seconds. Exclude SHA train/IMG_121 and retain test/IMG_98. Compute each bias from E1 training crops alone using LC-033A prior_mass. Divide annotated crop heads by valid stride-4 cells, apply inverse softplus, change only density bias. Full point weight. Both density readouts use FP32 log1p(predicted) minus log1p(detached target), SmoothL1 beta 1 weighted .1, original spatial term and one crop mean. All four use final density plus .25 midpoint.

No borrowing. Overall ceiling 27,000 seconds. Seal all four E80 states and density deployments before any scoring. Remove exactly six point tensors. One final native512 overlap128 fractional ownership BF16 batch-one sweep per arm. 500 + 500 public validation and 316 + 182 official test images. Keep all failures and stop on broken bindings, nonfinite training, OOM or deadline.

## Decisions

freeze.json records numeric gates. NWPU BJ-P must beat UJ-P on MAE and tie or beat RMSE and GAME3. Assess seven LC-041A practical gates separately. The 495 sensitivity set drops only 3146, 3234, 3353, 3408 and 3587. Keep all 35 empties including 3348. Leave-one-out is descriptive. ShanghaiTech BJ-R uses the nine LC-040A gates and separate strict MAE comparisons against BJ. Aspirations are separate. No empty-image claim on ShanghaiTech.

Counts use original GT, positive NAE excludes zeros, GAME0–3 and density bands use cleaned annotations. For each cohort and subgroup, resample the same sorted image IDs for all arms 2,000 times with seed 2000. Recompute nonlinear metrics within each draw. Report nominal percentile 95% intervals and valid draws. NWPU interaction equals (BJ-P − BJ) − (UJ-P − UJ). Negative error differences favor the first model. Bias is directional. Interpret only as seed-42 development comparisons. Keep historical negative results, parameter savings and measured sweep timing distinct. Stop for consolidated review.
