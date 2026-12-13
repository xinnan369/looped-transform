# LC-046A · Matched progressive supervision

Issue #149. The only fresh runs are UJ-P, SHB then SHA. Use LC-030A UJ seed 42, its original four distinct block cores (streams 42, 42002, 42003, 42004), cached backbone and the exact LC-040A point schedule. Matching concerns the recipe and exposure. No cross-architecture tensor identity assumption. No log count, fusion, calibration, NWPU activity, additional downloads, retries, extension or automatic follow-up. Preserve V8 and previous results.

## Training and deployment

Keep the original assembly of final point loss, HQR × .05, QP-LCU × .02, QPC × .05 and midpoint × .25. Scale their sum by 1 through E40, .1 + .45 × (1 + cos(π(e−40)/30)) through E69 and .1 thereafter. Keep the original relative count density loss, final plus .25 midpoint. Preserve K4, unshifted R18, width 192, 6 heads, window 8, LoopNorm and continuous time. Use 768 crops, batch 8 (SHA ends with 3), 4 workers, BF16, AdamW .0002, weight decay .01, 5% warmup and cosine to .00002. E80 EMA .99 with live BN. SHB 400 and SHA 299 training images. Verify all 7,040 updates and 55,920 crops. Exclude SHA train/IMG_121 and retain test/IMG_98.

Compare matched step loss and predicted mass against UJ. For E1–40 stop on epoch loss or batch-mean final predicted mass deviation above 1% of the historical magnitude plus 1e-6, following the LC-044A tolerance. Preserve deviations. Stop on nonfinite values, broken bindings, OOM or timeout. Require 12 GiB free before each arm on one RTX 3090. Combined cap 5,400 seconds. No validation or selection. Seal both E80 endpoints before scoring. Remove six point tensors and use the registered density-only deployment. Each model executes 40,364,195,840 nominal FLOPs at 512. Report elapsed sweep time per image separately from parameter savings.

## Assessment

One native512 overlap128 K4 BF16 batch-one fractional ownership sweep per cohort (316 SHB and 182 SHA). Reuse BJ, UJ, BJ-P plus descriptive BD, UD, BJ-L. Original count for signed error, positive NAE and count bands. Cleaned points for GAME0–3 and historical heads/MP groups. Include all images and report empty bands without inference.

For each dataset independently, BJ-P must beat UJ-P on MAE and tie or beat it on RMSE and GAME3. No gate on UJ-P vs UJ. Report BJ−UJ, BJ-P−UJ-P, UJ-P−UJ, BJ-P−BJ and the last contrast minus the third. Negative error differences favor the first model. Signed bias is directional. Use sorted paired IDs with 2,000 common replacement draws from seed 2000 per group. Recompute nonlinear metrics within each draw and report nominal percentile 95% intervals. Single-seed development evidence only. No interaction or independent confirmation claim. Stop for review regardless of outcome.
