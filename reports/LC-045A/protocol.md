# LC-045A · Transfer of log-count supervision

Issue #147. Accepted parent aff5ad95281bc275b8e569de7a4125643c03f05d. Stop the NWPU loss search. Preserve earlier negative results, the background tradeoff, BJ-L, BJ-R, BJ-P and V8. Both ShanghaiTech official cohorts are previously observed development screens.

## Single change

Reinitialize each seed-42 BJ model independently from the original cached ImageNet weights. No checkpoint crosses domains. The dataset-specific opt-in requires the exact original BJ recipe and matching train-only dataset. Retain the shared K4 unshifted graph, LoopNorm, continuous time and HQR, QP-LCU and QPC point objectives at full strength.

At both density readouts use valid-cell FP32 predicted mass P and detached target mass T per crop, including empty crops. Replace only the relative count residual with log1p(P) − log1p(T), SmoothL1 beta 1 and weight 0.1. Preserve the spatial term, single crop mean, midpoint 0.25 and final 1. No prior, progressive weight, empty-specific residual, calibration or extra forward. Strip training flags and six point tensors for the original BD deployment. Require 1639451 trainable parameters, 1637505 deployed and 40364195840 nominal final FLOPs with strict FP32 and BF16 parity.

## Execution

Run the CPU regression suite and legacy fingerprint comparison. Use scripts.run_lc045a freeze with the archived test log, commit the freeze and run scripts/worker_lc045a.sh in a fresh local directory. Verify cached weights, ordered IDs, native images and annotations, original and cleaned GT, crop trajectories and historical controls. Exclude SHA train/IMG_121 and retain test/IMG_98.

One RTX 3090 with at least 12 GiB free before each arm, combined cap 5400 seconds. Train SHB400 for 4000 updates, then SHA299 for 3040 updates. Use 80 epochs, random 768 crops, batch 8 with SHA final batch 3, four workers, BF16, AdamW LR 0.0002 WD 0.01 and 5% warmup followed by cosine decay to 0.00002. No validation, selection, retries or resume. Seal both final EMA 0.99 states with live BN before any evaluation. One pruned native 512 overlap 128 fractional ownership sweep per cohort, K4 BF16 batch 1. No NWPU model execution, hidden access, submissions, downloads or hosted CI.

## Analysis

Use all 316 SHB and 182 SHA images. Original counts determine count errors and positive-only NAE. Cleaned points determine GAME and historical heads-per-megapixel strata. Count bands are 0, 1–100, 101–500, 501–5000 and >5000. Only three SHB images exceed 500. Empty-image metrics are unavailable for cohorts without zero images. Empty crops cannot establish background safety. Training mass ratios use batch-size-weighted sums.

Report the nine LC-040A gates at frozen precision and strict MAE improvement over original BJ separately for each domain. SHA's allowed MAE increase does not count as improvement. Compare BJ-P independently. BD, UJ and UD are descriptive. Use sorted paired IDs with 2000 common resamples, seed 2000, recomputing nonlinear scores per draw. Nominal percentile intervals condition on one seed.

Consider a separately registered P+L factorial only after reviewing meaningful improvements and tradeoffs. Otherwise prioritize matched U-Aux and multi-seed checks for review. No automatic next stage or paper change.
