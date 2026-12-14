# LC-052A · Final BJ-P seed replication

Issue #161 on accepted #160. The original LC-040A shared K4 architecture is fixed. No added capacity, loss search, NWPU execution, new UJ-P evaluation, seed selection or follow-up. The LC-049A STOP and all earlier negative outcomes stand. V8 unchanged.

## Source and matching

Use local ResNet18 V1 only. Fresh initialization at each seed. The LC-038A BJ recipe gains only a dataset-specific progressive flag. Match initial state, RNG and exact per-seed exposure against the archived BJ manifests and histories. No photometric augmentation. SHA retains 299 train and 182 test images under correction #131, excluding train/IMG_121 and keeping test/IMG_98. SHB uses 400 train and 316 test. Full CPU tests, legacy fingerprints, archived checkpoint hashes, deployment parity, schedule, optimizer coverage and temporary historical archive rehearsal precede the freeze. The rehearsal repeats historical seed 42 to test zero sample SD and never supplies new measurements.

## Single attempt

Run SHB43, SHB44, SHA43, SHA44 serially. Each arm uses E80, crop 768, batch 8 with SHA last batch 3, four workers, BF16 AdamW 0.0002, weight decay 0.01, warmup 5%, cosine to 0.00002, EMA 0.99 and live BN. Full point loss includes HQR 0.05, QP-LCU 0.02, QPC 0.05 and midpoint 0.25. Scale by 1 through E40, 0.1 + 0.45 × (1 + cos(π × (epoch − 40)/30)) through E69 and 0.1 thereafter. Preserve final and midpoint spatial density plus relative count residual at 1 and 0.25. The runner's existing uj_prefix transport holds matched BJ loss and unweighted batch-mean final predicted mass for E1–40. Stop if either absolute deviation exceeds 0.01 × abs(reference) + 0.000001. This is a numerical guard with no bitwise training claim.

Require one idle RTX 3090 with 12 GiB free before each arm. Shared train and evaluation limit 10,800 seconds. Total 14,080 updates and 111,840 crops. No retry, resume or training validation. Seal all four E80 checkpoints and six-key-pruned density deployments before scoring 996 model-images. Native 512 tiles, overlap 128, fractional ownership, K4 BF16 batch one. Check dimensions, IDs, tiles, original and cleaned truth for every model.

## Analysis

Use original counts for MAE, RMSE, bias and positive NAE. Use cleaned points for GAME0–3 and historical heads/MP strata, original counts for count bands. Report seeds 42/43/44, arithmetic means and sample SD with denominator 2. Primary differences are BJ-P minus BJ by seed. Negative error deltas favor BJ-P. Compare mean MAE strictly below the full precision historical BJ mean and RMSE and GAME3 at or below their corresponding means. Separate mean MAE aspirations are SHA below 70 and SHB below 10. Report UJ descriptively and UJ-P only at seed 42. Within each dataset and seed use 2,000 paired sorted-ID replacement draws with seed 2000, recomputing nonlinear metrics per draw. Nominal 95% intervals condition on the fixed fit. Previously observed development cohorts, no independent holdout, significance or empty-scene claim.
