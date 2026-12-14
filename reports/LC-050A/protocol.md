# LC-050A · BJ-P-L3

Issue #157 stacks on the reviewed LC-049A STOP. Only SHB then SHA, one fresh E80 each, seed 42. V8 unchanged. No NWPU runs or follow-up. Previously observed official tests support development comparisons only.

## Intervention and accounting

The original BJ-P keeps its p2 skip, two-block p3, width 192, K4 shared unshifted window 8, six heads, FFN 768, LoopNorm, TimeGates, nearest p2 fusion and stride-4 heads. The two pretrained torchvision Layer3 blocks move attention to stride 16. The stage and resolution change together, so separate effects cannot be identified. No TinyViT reproduction or matched expanded unshared comparison.

ResNet18 IMAGENET1K_V1 is loaded strictly from the frozen local file. All 25 serialized Layer3 tensors match. Its legacy format omits five BN num_batches_tracked counters. PyTorch supplies zeros on strict load. All 30 state entries hash identically to an independently loaded stage. BN stays live. After original construction, a CPU seed-42 fork replaces the projection. Only its weight shape and bias values change among original keys. The freeze enumerates identical keys and records unchanged RNG and backbone hashes.

At 512 the 1024 tokens are one quarter of P. The 4M parameter cap applies only here. Dense FLOPs must be below 40,364,195,840. See layerwise_flops.csv for Conv, Linear and attention counts per module summed over calls under scripts/profile.py. Compare latency and peak memory separately. No speed claim from token count.

## Training and evaluation

SHB 400/316 and SHA 299/182 retain the original manifests, omitting SHA train/IMG_121 and keeping test/IMG_98. Use LC-040A exposures, random 768 crops, batch 8 (last SHA 3), four workers, BF16, AdamW 0.0002 with decay 0.01, warmup 5% then cosine to 0.00002, EMA 0.99. Frozen progressive weight scales the complete point objective (1 through E40, cosine to 0.1 by E70, then constant). Density final and midpoint weights remain 1 and 0.25. No prefix loss restriction. Combined 7040 updates, 55920 crops and 5400 seconds charged including evaluation. Require 12 GiB free before each. Stop on failure without retry.

Seal both E80 training and six-key-pruned deployments before 498 native BF16 final-only predictions with tiles 512, overlap 128, batch one and fractional ownership. Original counts for MAE, RMSE, bias and positive NAE. Cleaned points for GAME0–3 and historical heads/MP bins. Match all IDs, geometry, truth and strata to eleven prior arms. Compare against P with strict MAE and inclusive RMSE and GAME3. Separately test strict componentwise minima and MAE below 70 on SHA or 10 on SHB. Each sorted cohort or group shares 2000 replacement draws at seed 2000 across models. Recompute nonlinear metrics within draws. Nominal percentile intervals condition on seed 42. No selection, calibration, empty-scene claim or independent confirmation.
