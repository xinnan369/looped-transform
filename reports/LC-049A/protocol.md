# LC-049A · Staged BW-only development screen

Revised Issue #155 replaces the original instructions. [Acknowledgment](https://github.com/xinnan369/looped-transform/issues/155#issuecomment-7688279209). Windows, WSL, GPU and local archives showed no active LC-049A worker or prior BW endpoints. The named branch was absent locally and remotely and was created from accepted #154 head 1b42a300. Never launch NWPU BJ-P-B. Preserve V8 and all historical results. No downloads, retries, resume, selection, calibration, hidden data, submission or automatic follow-up.

## Frozen design

Each E80 arm starts fresh from cached R18 seed 42. Match LC-048A W common tensors and downstream RNG plus LC-048A B added layer2 blocks. Two stride-one BasicBlock(128,128), no downsample, seed 42048 in an isolated fork, Kaiming fan-out and zero last BN gamma. Verify exact initial identity. K4 shared, unshifted window 8, width 240, six heads of 40, FFN 960, GN24, coordinates 244 to 4, TimeGates 3 × 240. Hard limits 3M deploy parameters and 65G final512 dense FLOPs.

Use crop 768, physical batch 8, workers 4, BF16, AdamW .0002 with .01 decay, 5% warmup cosine to .00002, EMA .99 and live BN. Multiply the entire final point + .05 HQR + .02 QP-LCU + .05 QPC + .25 midpoint objective by one through E40, .1 + .45 × (1 + cos(π(e−40)/30)) E41–69, and .1 through E80. Keep relative count and spatial density final plus .25 midpoint. Match historical exposure without forcing equal losses. No intermediate validation. One RTX 3090 with at least 12 GiB free before each arm. Stop on missing evidence, nonfinite, OOM or deadline.

## Stages and evidence

CPU checks bind the LC-032A training and public validation assets, LC-040A/046A/047A/048A archives, exact model, source and data hashes and 80 exposure rows per dataset. Preserve SHA train/IMG_121 exclusion and test/IMG_98 retention. Rehearse the archive in temporary storage using historical outputs only.

Stage A runs SHB then SHA within 5,400 seconds including evaluation. Seal both E80 endpoints and density-only graphs before scoring 316 and 182 images. Compute unrounded componentwise limits from registered internal controls. Require all strict inequalities.

| Dataset | MAE below | RMSE below | GAME3 below |
|---|---:|---:|---:|
| SHA | 71.23845997877689 | 115.8438216181973 | 122.94272666308295 |
| SHB | 9.89254722041381 | 18.127997140934124 | 32.016913260916795 |

Ties fail. Verify scope, exits, seals, histories, predictions and cohort identities. Save the decision and stage A archive before any conditional execution. Only a verified pass permits stage B. Stage B uses fresh NWPU BW only, 3,109 training images and 500 public validation images within 10,800 seconds. No time borrowing. Keep the frozen LC-047A P and LC-041A practical gates separately, including respective empty limits 8.47847396024613 and 4.359697846520613. Keep 35 empties including 3348. Secondary 495 excludes only 3146, 3234, 3353, 3408 and 3587.

All sweeps use native512 overlap128 fractional ownership, K4 BF16 batch one. Original GT for count errors and positive NAE, cleaned for GAME0–3 and density bands. Sorted paired IDs, 2,000 common replacement draws with seed 2000 per cohort/group. Recompute nonlinear metrics per draw. Nominal percentile 95% bounds condition on seed 42. Interaction BW − B − W + P is descriptive. No background claim on ShanghaiTech, external superiority claim or independent confirmation. Stop for consolidated review.
