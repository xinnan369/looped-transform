# LC-023A · Why SHA counts are low at the frozen operating point

**Complete · READY_FOR_REVIEW.** CPU-only audit of the exact LC-022A archive at `02d3dc5a5e1cc4b993eab4545cb98f4a03929632`. The analysis ran zero model forwards, GPU jobs and optimizer updates. F4-B remains the selected architecture.

## Where the undercount occurs

The frozen owned score rule `>.31` retained 51,120 B predictions and 54,987 U predictions for 78,970 original heads. The average count errors were −153.02 and −131.77 heads per image. The paired difference B−U was −21.25 heads per image, with nominal 95% CI [−31.50, −11.03]. The same 182 official IDs, including `test/IMG_98`, were used for both arms. Recomputed MAE, RMSE, GAME and pooled local nAP matched the archived per-image and overall evidence. [Metric parity](metric_parity.json)

| Quantity on the same 182 images | F4-B | U4 |
|---|---:|---:|
| Original-label MAE / RMSE | 165.165 / 245.857 | 147.984 / 241.237 |
| Clean-label MAE / RMSE | 164.626 / 245.282 | 147.610 / 240.723 |
| Pooled local nAP | .223645 | .223754 |
| Fixed-rule TP / FP / FN against 78,862 clean GT | 34,192 / 16,928 / 44,670 | 36,208 / 18,779 / 42,654 |
| Owned candidates in archived pool | 1,877,029 | 1,727,015 |
| Owned candidates at or below .31 | 1,825,909 | 1,672,028 |
| Additional distinct GT assigned in that low-score tail | 44,062 | 42,045 |
| Clean GT still unassigned after the full owned pool | 608 | 609 |
| Low-tail duplicate / near / background FP | 1,086,407 / 564,871 / 130,569 | 1,014,675 / 512,150 / 103,158 |

The extra assignments cover about 98.6% of fixed-rule misses for both models under the existing normalized distance rule. B gained 11.08 more assignments per image than U [6.91, 15.26], while the remaining unassigned difference was −0.0055 per image [−0.418, 0.506]. B also supplied 150,014 more raw owned candidates. The near-equal residuals show that a candidate can often reach the label geometrically. They leave open whether the model can reliably distinguish that candidate from nearby alternatives. The low-score tail assigns just 2.41% of B candidates and 2.51% of U candidates, so the large potential coverage is not an operating-point result.

In the (.20,.31] bin, 13.98% of B candidates and 13.58% of U candidates were assigned. In (.31,.40] the fractions were 63.42% and 62.78%. The (.60,.80] bin contains only nine B and seven U candidates, and (.80,1] is empty. Assignment fractions depend on competition for GT in score order and should be read as descriptive reliability, rather than estimates of independently calibrated probabilities.

This auxiliary pass processes archived owned candidates above the strict native raw floor in stable descending score order at δ=.50, with a candidate assigned to at most one GT. The fixed `>.31` prefix exactly preserves candidate order and GT assignments. Lower scores can only extend those assignments. The native sigmoid score was float32 and was promoted losslessly to float64 in the archive. The score bins use open lower and closed upper endpoints compared in the archived representation, and the fixed count rule exactly matches LC-022A. The raw AP calculation still pools all archived tiles, including unowned candidates, using the original ranking and matching. Scores at or below the native raw floor are absent. [Per-image decomposition](per_image.csv) · [Score bins and assigned fractions](score_bins.csv) · [Paired score-bin differences per image](score_bins_paired.csv)

## What training can establish

Both runs completed 40 epochs of 150 successful updates, including a final one-image batch each epoch. The 12,000 per-update records agree with the histories and sealed E40 EMA .99 endpoints with live BN, with zero skipped updates and no validation or official scoring during training. Both replay the same crop and image order and the same 300-update warmup and cosine schedule, peaking at 2e−4 and ending at 2e−5. All logged update losses and raw gradient norms are finite.

| Arm | E31–35 to E36–40 mean total loss | Early loss change | Final loss change | Mean raw gradient L2 change |
|---|---:|---:|---:|---:|
| B | .49623 → .48872 (−1.51%) | −1.43% | −1.53% | −1.27% |
| U | .44484 → .43698 (−1.77%) | −1.51% | −1.83% | −0.53% |

Losses continued to decline modestly with the scheduled LR reduction. The training traces show no nonfinite or skipped-update instability. Whether training was long enough for official accuracy is **indeterminate**. B and U use different composite losses, and neither run provides a validation trajectory. Shared statistics include positive and negative target slots. The B-only HQR and QP logs include loss terms and selected logit/score diagnostics for those mechanisms. The archive has no comparable full training score distribution for the two arms. [Per-epoch logs](per_epoch.csv) · [Block means and medians](training_periods.csv) · [Late changes](late_change.csv) · [HQR and QP traces](hqr_qp_by_epoch.csv)

![Training loss and gradient trends](training_trends.png)

## Density, scale, context and target capacity

The training-only crop replay verified 245 of 299 images require padding at 768 px. Across 40 epochs it found 5,397,800 sampled heads, 2,014 overflow heads (0.0373%) and 1,893,073,000 padding pixels (26.84%). Valid pixel fractions were 82.23%, 77.60% and 59.70% by low, mid and high training density. High-density crops contained 1,735 of the 2,014 overflow heads. These are target exposures under the frozen crop policy. Official predictions used separate inference window geometry at 512 px with 128 px overlap. [Crop replay by epoch and density](train_crop_density.csv)

| Official density | Images | B−U MAE [nominal 95% CI] | B SSE / 182 | U SSE / 182 |
|---|---:|---:|---:|---:|
| Low | 64 | +19.78 [11.75, 27.78] | 6,659 | 4,946 |
| Mid | 65 | +21.09 [10.97, 32.06] | 14,843 | 12,229 |
| High | 53 | +9.25 [−16.02, 33.51] | 38,944 | 41,020 |

B's smaller high-density SSE contribution is outweighed by its larger low- and mid-density contributions. At the fixed rule, B−U MAE was +19.03 on 166 multi-tile images [9.48, 27.90] and −2.00 on 16 single-tile images [−10.13, 5.00]. By minimum dimension it was +8.49 for <512 px, +24.03 for 512–767 px and +17.95 for ≥768 px. Image dimensions, density and tile count covary, so these are descriptive subgroup differences.

Nearest-neighbor GT distance in native pixels measures annotation spacing. The five strata are [0,4), [4,8), [8,16), [16,32) and ≥32 px. The 118 zero-distance labels stay in the first stratum as separate annotation IDs, and each ID counts at most once per matching pass. The <4 px stratum had the lowest raw-pool coverage, 90.28% for B and 90.52% for U. Among 2,081 GT within 4 px of an interior ownership boundary, fixed-rule recall was 43.20% for B versus 43.36% away from seams, and 45.31% for U versus 45.93% away. The exact windows were replayed from the frozen dimensions and tile geometry and checked against the exported tile bounds and ownership flags. Neither the seam comparison nor the padding correlation isolates a causal scale effect. [Size, tile and density aggregates](image_groups.csv) · [Spacing recall and distances](spacing_and_seams.csv) · [Paired bootstrap](paired_bootstrap.csv)

![Score-bin assignments and density SSE](score_density.png)

## First follow-up

Prioritize a **training-only confidence calibration plan** for B and U. Prespecify a training-only procedure to measure how score separates distinct matched heads from duplicates and background. Freeze its input data, score mapping, comparator and decision rule before any further benchmark use. The strongest evidence here is how often the existing candidates can reach missed labels while remaining below the transferred operating threshold. The traces leave training length unresolved, and the size/tiling associations do not identify which context change would help. This audit selects no numeric threshold and launches no follow-up.

All paired intervals use 2,000 image resamples with seed 2000. They are descriptive with no multiplicity adjustment and are conditional on the one training seed. The official SHA archive has been observed. Further SHA comparisons would be screening.

[Bound inputs](inputs.json) · [Verified output files](evidence.json) · [Run log](run.log) · [Synthetic checks](tests.txt)
