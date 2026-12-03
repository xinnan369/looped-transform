# LC-018A · Directional refinement

**COMPLETE / READY_FOR_REVIEW**. F, A and U each traversed the same ordered 40 SHB internal validation images. The run executed 120 model-image traversals and 720 tile forwards. The actual final readouts reproduced historical E40 counts and pooled AP. A also matched every saved final native coordinate, identity and ownership flag. The run used zero training updates and zero official images.

## Within-model directional evolution

| Arm | z0–z3 cosine to z4 | k1–k4 relative update vs previous | Images rising through z3 | Images declining k1–k4 |
|---|---|---|---:|---:|
| F | 0.1781 / 0.5725 / 0.8413 / 0.9566 | 1.8234 / 1.0885 / 0.3538 / 0.3248 | 40/40 | 40/40 |
| A | 0.1690 / 0.4915 / 0.7829 / 0.9495 | 1.9470 / 0.9235 / 0.5175 / 0.3983 | 40/40 | 40/40 |
| U | 0.2710 / 0.5749 / 0.6768 / 0.8080 | 1.8930 / 1.0198 / 0.5830 / 0.5985 | 40/40 | 5/40 |

The primary estimate pools owned-token dot products within each image and weights each image equally. Earlier cosines and relative update sizes describe each model's own states. The final self-cosine is excluded from the rising test. The CSVs include token-pooled sensitivity, all-valid tokens, normalized endpoint distance, consecutive and update cosines, residual energies and undefined-norm counts. These observations do not establish contraction. [Déjà View Figure 3](https://arxiv.org/html/2605.30215v1#S4.F3)

## Native stage change and HQR head contribution

| Arm | Readout | MAE | RMSE | Local nAP |
|---|---|---:|---:|---:|
| F | k1 | 84.350000 | 104.252818 | 0.288218 |
| F | k2 | 17.275000 | 22.776633 | 0.343191 |
| F | k3 | 20.675000 | 26.030271 | 0.347587 |
| F | k4 | 16.875000 | 21.885497 | 0.347717 |
| F | actual | 16.875000 | 21.885497 | 0.347932 |
| A | k1 | 83.775000 | 104.438379 | 0.295431 |
| A | k2 | 16.625000 | 23.257794 | 0.339985 |
| A | k3 | 23.000000 | 28.995689 | 0.347280 |
| A | k4 | 17.950000 | 23.834848 | 0.349475 |
| A | actual | 17.950000 | 23.834848 | 0.349971 |
| U | k1 | 66.550000 | 84.223809 | 0.284936 |
| U | k2 | 18.175000 | 25.664664 | 0.345850 |
| U | k3 | 16.600000 | 24.202273 | 0.341861 |
| U | k4 | 19.975000 | 26.169161 | 0.353257 |
| U | actual | 19.975000 | 26.169161 | 0.353257 |

| Contrast | MAE Δ [95% CI] | RMSE Δ [95% CI] | Pooled nAP Δ [95% CI] |
|---|---:|---:|---:|
| F:k3-k2 | +3.40000 [+0.29937, +6.75000] | +3.25364 [-1.34169, +7.52896] | +0.00440 [+0.00049, +0.00831] |
| F:k4-k3 | -3.80000 [-6.27563, -1.62375] | -4.14477 [-6.90514, -1.76815] | +0.00013 [-0.00323, +0.00320] |
| F:k4-k2 | -0.40000 [-2.80000, +1.97562] | -0.89114 [-4.24733, +2.63460] | +0.00453 [+0.00201, +0.00716] |
| F:actual-k4 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00022 [-0.00013, +0.00053] |
| A:k3-k2 | +6.37500 [+1.07437, +11.70000] | +5.73789 [-2.23777, +13.72030] | +0.00729 [+0.00321, +0.01112] |
| A:k4-k3 | -5.05000 [-7.97563, -1.89938] | -5.16084 [-8.73842, -0.88581] | +0.00219 [-0.00078, +0.00426] |
| A:k4-k2 | +1.32500 [-2.70062, +5.32500] | +0.57705 [-4.96415, +6.19188] | +0.00949 [+0.00315, +0.01477] |
| A:actual-k4 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00050 [+0.00009, +0.00091] |
| U:k3-k2 | -1.57500 [-4.32500, +1.52562] | -1.46239 [-5.22812, +2.43585] | -0.00399 [-0.00904, +0.00089] |
| U:k4-k3 | +3.37500 [+1.10000, +5.52562] | +1.96689 [-0.95331, +4.72108] | +0.01140 [+0.00696, +0.01536] |
| U:k4-k2 | +1.80000 [-1.05063, +4.67500] | +0.50450 [-4.21588, +5.14949] | +0.00741 [+0.00224, +0.01228] |
| U:actual-k4 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |

The k1–k4 readouts use the ordinary native point head. The actual output for F and A uses HQR offsets from the same traversal. Intermediate heads come from the four-call trajectory. Local nAP pools all in-frame score > 0.05 candidates. Counting uses owned candidates with score > 0.30. Paired intervals use 2,000 image resamples with seed 2000 and recompute pooled AP for every draw.

## High-density errors

| Arm | Actual MAE | Signed bias/image | FP | FN | Duplicate FP | Near localization FP | Background FP | Native k3→k4 new/lost owned detections |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F | 23.182 | +7.909 | 804 | 717 | 627 | 152 | 25 | 104/215 |
| A | 29.455 | +11.091 | 847 | 725 | 664 | 153 | 30 | 87/254 |
| U | 31.455 | +12.182 | 863 | 729 | 675 | 157 | 31 | 327/238 |

On the 11 high-density validation images, F minus U has -59 FP and -12 FN, including +0 unmatched heads with no strict raw-pool candidate. The FP difference comprises -48 duplicates, -5 near-localization FP and -6 background FP under the definitions below. Because signed count bias combines FP and FN, lower count error alone does not identify better localization.

Duplicate FP are unmatched owned predictions within a strict spacing-normalized distance of 0.50 from some GT. Near-localization FP have no strict 0.50 neighbor but have a strict 1.0 neighbor. Background FP have neither. Identity transitions use source tile, grid row, grid column and slot. Threshold and geometry categories can overlap. The archived correlation uses per-image AP as a proxy, and the high-density subset has 11 images from one trained seed.

## Next hypothesis

No new intervention is selected. Within-model alignment, changes from the ordinary decoder and changes from the HQR head measure different parts of the system. The single-seed diagnostic and the paired intervals do not identify which proposed architecture change would remedy the remaining errors.

[State distributions](results/state_summary.csv) · [State contrasts](results/state_paired.csv) · [Per-image states](results/state_per_image.csv) · [Per-image paired deltas](results/state_deltas_per_image.csv) · [Point and density metrics](results/point_summary.csv) · [Paired metric intervals](results/point_paired.csv) · [Slot identity transitions](results/identity_transitions.csv) · [Late-update correlations](results/late_correlations.csv) · [F gate scales](results/f_scales_per_tile.csv) · [Freeze](freeze.json) · [Native ledger hashes](results/evidence.json)
