# LoopCrowd final locked-model validation

Technical disposition: **READY_FOR_REVIEW**. Lower MAE is better. No search, checkpoint or seed selection. Seed 42 was available during development; seeds 43 and 44 were newly specified.

## native512

| Domain | Fixed seeds | B MAE (mean ± SD) | U MAE (mean ± SD) | Mean paired B−U ± SD | B wins/ties/losses | Image-paired 95% CI |
|---|---|---:|---:|---:|---:|---|
| SHA | 42,43,44 | 72.842 ± 0.974 | 71.748 ± 0.925 | +1.093 ± 1.715 | 1/0/2 | [-0.979, +3.244] |
| SHA | 43,44 | 73.381 ± 0.389 | 71.308 ± 0.737 | +2.073 ± 0.348 | 0/0/2 | [-0.101, +4.359] |
| SHB | 42,43,44 | 10.956 ± 0.826 | 10.962 ± 0.619 | -0.006 ± 0.253 | 1/0/2 | [-0.278, +0.252] |
| SHB | 43,44 | 11.234 ± 0.948 | 11.107 ± 0.800 | +0.127 ± 0.148 | 0/0/2 | [-0.184, +0.427] |
| NWPU | 42,43,44 | 65.597 ± 8.377 | 59.873 ± 6.976 | +5.724 ± 5.667 | 0/0/3 | [+0.306, +15.362] |
| NWPU | 43,44 | 61.607 ± 6.697 | 55.881 ± 1.317 | +5.726 ± 8.014 | 0/0/2 | [+0.282, +14.613] |

## adaptive

| Domain | Fixed seeds | B MAE (mean ± SD) | U MAE (mean ± SD) | Mean paired B−U ± SD | B wins/ties/losses | Image-paired 95% CI |
|---|---|---:|---:|---:|---:|---|
| SHA | 42,43,44 | 70.589 ± 1.685 | 69.764 ± 1.370 | +0.825 ± 1.577 | 1/0/2 | [-0.821, +2.483] |
| SHA | 43,44 | 70.868 ± 2.284 | 69.210 ± 1.383 | +1.658 ± 0.901 | 0/0/2 | [-0.245, +3.504] |
| SHB | 42,43,44 | 9.335 ± 1.245 | 8.578 ± 0.190 | +0.757 ± 1.387 | 1/0/2 | [+0.450, +1.079] |
| SHB | 43,44 | 9.520 ± 1.701 | 8.632 ± 0.234 | +0.888 ± 1.935 | 1/0/1 | [+0.485, +1.294] |
| NWPU | 42,43,44 | 65.589 ± 8.379 | 59.859 ± 6.985 | +5.729 ± 5.665 | 0/0/3 | [+0.309, +15.368] |
| NWPU | 43,44 | 61.597 ± 6.694 | 55.863 ± 1.317 | +5.735 ± 8.011 | 0/0/2 | [+0.290, +14.623] |

## Scope of the observed effect

- SHA: no uniform shared-model advantage; signed mean B−U +1.093.
- SHB: no uniform shared-model advantage; signed mean B−U -0.006.
- NWPU: higher MAE in all three paired seeds; signed mean B−U +5.724.

Intervals are conditional on the fixed fitted models and common sorted image IDs; they are not seed-population confidence intervals. This is a three-seed study with public evaluation only. Never exclude the five extreme NWPU images from its primary outcome. GAME, extreme and empty strata are diagnostic, not an accuracy veto. See paired.csv, ci.csv and strata.csv.

## Historical seed-42 ablation (not a three-seed result)

|Domain|Protocol|Arm|Comparator|MAE|Difference|
|---|---|---|---|---:|---:|
| SHA | native512 | BJ | NA | 73.468 | NA |
| SHA | native512 | BJ-P | BJ | 72.774 | -0.694 |
| SHA | native512 | BJ-PL | BJ-P | 73.163 | +0.389 |
| SHA | native512 | BJ-PG | BJ-P | 72.105 | -0.668 |
| SHA | native512 | BJ-PLG | BJ-PL | 72.028 | -1.135 |
| SHA | native512 | BJ-PLG-D | BJ-PLG | 71.763 | -0.264 |
| SHA | adaptive | BJ | NA | NA | NA |
| SHA | adaptive | BJ-P | BJ | 71.033 | NA |
| SHA | adaptive | BJ-PL | BJ-P | 72.159 | +1.125 |
| SHA | adaptive | BJ-PG | BJ-P | 70.022 | -1.011 |
| SHA | adaptive | BJ-PLG | BJ-PL | 71.159 | -1.000 |
| SHA | adaptive | BJ-PLG-D | BJ-PLG | 70.032 | -1.127 |
| SHB | native512 | BJ | NA | 12.512 | NA |
| SHB | native512 | BJ-P | BJ | 10.534 | -1.978 |
| SHB | native512 | BJ-PL | BJ-P | 10.846 | +0.312 |
| SHB | native512 | BJ-PG | BJ-P | 10.131 | -0.403 |
| SHB | native512 | BJ-PLG | BJ-PL | 10.663 | -0.184 |
| SHB | native512 | BJ-PLG-D | BJ-PLG | 10.400 | -0.263 |
| SHB | adaptive | BJ | NA | NA | NA |
| SHB | adaptive | BJ-P | BJ | 8.846 | NA |
| SHB | adaptive | BJ-PL | BJ-P | 8.701 | -0.146 |
| SHB | adaptive | BJ-PG | BJ-P | 8.601 | -0.245 |
| SHB | adaptive | BJ-PLG | BJ-PL | 8.581 | -0.120 |
| SHB | adaptive | BJ-PLG-D | BJ-PLG | 8.964 | +0.383 |
| NWPU | native512 | BJ | NA | 107.884 | NA |
| NWPU | native512 | BJ-P | BJ | 100.036 | -7.849 |
| NWPU | native512 | BJ-PL | BJ-P | 76.177 | -23.859 |
| NWPU | native512 | BJ-PG | BJ-P | 95.318 | -4.718 |
| NWPU | native512 | BJ-PLG | BJ-PL | 75.296 | -0.881 |
| NWPU | native512 | BJ-PLG-D | BJ-PLG | 73.576 | -1.720 |
| NWPU | adaptive | BJ | NA | NA | NA |
| NWPU | adaptive | BJ-P | BJ | 100.032 | NA |
| NWPU | adaptive | BJ-PL | BJ-P | 76.149 | -23.883 |
| NWPU | adaptive | BJ-PG | BJ-P | 95.308 | -4.725 |
| NWPU | adaptive | BJ-PLG | BJ-PL | 75.274 | -0.875 |
| NWPU | adaptive | BJ-PLG-D | BJ-PLG | 73.572 | -1.702 |

## Deployment

1,637,505 vs 2,969,793 parameters: sharing removes 1,332,288 (44.86%). This does not imply a 44.86% reduction in latency or dense FLOPs. See whole_image_timing.csv for measured per-image and descriptive reconstructed routed latency; copied rows never count as measured executions.

|Arm|Precision|parameters|FP32 bytes|512 dense FLOPs|pooled median ms|pooled p95 ms|tiles/s|peak allocated/reserved MiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BJ-PLG-D | bf16 | 1637505 | 6550020 | 40364195840 | 4.510 | 11.625 | 178.39 | 173.5/214.0 |
| BJ-PLG-D | fp32 | 1637505 | 6550020 | 40364195840 | 4.659 | 5.085 | 210.57 | 155.5/192.0 |
| UJ-PLG-D | bf16 | 2969793 | 11879172 | 40364195840 | 4.745 | 11.962 | 178.91 | 181.2/222.0 |
| UJ-PLG-D | fp32 | 2969793 | 11879172 | 40364195840 | 4.642 | 7.822 | 203.25 | 160.5/196.0 |
