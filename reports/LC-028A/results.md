# LC-028A · SHB density-only deployment with optional point supervision

**COMPLETE / READY_FOR_REVIEW**.

D and J trained from scratch on 400 SHB images for 4,000 updates each. D and pruned J each evaluated
316 official images once. Both deployed graphs have 1,637,505 parameters and 40,364,195,840 nominal
dense FLOPs per final 512-pixel tile. The J training graph retains the point auxiliary modules.
The trained J and exported density maps agreed exactly on the frozen FP32/BF16 synthetic probes.

| Arm | Original MAE | RMSE | MSE | Bias | Pred. total | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D | 9.946208 | 18.127997 | 328.624280 | -2.470546 | 38427.307500 | 9.914176 | 18.088961 | 9.914176 | 15.087507 | 20.905879 | 32.599061 |
| J | 12.511605 | 24.144764 | 582.969605 | -8.648277 | 36475.144549 | 12.409144 | 24.039635 | 12.409144 | 18.209027 | 24.443190 | 37.072431 |

| J minus D | Difference | Relative % | Nominal 95% CI |
|---|---:|---:|---:|
| mae | +2.565397 | +25.79% | [+1.536139, +3.653194] |
| rmse | +6.016766 | +33.19% | [+3.940625, +7.946316] |
| bias | -6.177731 | +250.06% | [-7.323379, -5.082976] |
| GAME0 | +2.494968 | +25.17% | [+1.468907, +3.586080] |
| GAME1 | +3.121520 | +20.69% | [+2.123813, +4.209601] |
| GAME2 | +3.537311 | +16.92% | [+2.673456, +4.458959] |
| GAME3 | +4.473370 | +13.72% | [+3.657856, +5.317317] |

The SHA direction of lower J MAE and RMSE did not replicate on SHB point estimates.
The nominal intervals use 2,000 paired images resamples at seed 2000, conditional on one seed.
The training cohorts were separate and both official benchmarks have been observed.
Historical SHB E40/B2 B point and U point MAE/RMSE/nAP were 16.667722/25.704935/.352932
and 17.142405/28.787689/.357209. These describe different schedules and outputs.

| Arm | Training parameters | Train staged FLOPs per tile | Eval median / p95 ms | Eval peak reserved bytes |
|---|---:|---:|---:|---:|
| D | 1,637,505 | 54,866,001,920 | 63.53 / 74.43 | 224,395,264 |
| J | 1,639,451 | 54,967,189,504 | 63.36 / 72.73 | 220,200,960 |

[Per-image and mass checks](results/per_image.csv) · [Density groups](results/metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · [J export and parity](evaluation_freeze.json) · [Training](training.md) · [Evidence](results/evidence.json)
