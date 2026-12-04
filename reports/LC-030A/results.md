# LC-030A · Shared × auxiliary density factorial

**COMPLETE / READY_FOR_REVIEW**.

The matrices use identical images within each dataset. SHA BJ is historical full-dual density output.
Its strict pruning comparison is synthetic only. SHB BJ and the new UJ arms used pruned density-only scoring.
SHA UD is hash-verified from draft PR #110, whose separate review remains pending.

## SHA

| Arm | MAE | RMSE | MSE | Bias | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BD | 79.595249 | 127.670866 | 16299.849953 | 2.698935 | 79.634443 | 90.390585 | 106.795442 | 135.530211 |
| UD | 78.874776 | 128.259837 | 16450.585662 | -6.375823 | 78.907743 | 89.635906 | 105.861433 | 134.487993 |
| BJ | 73.467512 | 123.279038 | 15197.721247 | -18.976645 | 73.489960 | 84.332231 | 99.699355 | 127.146225 |
| UJ | 74.449201 | 120.575227 | 14538.385309 | -18.248590 | 74.504146 | 84.836209 | 100.023735 | 126.272646 |

| Contrast | Metric | Estimate | Nominal 95% CI |
|---|---|---:|---:|
| BJ-UJ | mae | -0.981689 | [-4.392272, +2.852964] |
| BJ-UJ | rmse | +2.703811 | [-4.911761, +10.111069] |
| BD-UD | mae | +0.720473 | [-2.366363, +4.072784] |
| BD-UD | rmse | -0.588971 | [-5.688064, +6.266235] |
| BJ-BD | mae | -6.127737 | [-12.418533, +0.258798] |
| BJ-BD | rmse | -4.391828 | [-13.527762, +5.880517] |
| UJ-UD | mae | -4.425575 | [-10.768848, +1.923666] |
| UJ-UD | rmse | -7.684610 | [-22.293985, +6.831537] |
| BJ-UD | mae | -5.407264 | [-11.633576, +0.834977] |
| BJ-UD | rmse | -4.980798 | [-16.458376, +7.045652] |
| interaction | mae | -1.702162 | [-5.622457, +2.424023] |
| interaction | rmse | +3.292782 | [-5.420813, +12.003525] |

| Arm | Training params | Scored params | Nominal final FLOPs/tile | Median ms/image | Peak reserved bytes |
|---|---:|---:|---:|---:|---:|
| BD | 1,637,505 | 1,637,505 | 40,364,195,840 | 60.31 | 226,492,416 |
| UD | 2,969,793 | 2,969,793 | 40,364,195,840 | 62.90 | 230,686,720 |
| BJ | 1,639,451 | 1,639,451 | 54,948,315,136 | 81.84 | 356,515,840 |
| UJ | 2,971,739 | 2,969,793 | 40,364,195,840 | 61.59 | 230,686,720 |

[SHA strata and totals](SHA/results/metrics.csv) · [All paired intervals](SHA/results/paired_bootstrap.csv) · [Per image](SHA/results/per_image.csv)

## SHB

| Arm | MAE | RMSE | MSE | Bias | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BD | 9.946208 | 18.127997 | 328.624280 | -2.470546 | 9.914176 | 15.087507 | 20.905879 | 32.599061 |
| UD | 10.028362 | 18.608165 | 346.263797 | -2.573167 | 10.029333 | 15.285815 | 21.205977 | 32.701284 |
| BJ | 12.511605 | 24.144764 | 582.969605 | -8.648277 | 12.409144 | 18.209027 | 24.443190 | 37.072431 |
| UJ | 14.399532 | 28.182956 | 794.279020 | -11.174895 | 14.268108 | 20.825671 | 26.906793 | 39.239415 |

| Contrast | Metric | Estimate | Nominal 95% CI |
|---|---|---:|---:|
| BJ-UJ | mae | -1.887927 | [-2.564264, -1.229519] |
| BJ-UJ | rmse | -4.038193 | [-5.232180, -2.849178] |
| BD-UD | mae | -0.082153 | [-0.474505, +0.308705] |
| BD-UD | rmse | -0.480168 | [-1.270534, +0.318572] |
| BJ-BD | mae | +2.565397 | [+1.536139, +3.653194] |
| BJ-BD | rmse | +6.016766 | [+3.940625, +7.946316] |
| UJ-UD | mae | +4.371170 | [+2.990449, +5.825921] |
| UJ-UD | rmse | +9.574791 | [+7.001839, +12.031949] |
| BJ-UD | mae | +2.483243 | [+1.513519, +3.492473] |
| BJ-UD | rmse | +5.536599 | [+3.739756, +7.141363] |
| interaction | mae | -1.805773 | [-2.490209, -1.117754] |
| interaction | rmse | -3.558025 | [-4.621630, -2.438569] |

| Arm | Training params | Scored params | Nominal final FLOPs/tile | Median ms/image | Peak reserved bytes |
|---|---:|---:|---:|---:|---:|
| BD | 1,637,505 | 1,637,505 | 40,364,195,840 | 63.53 | 224,395,264 |
| UD | 2,969,793 | 2,969,793 | 40,364,195,840 | 66.09 | 226,492,416 |
| BJ | 1,639,451 | 1,637,505 | 40,364,195,840 | 63.36 | 220,200,960 |
| UJ | 2,971,739 | 2,969,793 | 40,364,195,840 | 65.67 | 230,686,720 |

[SHB strata and totals](SHB/results/metrics.csv) · [All paired intervals](SHB/results/paired_bootstrap.csv) · [Per image](SHB/results/per_image.csv)

The registered directional B-Aux criterion across both datasets was **missed**.

The interaction uses all four metrics recomputed on the same bootstrap draw, including each RMSE.
Nominal intervals use 2,000 paired resamples at seed 2000. The experiment compares independently initialized
recipes on previously observed official sets at one model seed. Adoption is reserved for owner review.

[Training](training.md) · [Hash inventory](evidence.json)
