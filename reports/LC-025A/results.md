# LC-025A · F4-B with training-only QPC

**COMPLETE / READY_FOR_REVIEW**.

One fresh B+QPC model completed E80 with 3,040 updates and 23,920 crop exposures. Its architecture, initialization,
data, learning rate, optimizer and inference path followed B80. The added final-only loss weight was .05.
Evaluation used the 182 previously observed official SHA images with >.31 owned count and >.05 raw floor.
B80 and U80 metrics were recomputed from archived predictions with zero additional forwards.

| Model | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B80+QPC | 131.357143 | 204.255483 | 41720.302198 | 131.247253 | 203.803544 | 131.247253 | 150.730769 | 165.906593 | 194.236264 | 0.220440 | -73.258242 |
| B80 | 160.406593 | 226.406325 | 51259.824176 | 159.945055 | 225.837951 | 159.945055 | 175.076923 | 184.956044 | 207.252747 | 0.212995 | -133.681319 |
| U80 | 143.697802 | 225.994493 | 51073.510989 | 143.423077 | 225.486519 | 143.423077 | 159.357143 | 171.686813 | 196.049451 | 0.226082 | -112.214286 |

| Model | Predicted | Under / Over / Exact images | TP / FP / FN | Params | Final FLOPs | Midpoint + final FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| B80+QPC | 65,637 | 119 / 62 / 1 | 39735 / 25902 / 39127 | 1,639,258 | 54,942,023,680 | 54,954,606,592 |
| B80 | 54,640 | 158 / 23 / 1 | 35042 / 19598 / 43820 | 1,639,258 | 54,942,023,680 | 54,954,606,592 |
| U80 | 58,547 | 142 / 38 / 2 | 37565 / 20982 / 41297 | 2,931,206 | 41,144,025,088 | 55,677,288,448 |

FLOPs denote one 512-pixel tile at the specified nominal dense scope.

| Contrast | Δ MAE [95% CI] | Δ RMSE [95% CI] | Δ nAP [95% CI] | Δ bias [95% CI] |
|---|---:|---:|---:|---:|
| B80+QPC-B80 | -29.049451 [-38.557280, -19.203159] | -22.150843 [-37.295460, -5.495986] | +0.007445 [+0.002986, +0.010878] | +60.423077 [+52.455495, +67.407830] |
| B80+QPC-U80 | -12.340659 [-22.258379, -3.367995] | -21.739011 [-36.242304, -6.975119] | -0.005641 [-0.008987, -0.002938] | +38.956044 [+30.258104, +47.758104] |

- Versus B80, the joint point-estimate gate passed.
- Versus U80, the joint point-estimate gate failed.

Intervals resample paired images 2,000 times at seed 2000, with pooled AP recomputed each draw.
Intervals are nominal and conditional on one seed. QPC remains experimental.

| Arm | Raw owned | Extra distinct GT | Remaining GT | Low-score duplicate / near / background FP |
|---|---:|---:|---:|---:|
| B80+QPC | 1,954,940 | 38,587 | 540 | 1,120,036 / 589,470 / 141,210 |
| B80 | 1,916,698 | 43,253 | 567 | 1,107,419 / 575,437 / 135,949 |
| U80 | 1,745,016 | 40,732 | 565 | 1,026,194 / 514,495 / 105,048 |

The descriptive auxiliary pass matches archived owned candidates in stable descending score order
at δ=.50. Candidates at or below .31 follow the fixed prefix and can only add assignments.
Bins are lower-open and upper-closed. Raw-pool coverage does not measure deployable recall.

[Training](training.md) · [Evaluation freeze](evaluation_freeze.json) · [Metrics](results/official_metrics.csv) · [Density and FP](results/official_density_decomposition.csv) · [Paired bootstrap](results/paired_bootstrap.csv) · [Confidence bins](results/confidence_bins.csv) · [Evidence](results/evidence.json)
