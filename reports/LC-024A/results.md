# LC-024A · ShanghaiTech A E80 / batch 8

**COMPLETE / READY_FOR_REVIEW**.

The same 299 training images were used for B and U. Each arm completed 23,920 crop exposures
and 3,040 optimizer updates over 80 epochs. At batch 8, each epoch ended with one batch of three.
Compared with E40/batch 2, this doubles exposures and reduces optimizer updates by 49.33%.
Both knobs changed together. The comparison screens a jointly changed recipe on the previously observed SHA benchmark.

Each sealed E80 EMA + live BN model scored the same 182 official images once. Both E40 rows
come from the reviewed LC-022A coordinate archives. Original GT totals 78,970 and cleaned GT totals 78,862.
Strict count >.31 and raw >.05 carry over from LC-022A. GAME is computed on cleaned GT.

| Arm | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP | Signed bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B80 | 160.406593 | 226.406325 | 51259.824176 | 159.945055 | 225.837951 | 159.945055 | 175.076923 | 184.956044 | 207.252747 | 0.212995 | -133.681319 |
| U80 | 143.697802 | 225.994493 | 51073.510989 | 143.423077 | 225.486519 | 143.423077 | 159.357143 | 171.686813 | 196.049451 | 0.226082 | -112.214286 |
| B40 | 165.164835 | 245.856699 | 60445.516484 | 164.626374 | 245.281628 | 164.626374 | 177.208791 | 186.857143 | 207.274725 | 0.223645 | -153.021978 |
| U40 | 147.983516 | 241.236865 | 58195.225275 | 147.609890 | 240.722687 | 147.609890 | 165.181319 | 176.708791 | 200.258242 | 0.223754 | -131.774725 |

| Arm | Predicted | Under / Over / Exact images | TP / FP / FN | Params | Final FLOPs | Midpoint + final FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| B80 | 54,640 | 158 / 23 / 1 | 35,042 / 19,598 / 43,820 | 1,639,258 | 54,942,023,680 | 54,954,606,592 |
| U80 | 58,547 | 142 / 38 / 2 | 37,565 / 20,982 / 41,297 | 2,931,206 | 41,144,025,088 | 55,677,288,448 |
| B40 | 51,120 | 165 / 17 / 0 | 34,192 / 16,928 / 44,670 | 1,639,258 | 54,942,023,680 | 54,954,606,592 |
| U40 | 54,987 | 152 / 30 / 0 | 36,208 / 18,779 / 42,654 | 2,931,206 | 41,144,025,088 | 55,677,288,448 |

FLOPs are nominal dense counts per 512-pixel tile. Counts above are the full 182-image totals.

| Paired contrast | Δ MAE [95% CI] | Δ RMSE [95% CI] | Δ local nAP [95% CI] | Δ bias [95% CI] |
|---|---:|---:|---:|---:|
| B80-U80 | +16.708791 [+5.211676, +27.616071] | +0.411832 [-26.216019, +26.549842] | -0.013086 [-0.016404, -0.009639] | -21.467033 [-31.758379, -9.845055] |
| B80-B40 | -4.758242 [-16.353571, +7.100000] | -19.450374 [-45.174051, +7.900698] | -0.010650 [-0.014443, -0.006239] | +19.340659 [+7.455907, +32.961813] |
| U80-U40 | -4.285714 [-14.351923, +4.918681] | -15.242372 [-29.763901, +0.196829] | +0.002328 [-0.001221, +0.006105] | +19.560440 [+9.010714, +30.638187] |

- B80-U80 point estimates. Both count errors lower **no**, higher nAP **no**, all three improved **no**.
- B80-B40 point estimates. Both count errors lower **yes**, higher nAP **no**, all three improved **no**.
- U80-U40 point estimates. Both count errors lower **yes**, higher nAP **yes**, all three improved **yes**.

Paired image bootstrap uses 2,000 resamples with seed 2000 and recomputes pooled AP on each draw.
Intervals are nominal and conditional on one training seed. B remains the selected architecture.

[Training](training.md) · [CPU/train freeze](freeze.json) · [Official freeze](evaluation_freeze.json) · [Metrics by density](results/official_metrics.csv) · [FP and SSE decomposition](results/official_density_decomposition.csv) · [Paired intervals](results/paired_bootstrap.csv) · [Inventory](results/evidence.json)
