# LC-038A · Official test

**READY_FOR_REVIEW**

| Dataset | Metric | BJ mean ± sample SD | UJ mean ± sample SD | Paired BJ−UJ mean ± sample SD | BJ lower |
|---|---|---:|---:|---:|---:|
| SHA | MAE | 73.91751 ± 0.87707 | 73.87504 ± 0.82487 | 0.04247 ± 0.89608 | 1/3 |
| SHA | RMSE | 120.24064 ± 2.65720 | 120.18066 ± 0.83641 | 0.05998 ± 2.32319 | 2/3 |
| SHA | NAE | 0.19476 ± 0.00488 | 0.19523 ± 0.00238 | -0.00047 ± 0.00404 | 2/3 |
| SHA | BIAS | -14.31008 ± 9.23101 | -15.23473 ± 7.46465 | 0.92465 ± 1.93749 | 1/3 |
| SHA | GAME0 | 73.86145 ± 0.87780 | 73.87871 ± 0.92195 | -0.01726 ± 0.86625 | 1/3 |
| SHA | GAME1 | 84.41615 ± 0.82770 | 84.63163 ± 0.72868 | -0.21548 ± 0.27618 | 2/3 |
| SHA | GAME2 | 99.36763 ± 1.18981 | 99.71144 ± 0.93776 | -0.34381 ± 0.25725 | 3/3 |
| SHA | GAME3 | 126.35975 ± 1.60941 | 126.44023 ± 1.37398 | -0.08049 ± 0.83134 | 2/3 |
| SHB | MAE | 13.20157 ± 0.92913 | 14.19507 ± 0.91795 | -0.99350 ± 0.79737 | 3/3 |
| SHB | RMSE | 25.07650 ± 1.50661 | 27.37172 ± 1.90220 | -2.29522 ± 1.58867 | 3/3 |
| SHB | NAE | 0.09243 ± 0.00447 | 0.09759 ± 0.00429 | -0.00516 ± 0.00390 | 3/3 |
| SHB | BIAS | -10.00472 ± 1.56539 | -11.10505 ± 1.56117 | 1.10033 ± 1.34228 | 1/3 |
| SHB | GAME0 | 13.08394 ± 0.91201 | 14.05117 ± 0.90085 | -0.96723 ± 0.79316 | 3/3 |
| SHB | GAME1 | 18.94772 ± 0.97750 | 20.47624 ± 1.27007 | -1.52853 ± 1.06415 | 3/3 |
| SHB | GAME2 | 25.11248 ± 0.81877 | 26.58061 ± 1.28212 | -1.46813 ± 1.09328 | 3/3 |
| SHB | GAME3 | 37.35823 ± 0.32672 | 38.85738 ± 1.07404 | -1.49915 ± 0.99409 | 3/3 |

- **SHA**. mean MAE was higher for BJ, with BJ lower in 1 of 3 pairs and mean RMSE was higher for BJ, with BJ lower in 2 of 3 pairs.
- **SHB**. mean MAE was lower for BJ, with BJ lower in 3 of 3 pairs and mean RMSE was lower for BJ, with BJ lower in 3 of 3 pairs.

NAE uses positive original counts. GAME uses cleaned labels and fractional ownership. Bias is signed.
Seed 42 uses the unchanged LC-030A per-image archive. SHA and SHB were previously used in model development.
The shared density deployment reduces trainable parameters by 44.86%. Three paired seeds provide descriptive evidence.
The official results do not establish generalization to NWPU or statistical significance.

[Per-seed metrics](seed_metrics.csv) · [Paired differences](paired_seed_deltas.csv) · [Seed summaries](seed_summary.csv)
