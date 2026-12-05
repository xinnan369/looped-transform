# LC-032A · COMPLETE / READY_FOR_REVIEW

Official NWPU-Crowd hidden-test server scores are **archived**. The four submission TXT files are in the [inference archive](inference/).
Each file contains 1,500 predictions in official test order. The held-out public validation cohort contains 500 images per arm.

Combined training and inference scope was 37383.15 seconds. One source seed, four fixed E80 checkpoints.

## Public validation

| Arm | MAE | RMSE | GAME(0) | GAME(1) | GAME(2) | GAME(3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BD | 249.5111 | 865.3100 | 249.5111 | 259.3141 | 268.7437 | 280.3035 |
| UD | 332.4777 | 958.3598 | 332.4777 | 339.7955 | 344.7866 | 352.7341 |
| BJ | 107.8844 | 552.7411 | 107.8844 | 113.4726 | 121.9176 | 135.6060 |
| UJ | 98.3832 | 533.6870 | 98.3832 | 104.5219 | 112.0164 | 125.0431 |

[Validation metrics and strata](val_metrics.csv) · [Paired 95% intervals](val_paired_bootstrap.csv) · [Training](training.md)
The held-out validation estimates and intervals apply to this one seed and validation cohort.

## Official hidden test

CrowdBenchmark Counting returned these scores on 2026-12-05. The owner corrected the upload order to match the Windows folder listing. In submission ID order, the arms are BD, BJ, UD and UJ. The server's metric labels are retained.

| Arm | Submission ID | O_MAE | O_MSE | O_NAE | Avg. MAE[S] | Avg. MAE[L] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BD | 3587 | 303.027 | 944.63 | 0.550072 | 1699.6 | 283.615 |
| UD | 3589 | 374.265 | 1017.88 | 0.763964 | 1800.31 | 331.794 |
| BJ | 3588 | 159.721 | 623.789 | 0.310912 | 1051.78 | 172.507 |
| UJ | 3590 | 145.191 | 587.45 | 0.289423 | 981.291 | 157.333 |

UJ had the lowest O_MAE, O_MSE and O_NAE among the four submissions. Point localization auxiliary supervision reduced O_MAE in both matched pairs. For shared weights, O_MAE fell from 303.027 (BD) to 159.721 (BJ). For independent weights, it fell from 374.265 (UD) to 145.191 (UJ). These are descriptive comparisons for one training seed using the platform's aggregate scores.

[Server CSV export](official_test/table_3.csv) · [Submission ID and prediction SHA-256 binding](official_test/submission_binding.json)
