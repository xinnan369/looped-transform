# LC-032A · COMPLETE / READY_FOR_REVIEW

Hidden-test server metrics are **PENDING_OWNER_SUBMISSION**. The four submission TXT files are in the [inference archive](inference/).
Each file contains 1,500 predictions in official test order. The held-out public validation cohort contains 500 images per arm.

Combined training and inference scope was 37383.15 seconds. One source seed, four fixed E80 checkpoints.

| Arm | MAE | RMSE | GAME(0) | GAME(1) | GAME(2) | GAME(3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BD | 249.5111 | 865.3100 | 249.5111 | 259.3141 | 268.7437 | 280.3035 |
| UD | 332.4777 | 958.3598 | 332.4777 | 339.7955 | 344.7866 | 352.7341 |
| BJ | 107.8844 | 552.7411 | 107.8844 | 113.4726 | 121.9176 | 135.6060 |
| UJ | 98.3832 | 533.6870 | 98.3832 | 104.5219 | 112.0164 | 125.0431 |

[Validation metrics and strata](val_metrics.csv) · [Paired 95% intervals](val_paired_bootstrap.csv) · [Training](training.md)
The held-out validation estimates and intervals apply to this one seed and validation cohort.
