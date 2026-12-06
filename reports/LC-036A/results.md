# LC-036A · READY_FOR_REVIEW

All predeclared practical criteria passed: **no**.
Combined time 8606.2 seconds.

| Gate | Criterion | Result | Threshold | Pass |
| --- | --- | ---: | ---: | --- |
| practical | high_mae | 597.6895 | < 693.6532 | True |
| practical | high_rmse | 1458.9381 | < 1676.4207 | True |
| practical | mid_high_mae | 342.4667 | < 369.8814 | True |
| practical | extreme_mae | 4936.4770 | < 6197.7744 | True |
| practical | high_mass_distance | 0.2297 | < 0.4431 | True |
| practical | low_mae | 48.6567 | <= 36.0180 | False |
| practical | empty_mean | 43.0036 | <= 27.9530 | False |
| practical | mae | 147.4826 | < 152.9859 | True |
| practical | rmse | 624.2116 | < 713.3646 | True |
| practical | e40_ratio | 0.6195 | >= 0.6000 | True |
| practical | e80_ratio | 0.8078 | >= 0.8000 | True |
| replacement | high_mae | 597.6895 | <= 459.3363 | False |
| replacement | high_rmse | 1458.9381 | <= 1278.1891 | False |
| replacement | high_ratio_min | 0.7703 | >= 0.8000 | False |
| replacement | high_ratio_max | 0.7703 | <= 1.2000 | True |
| replacement | mae | 147.4826 | <= 114.6584 | False |
| replacement | rmse | 624.2116 | <= 545.8713 | False |
| stretch | mae | 147.4826 | <= 107.8844 | False |
| stretch | high_mae | 597.6895 | <= 429.9122 | False |

| Arm | High90 MAE | High90 RMSE | High90 count ratio | Low410 MAE | Overall MAE | Overall RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BD-RC64-GN | 597.6895 | 1458.9381 | 0.7703 | 48.6567 | 147.4826 | 624.2116 |
| BD-RC64 | 693.6532 | 1676.4207 | 0.5569 | 34.3029 | 152.9859 | 713.3646 |
| BD-R | 459.3363 | 1278.1891 | 0.8220 | 38.9974 | 114.6584 | 545.8713 |
| BD | 1006.9335 | 2021.3247 | 0.3822 | 83.2477 | 249.5111 | 865.3100 |
| BJ | 429.9122 | 1295.2906 | 0.7386 | 37.1954 | 107.8844 | 552.7411 |
| UJ | 390.8066 | 1251.4144 | 0.7696 | 34.1927 | 98.3832 | 533.6870 |
| BD-RB | 493.2465 | 1333.5951 | 0.7616 | 38.2511 | 120.1503 | 568.8801 |

One seed and previously observed development data. Nominal bootstrap intervals are descriptive across multiple outcomes, especially the stratum of five extreme-count images. Normalization statistics include padded features and the evaluator preserves target masks. Measured resource and runtime differences are descriptive.

[All metrics](validation.csv) · [Paired intervals](paired_bootstrap.csv) · [Empty scenes](empty_predictions.csv) · [Extreme counts](extreme_errors.csv) · [Timing and memory](resources.csv) · [Training trajectory](mass_trajectory.csv)

[Training evidence](training.md) · [Diagnosis](diagnosis.md) · [LC-035A correction](lc035a_archival_correction.md)
