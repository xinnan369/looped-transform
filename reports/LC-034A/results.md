# LC-034A · READY_FOR_REVIEW

Practical recovery criteria met: **no**.
Combined training and public-validation time 7392.3 s.

| Criterion | Value | Limit | Pass |
| --- | ---: | ---: | --- |
| e40_mass_ratio | 0.7109 | >= 0.6000 | True |
| e80_mass_ratio | 0.8476 | >= 0.8000 | True |
| empty_mean | 28.3455 | <= 10.0000 | False |
| mae | 120.1503 | <= 114.6584 | False |
| rmse | 568.8801 | <= 545.8713 | False |
| positive_mae | 127.0603 | <= 126.6509 | False |

| Arm | MAE | RMSE | GAME(3) | Empty mean | Positive MAE | >5000 MAE | >5000 SSE share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BD-RB | 120.1503 | 568.8801 | 179.2483 | 28.3455 | 127.0603 | 4548.0451 | 0.9223 |
| BD-R | 114.6584 | 545.8713 | 184.5323 | 35.4566 | 120.6199 | 4239.5148 | 0.9171 |
| BD | 249.5111 | 865.3100 | 280.3035 | 1.7326 | 268.1611 | 7157.7437 | 0.8160 |
| BJ | 107.8844 | 552.7411 | 135.6060 | 3.9634 | 115.7064 | 3865.1654 | 0.9237 |
| UJ | 98.3832 | 533.6870 | 125.0431 | 4.3939 | 105.4577 | 3692.6272 | 0.9352 |

The test is one seed on the previously observed public development cohort. The square-root residual was fixed before training.

[All validation metrics](validation.csv) · [Empty scene summary](empty_summary.csv) · [35 empty predictions](empty_images.csv) · [Paired intervals](paired_bootstrap.csv)

[Training mass and overshoot](mass_trajectory.csv) · [Per-epoch crop telemetry](training/recovery_epochs.csv)

[Training](training.md) · [CPU diagnosis](diagnosis.md) · [Inference](inference/)
