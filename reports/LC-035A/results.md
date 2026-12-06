# LC-035A · READY_FOR_REVIEW

Practical recovery criteria met: **no**.
Combined training and public-validation time 7926.7 s.

| Criterion | Value | Limit | Pass |
| --- | ---: | ---: | --- |
| e40_mass_ratio | 0.5681 | >= 0.6000 | False |
| e80_mass_ratio | 0.6769 | >= 0.8000 | False |
| empty_mean | 27.9530 | < 35.4566 | True |
| mae | 152.9859 | < 114.6584 | False |
| rmse | 713.3646 | < 545.8713 | False |
| positive_mae | 162.3970 | <= 120.6199 | False |

| Arm | MAE | RMSE | GAME(3) | Empty mean | Positive MAE | >5000 MAE | >5000 SSE share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BD-RC64 | 152.9859 | 713.3646 | 230.1104 | 27.9530 | 162.3970 | 6197.7744 | 0.9038 |
| BD-R | 114.6584 | 545.8713 | 184.5323 | 35.4566 | 120.6199 | 4239.5148 | 0.9171 |
| BD | 249.5111 | 865.3100 | 280.3035 | 1.7326 | 268.1611 | 7157.7437 | 0.8160 |
| BJ | 107.8844 | 552.7411 | 135.6060 | 3.9634 | 115.7064 | 3865.1654 | 0.9237 |
| UJ | 98.3832 | 533.6870 | 125.0431 | 4.3939 | 105.4577 | 3692.6272 | 0.9352 |
| BD-RB | 120.1503 | 568.8801 | 179.2483 | 28.3455 | 127.0603 | 4548.0451 | 0.9223 |

Stretch criteria were separate from the practical gate.

| Stretch criterion | Value | Limit | Pass |
| --- | ---: | ---: | --- |
| mae | 152.9859 | <= 107.8844 | False |
| empty_mean | 27.9530 | <= 10.0000 | False |
| dense_mae | 6197.7744 | < 4239.5148 | False |

[Observed resources](resources.csv) compare live training and validation with archived BD-R. Timing comparisons are descriptive. [Nominal operator accounting](architecture.json) uses two FLOPs per MAC.

The test is one seed on the previously observed public development cohort. The experiment cannot distinguish multi-scale receptive fields from added capacity without an equal-parameter single-scale control.

[All validation metrics](validation.csv) · [Empty scene summary](empty_summary.csv) · [35 empty predictions](empty_images.csv) · [Paired intervals](paired_bootstrap.csv)

[Training mass and overshoot](mass_trajectory.csv) · [Per-epoch crop telemetry](training/recovery_epochs.csv)

[Training](training.md) · [CPU diagnosis](diagnosis.md) · [Inference](inference/)
