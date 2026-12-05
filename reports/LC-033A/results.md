# LC-033A · READY_FOR_REVIEW

Predeclared practical recovery criteria met: **yes**.
E40 mass ratio 0.7219 and E80 mass ratio 0.8637.
Combined duration 7602.5 seconds.
One previously observed development validation cohort, one training seed, no hidden-test evaluation. The prior and count loss changed jointly.

| Arm | MAE | RMSE | Bias | GAME(3) | Empty mean prediction | Highest-stratum MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BD | 249.5111 | 865.3100 | -233.3654 | 280.3035 | 1.7326 | 7157.7437 |
| BD-R | 114.6584 | 545.8713 | -47.3603 | 184.5323 | 35.4566 | 4239.5148 |
| BJ | 107.8844 | 552.7411 | -97.9639 | 135.6060 | 3.9634 | 3865.1654 |

[Validation strata](validation.csv) · [Paired intervals](paired_bootstrap.csv) · [Mass trajectory](mass_trajectory.csv)

[Training](training.md) · [Diagnosis](diagnosis.md) · [Inference files](inference/)
