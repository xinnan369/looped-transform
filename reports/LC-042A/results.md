# LC-042A · READY_FOR_REVIEW

Seed 42 on 500 previously observed NWPU development images. No hidden evaluation or selection.

| Arm | MAE | RMSE | Bias | GAME3 | Empty mean | Positive MAE |
|---|---:|---:|---:|---:|---:|---:|
| BJ | 107.88443 | 552.74113 | -97.96393 | 135.60596 | 3.96336 | 115.70644 |
| BD | 249.51115 | 865.30997 | -233.36536 | 280.30350 | 1.73264 | 268.16114 |
| BD-R | 114.65844 | 545.87135 | -47.36034 | 184.53232 | 35.45664 | 120.61986 |
| BJ-R | 77.74684 | 443.29940 | -49.55676 | 108.08443 | 12.47752 | 82.65958 |
| UJ | 98.38324 | 533.68705 | -87.51090 | 125.04311 | 4.39385 | 105.45771 |
| BJ-I | 104.17328 | 556.40050 | -94.56619 | 129.50573 | 4.07208 | 111.70777 |
| BJ-L | 77.88531 | 459.02930 | -44.39901 | 110.61932 | 11.13134 | 82.90980 |

## Prespecified screens

### BJ-I

E40 and E80 mass ratios were 0.539589 and 0.833531.

- gates · FAIL on rmse
- secondary · FAIL on mae, rmse, game3
- Compared with BJ, mae -3.711, rmse +3.659, bias +3.398, abs_bias -3.398, game3 -6.100, zero_mean_pred +0.109, positive_mae -3.999
- Compared with BJ-R, mae +26.426, rmse +113.101, bias -45.009, abs_bias +45.009, game3 +21.421, zero_mean_pred -8.405, positive_mae +29.048

### BJ-L

E40 and E80 mass ratios were 0.812113 and 0.935024.

- gates · FAIL on empty
- secondary · FAIL on empty, rmse, game3
- Compared with BJ, mae -29.999, rmse -93.712, bias +53.565, abs_bias -53.565, game3 -24.987, zero_mean_pred +7.168, positive_mae -32.797
- Compared with BJ-R, mae +0.138, rmse +15.730, bias +5.158, abs_bias -5.158, game3 +2.535, zero_mean_pred -1.346, positive_mae +0.250

## Factorial effects

Negative error differences favor the first arm. Signed bias is directional. Interaction is a difference of effects. Nominal paired intervals condition on one seed and do not establish a mechanism.

| Metric | Contrast | Estimate | 95% interval |
|---|---|---:|---:|
| mae | I at L=0 | -3.71115 | [-8.18900, 0.10534] |
| mae | I at L=1 | -0.13847 | [-3.32445, 2.97850] |
| mae | L at I=0 | -29.99912 | [-42.27200, -20.06563] |
| mae | L at I=1 | -26.42644 | [-38.43769, -17.39479] |
| mae | interaction | 3.57268 | [-1.83082, 9.10015] |
| rmse | I at L=0 | 3.65937 | [-32.29276, 20.74407] |
| rmse | I at L=1 | -15.72991 | [-28.45303, 3.73204] |
| rmse | L at I=0 | -93.71183 | [-138.79997, -39.65501] |
| rmse | L at I=1 | -113.10110 | [-177.69274, -44.47827] |
| rmse | interaction | -19.38927 | [-49.16142, 31.43078] |
| bias | I at L=0 | 3.39774 | [-0.88667, 8.50309] |
| bias | I at L=1 | -5.15775 | [-8.09048, -2.16118] |
| bias | L at I=0 | 53.56493 | [42.21374, 67.05701] |
| bias | L at I=1 | 45.00943 | [35.60017, 56.33376] |
| bias | interaction | -8.55550 | [-15.36272, -2.39129] |
| abs_bias | I at L=0 | -3.39774 | [-8.50309, 0.88667] |
| abs_bias | I at L=1 | 5.15775 | [2.16118, 8.09048] |
| abs_bias | L at I=0 | -53.56493 | [-67.05701, -42.21374] |
| abs_bias | L at I=1 | -45.00943 | [-56.33376, -35.60017] |
| abs_bias | interaction | 8.55550 | [2.39129, 15.36272] |
| game3 | I at L=0 | -6.10023 | [-10.37187, -2.72127] |
| game3 | I at L=1 | -2.53489 | [-5.22067, -0.20591] |
| game3 | L at I=0 | -24.98664 | [-36.61276, -16.17426] |
| game3 | L at I=1 | -21.42130 | [-32.66858, -12.79376] |
| game3 | interaction | 3.56534 | [-1.06819, 8.33245] |
| zero_mean_pred | I at L=0 | 0.10872 | [-0.97578, 0.96216] |
| zero_mean_pred | I at L=1 | 1.34619 | [-2.82470, 8.70647] |
| zero_mean_pred | L at I=0 | 7.16798 | [1.43765, 15.59755] |
| zero_mean_pred | L at I=1 | 8.40544 | [0.49478, 23.52107] |
| zero_mean_pred | interaction | 1.23747 | [-3.04345, 8.05335] |
| positive_mae | I at L=0 | -3.99867 | [-8.74517, 0.09652] |
| positive_mae | I at L=1 | -0.25022 | [-3.64156, 3.04321] |
| positive_mae | L at I=0 | -32.79664 | [-45.84667, -22.32403] |
| positive_mae | L at I=1 | -29.04819 | [-42.07721, -19.17011] |
| positive_mae | interaction | 3.74845 | [-2.05257, 9.68918] |

[All gates](gates.csv) · [Count strata and extremes](strata.csv) · [All 35 empty images](empty_images.csv) · [Paired intervals](paired_bootstrap.csv) · [Training](training.md)

Leave-one-out means are descriptive only. No final winner or change to V8, BJ-P or BJ-R status. Stop for review.
