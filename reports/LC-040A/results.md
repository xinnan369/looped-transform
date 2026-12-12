# LC-040A · Progressive point supervision

**Technical execution · READY_FOR_REVIEW**

Both E80 endpoints were sealed before any evaluation. The 498 images are previously observed development cohorts.

| Dataset | Arm | MAE | RMSE | Bias | NAE | GAME(3) |
|---|---|---:|---:|---:|---:|---:|
| SHB | BJ-P | 10.53378 | 20.42671 | -5.68204 | 0.07849 | 33.14917 |
| SHB | BJ | 12.51160 | 24.14476 | -8.64828 | 0.08902 | 37.07243 |
| SHB | BD | 9.94621 | 18.12800 | -2.47055 | 0.08127 | 32.59906 |
| SHB | UJ | 14.39953 | 28.18296 | -11.17489 | 0.09857 | 39.23941 |
| SHB | UD | 10.02836 | 18.60816 | -2.57317 | 0.08282 | 32.70128 |
| SHA | BJ-P | 72.77353 | 119.47843 | -15.07331 | 0.19425 | 124.99173 |
| SHA | BJ | 73.46751 | 123.27904 | -18.97664 | 0.19266 | 127.14623 |
| SHA | BD | 79.59525 | 127.67087 | +2.69894 | 0.21287 | 135.53021 |
| SHA | UJ | 74.44920 | 120.57523 | -18.24859 | 0.19675 | 126.27265 |
| SHA | UD | 78.87478 | 128.25984 | -6.37582 | 0.20590 | 134.48799 |

## Practical screen · PASS

- SHB all mae 10.533779 (required < 12.511605) · PASS
- SHB high mae 21.222574 (required < 26.545394) · PASS
- SHB all rmse 20.426713 (required <= 24.144764) · PASS
- SHB all game3 33.149165 (required <= 37.072431) · PASS
- SHB low mae 2.960083 (required <= 3.646275) · PASS
- SHB mid mae 7.396461 (required <= 8.249694) · PASS
- SHA all mae 72.773525 (required <= 74.202188) · PASS
- SHA all rmse 119.478430 (required <= 126.977409) · PASS
- SHA all game3 124.991732 (required <= 130.960612) · PASS

## Secondary comparisons

- SHB all BJ-P minus BJ. ΔMAE -1.97783, Δbias +2.96624, ΔRMSE -3.71805.
- SHB high BJ-P minus BJ. ΔMAE -5.32282, Δbias +7.28392, ΔRMSE -6.59445.
- SHA all BJ-P minus BJ. ΔMAE -0.69399, Δbias +3.90333, ΔRMSE -3.80061.
- SHB below 11 and below 10 respectively · True, False.
- SHB at or below BD overall and high respectively · False, False.
- SHA improved over BJ · True. Below 70 · False.

Historical high uses cleaned heads per megapixel. Only three SHB images exceed 500 people. Nominal paired image intervals are conditional on seed 42. A total gradient norm cannot establish task conflict.

[Strata](strata.csv) · [Paired intervals](paired_bootstrap.csv) · [Training](training.md) · [Protocol](protocol.md)

Propose a separately reviewed matched U-Aux schedule and three-seed confirmation.
