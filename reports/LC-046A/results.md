# LC-046A · Matched sharing and progressive supervision

**Technical execution · READY_FOR_REVIEW**

Both E80 endpoints were sealed before any evaluation. The 498 images are previously observed development cohorts.

| Dataset | Arm | MAE | RMSE | Bias | NAE | GAME(3) |
|---|---|---:|---:|---:|---:|---:|
| SHB | UJ-P | 11.42257 | 22.25901 | -7.25728 | 0.08371 | 34.09096 |
| SHB | BJ | 12.51160 | 24.14476 | -8.64828 | 0.08902 | 37.07243 |
| SHB | UJ | 14.39953 | 28.18296 | -11.17489 | 0.09857 | 39.23941 |
| SHB | BJ-P | 10.53378 | 20.42671 | -5.68204 | 0.07849 | 33.14917 |
| SHB | BD | 9.94621 | 18.12800 | -2.47055 | 0.08127 | 32.59906 |
| SHB | UD | 10.02836 | 18.60816 | -2.57317 | 0.08282 | 32.70128 |
| SHB | BJ-L | 13.87791 | 26.66399 | -11.13110 | 0.09234 | 35.60185 |
| SHA | UJ-P | 73.55567 | 115.84382 | -11.09607 | 0.19398 | 124.10933 |
| SHA | BJ | 73.46751 | 123.27904 | -18.97664 | 0.19266 | 127.14623 |
| SHA | UJ | 74.44920 | 120.57523 | -18.24859 | 0.19675 | 126.27265 |
| SHA | BJ-P | 72.77353 | 119.47843 | -15.07331 | 0.19425 | 124.99173 |
| SHA | BD | 79.59525 | 127.67087 | +2.69894 | 0.21287 | 135.53021 |
| SHA | UD | 78.87478 | 128.25984 | -6.37582 | 0.20590 | 134.48799 |
| SHA | BJ-L | 73.27831 | 119.68368 | -9.95750 | 0.20323 | 128.31575 |

**SHB sharing screen · PASS**
BJ-P minus UJ-P · mae -0.888792, rmse -1.832296, game3 -0.941791

**SHA sharing screen · FAIL**
BJ-P minus UJ-P · mae -0.782142, rmse +3.634609, game3 +0.882405

## Interpretation

Sharing saves 1 − 1,637,505 / 2,969,793 = 44.86131% of deployment parameters. Both execute K4 and 40,364,195,840 nominal FLOPs at 512. See resources.csv for separate sweep timings.
SHB BD and UD beat BJ-P on MAE. Dual-head supervision has no universal advantage. No empty images support conclusions about zero-count behavior.
These are conditional, single-seed comparisons on reused cohorts. The interaction is descriptive. Where sharing misses a gate, retain the parameter–accuracy tradeoff for separate multi-seed review. No replacement, further search or automatic follow-up.

[Five contrasts and nominal 95% intervals](factorial_effects.csv) · [Strata](strata.csv) · [Training](training.md)
