# LC-045A · Log-count transfer

**Technical execution · READY_FOR_REVIEW**

Both E80 endpoints were sealed before any evaluation. The 498 images are previously observed development cohorts.

| Dataset | Arm | MAE | RMSE | Bias | NAE | GAME(3) |
|---|---|---:|---:|---:|---:|---:|
| SHB | BJ-L | 13.87791 | 26.66399 | -11.13110 | 0.09234 | 35.60185 |
| SHB | BJ | 12.51160 | 24.14476 | -8.64828 | 0.08902 | 37.07243 |
| SHB | BJ-P | 10.53378 | 20.42671 | -5.68204 | 0.07849 | 33.14917 |
| SHB | BD | 9.94621 | 18.12800 | -2.47055 | 0.08127 | 32.59906 |
| SHB | UJ | 14.39953 | 28.18296 | -11.17489 | 0.09857 | 39.23941 |
| SHB | UD | 10.02836 | 18.60816 | -2.57317 | 0.08282 | 32.70128 |
| SHA | BJ-L | 73.27831 | 119.68368 | -9.95750 | 0.20323 | 128.31575 |
| SHA | BJ | 73.46751 | 123.27904 | -18.97664 | 0.19266 | 127.14623 |
| SHA | BJ-P | 72.77353 | 119.47843 | -15.07331 | 0.19425 | 124.99173 |
| SHA | BD | 79.59525 | 127.67087 | +2.69894 | 0.21287 | 135.53021 |
| SHA | UJ | 74.44920 | 120.57523 | -18.24859 | 0.19675 | 126.27265 |
| SHA | UD | 78.87478 | 128.25984 | -6.37582 | 0.20590 | 134.48799 |

## Practical screen · FAIL

- SHB all mae 13.877915 (required < 12.511605) · FAIL
- SHB high mae 30.290732 (required < 26.545394) · FAIL
- SHB all rmse 26.663986 (required <= 24.144764) · FAIL
- SHB all game3 35.601850 (required <= 37.072431) · PASS
- SHB low mae 3.170070 (required <= 3.646275) · PASS
- SHB mid mae 8.036415 (required <= 8.249694) · PASS
- SHA all mae 73.278310 (required <= 74.202188) · PASS
- SHA all rmse 119.683682 (required <= 126.977409) · PASS
- SHA all game3 128.315752 (required <= 130.960612) · PASS

## Secondary comparisons

- SHB all BJ-L minus BJ. ΔMAE +1.36631, Δbias -2.48283, ΔRMSE +2.51922.
- SHB high BJ-L minus BJ. ΔMAE +3.74534, Δbias -5.32479, ΔRMSE +4.43902.
- SHA all BJ-L minus BJ. ΔMAE -0.18920, Δbias +9.01914, ΔRMSE -3.59536.
- SHB below 11 and below 10 respectively · False, False.
- SHB at or below BD overall and high respectively · False, False.
- SHA improved over BJ · True. Below 70 · False.

Historical high uses cleaned heads per megapixel. Only three SHB images exceed 500 people. Nominal paired image intervals are conditional on seed 42. A total gradient norm cannot establish task conflict.

[Strata](strata.csv) · [Paired intervals](paired_bootstrap.csv) · [Training](training.md) · [Protocol](protocol.md)

## Transfer by domain

- SHB · Strict MAE improvement over BJ False. Domain gates passed False. ΔNAE versus BJ +0.003319, Δabsolute bias +2.48283. Against BJ-P, ΔMAE +3.34414, ΔRMSE +6.23727, ΔGAME3 +2.45268, ΔNAE +0.013844, Δbias -5.44907. Empty scenes 0.
  Defer fusion. Prioritize a matched U-Aux comparison and additional seeds for review.
- SHA · Strict MAE improvement over BJ True. Domain gates passed True. ΔNAE versus BJ +0.010562, Δabsolute bias -9.01914. Against BJ-P, ΔMAE +0.50479, ΔRMSE +0.20525, ΔGAME3 +3.32402, ΔNAE +0.008976, Δbias +5.11581. Empty scenes 0.
  Review paired intervals and tradeoffs before any separately registered P+L factorial.

SHB high contributes +1.268200 to the overall MAE change versus BJ.
Empty-image metrics are unavailable where no zero-count images exist. Empty crops cannot establish background safety. NWPU background errors remain a limitation. No architecture advantage or independent confirmation is claimed. Stop for review without fusion or model replacement.
