# LC-047A · READY_FOR_REVIEW

Seed 42 development screens. All four endpoints sealed before scoring.

| Cohort | Arm | Source | MAE | RMSE | GAME3 | NAE | Bias | Empty |
|---|---|---|---:|---:|---:|---:|---:|---:|
| NWPU | BJ | historical | 107.88443 | 552.74113 | 135.60596 | 0.24990 | -97.96393 | 3.9634 |
| NWPU | BD | historical | 249.51115 | 865.30997 | 280.30350 | 0.53830 | -233.36536 | 1.7326 |
| NWPU | BD-R | historical | 114.65844 | 545.87135 | 184.53232 | 0.29263 | -47.36034 | 35.4566 |
| NWPU | BJ-R | historical | 77.74684 | 443.29940 | 108.08443 | 0.21565 | -49.55676 | 12.4775 |
| NWPU | UJ | historical | 98.38324 | 533.68705 | 125.04311 | 0.23512 | -87.51090 | 4.3939 |
| NWPU | BJ-L | historical | 77.88531 | 459.02930 | 110.61932 | 0.19870 | -44.39901 | 11.1313 |
| NWPU | BJ-I | historical | 104.17328 | 556.40050 | 129.50573 | 0.24913 | -94.56619 | 4.0721 |
| NWPU | BJ-LH | historical | 86.90105 | 452.33508 | 123.14778 | 0.21159 | -52.92494 | 8.8777 |
| NWPU | UD | historical | 332.47766 | 958.35978 | 352.73408 | 0.76482 | -328.92012 | 2.2343 |
| NWPU | BJ-LS | historical | 84.71036 | 539.91769 | 118.04510 | 0.19969 | -56.93511 | 8.2250 |
| NWPU | BJ-P | new | 100.03553 | 481.09225 | 128.58669 | 0.22698 | -85.89845 | 8.4785 |
| NWPU | UJ-P | new | 85.85895 | 449.08449 | 116.43958 | 0.20841 | -66.75732 | 12.0782 |
| SHB | BJ | historical | 12.51160 | 24.14476 | 37.07243 | 0.08902 | -8.64828 | N/A |
| SHB | UJ | historical | 14.39953 | 28.18296 | 39.23941 | 0.09857 | -11.17489 | N/A |
| SHB | BD | historical | 9.94621 | 18.12800 | 32.59906 | 0.08127 | -2.47055 | N/A |
| SHB | UD | historical | 10.02836 | 18.60816 | 32.70128 | 0.08282 | -2.57317 | N/A |
| SHB | BJ-P | historical | 10.53378 | 20.42671 | 33.14917 | 0.07849 | -5.68204 | N/A |
| SHB | BJ-L | historical | 13.87791 | 26.66399 | 35.60185 | 0.09234 | -11.13110 | N/A |
| SHB | UJ-P | historical | 11.42257 | 22.25901 | 34.09096 | 0.08371 | -7.25728 | N/A |
| SHB | BJ-R | new | 17.88825 | 34.12335 | 37.18955 | 0.10657 | -15.76770 | N/A |
| SHA | BJ | historical | 73.46751 | 123.27904 | 127.14623 | 0.19266 | -18.97664 | N/A |
| SHA | UJ | historical | 74.44920 | 120.57523 | 126.27265 | 0.19675 | -18.24859 | N/A |
| SHA | BD | historical | 79.59525 | 127.67087 | 135.53021 | 0.21287 | +2.69894 | N/A |
| SHA | UD | historical | 78.87478 | 128.25984 | 134.48799 | 0.20590 | -6.37582 | N/A |
| SHA | BJ-P | historical | 72.77353 | 119.47843 | 124.99173 | 0.19425 | -15.07331 | N/A |
| SHA | BJ-L | historical | 73.27831 | 119.68368 | 128.31575 | 0.20323 | -9.95750 | N/A |
| SHA | UJ-P | historical | 73.55567 | 115.84382 | 124.10933 | 0.19398 | -11.09607 | N/A |
| SHA | BJ-R | new | 72.62128 | 118.86764 | 127.74469 | 0.20202 | -8.59301 | N/A |

## Frozen decisions

- NWPU sharing BJ-P all mae 100.035527 (required < 85.858954) · FAIL
- NWPU sharing BJ-P all rmse 481.092248 (required <= 449.084489) · FAIL
- NWPU sharing BJ-P all game3 128.586687 (required <= 116.439582) · FAIL
- NWPU practical BJ-P all mae 100.035527 (required < 107.884426) · PASS
- NWPU practical BJ-P 495 mae 64.822485 (required <= 69.932093) · PASS
- NWPU practical BJ-P >500 mae 403.589441 (required <= 429.912163) · PASS
- NWPU practical BJ-P all rmse 481.092248 (required <= 552.741133) · PASS
- NWPU practical BJ-P all game3 128.586687 (required <= 135.605960) · PASS
- NWPU practical BJ-P all abs_bias 85.898451 (required < 97.963932) · PASS
- NWPU practical BJ-P all zero_mean_pred 8.478474 (required <= 4.359698) · FAIL
- SHB transfer BJ-R all mae 17.888249 (required < 12.511605) · FAIL
- SHB transfer BJ-R high mae 42.098886 (required < 26.545394) · FAIL
- SHB transfer BJ-R all rmse 34.123346 (required <= 24.144764) · FAIL
- SHB transfer BJ-R all game3 37.189546 (required <= 37.072431) · FAIL
- SHB transfer BJ-R low mae 3.169248 (required <= 3.646275) · PASS
- SHB transfer BJ-R mid mae 8.075641 (required <= 8.249694) · PASS
- SHB strict BJ-R all mae 17.888249 (required < 12.511605) · FAIL
- SHA transfer BJ-R all mae 72.621278 (required <= 74.202188) · PASS
- SHA transfer BJ-R all rmse 118.867635 (required <= 126.977409) · PASS
- SHA transfer BJ-R all game3 127.744694 (required <= 130.960612) · PASS
- SHA strict BJ-R all mae 72.621278 (required < 73.467512) · PASS
- NWPU aspiration BJ-P all mae 100.035527 (required < 80.000000) · FAIL
- SHA aspiration BJ-R all mae 72.621278 (required < 70.000000) · FAIL
- SHB aspiration BJ-R all mae 17.888249 (required < 10.000000) · FAIL
- NWPU aspiration BJ-P all zero_mean_pred 8.478474 (required <= 4.359698) · FAIL

## Conditional differences · nominal 95% paired intervals

- NWPU BJ - UJ · +9.5012 [+5.7971, +13.7307]
- NWPU BJ-P - UJ-P · +14.1766 [+7.9925, +21.1125]
- NWPU UJ-P - UJ · -12.5243 [-21.6883, -5.6063]
- NWPU BJ-P - BJ · -7.8489 [-16.9330, -1.3003]
- NWPU interaction · +4.6754 [+0.6547, +9.2514]
- NWPU BJ-P - BD · -149.4756 [-192.2210, -113.9089]
- NWPU BJ-P - BD-R · -14.6229 [-26.2451, -3.6732]
- NWPU BJ-P - BJ-R · +22.2887 [+14.0233, +32.5053]
- NWPU BJ-P - UJ · +1.6523 [-7.5171, +9.4466]
- NWPU BJ-P - BJ-L · +22.1502 [+13.2588, +32.8426]
- NWPU BJ-P - BJ-I · -4.1377 [-14.9923, +4.5173]
- NWPU BJ-P - BJ-LH · +13.1345 [+6.3661, +21.2800]
- NWPU BJ-P - UD · -232.4421 [-282.0009, -189.8474]
- NWPU BJ-P - BJ-LS · +15.3252 [+2.6975, +26.1313]
- NWPU UJ-P - BJ · -22.0255 [-33.4737, -13.1414]
- NWPU UJ-P - BD · -163.6522 [-210.0009, -123.8518]
- NWPU UJ-P - BD-R · -28.7995 [-42.4824, -16.6962]
- NWPU UJ-P - BJ-R · +8.1121 [+2.1877, +16.4201]
- NWPU UJ-P - BJ-L · +7.9736 [+1.1167, +17.1167]
- NWPU UJ-P - BJ-I · -18.3143 [-30.4896, -8.9926]
- NWPU UJ-P - BJ-LH · -1.0421 [-6.9627, +5.6765]
- NWPU UJ-P - UD · -246.6187 [-299.9508, -200.5376]
- NWPU UJ-P - BJ-LS · +1.1486 [-11.4501, +9.9785]
- SHB BJ-R - BJ · +5.3766 [+4.2175, +6.6124]
- SHB BJ-R - UJ · +3.4887 [+2.6812, +4.2529]
- SHB BJ-R - BD · +7.9420 [+5.9615, +10.0344]
- SHB BJ-R - UD · +7.8599 [+5.9608, +9.8765]
- SHB BJ-R - BJ-P · +7.3545 [+5.7182, +9.0471]
- SHB BJ-R - BJ-L · +4.0103 [+3.1712, +4.8768]
- SHB BJ-R - UJ-P · +6.4657 [+5.0829, +7.8854]
- SHA BJ-R - BJ · -0.8462 [-3.6101, +1.9240]
- SHA BJ-R - UJ · -1.8279 [-5.8897, +2.7437]
- SHA BJ-R - BD · -6.9740 [-13.3196, -0.7564]
- SHA BJ-R - UD · -6.2535 [-13.0590, +0.1014]
- SHA BJ-R - BJ-P · -0.1522 [-2.1169, +1.7245]
- SHA BJ-R - BJ-L · -0.6570 [-2.0466, +0.5765]
- SHA BJ-R - UJ-P · -0.9344 [-4.8324, +3.5389]

NWPU public validation includes 35 empty images. The historical BJ-R and BJ-L both exceed the empty limit. ShanghaiTech official tests contain no empty images. No background safety inference is available there.
BJ-R minus BJ-L on ShanghaiTech isolates adding the prior under log supervision. BJ-I is absent there. Single-seed resampling on reused images cannot establish shared synergy or a universal winner.
Shared deployment uses 1,637,505 parameters versus 2,969,793 independent, saving 44.86131%. Both use 40,364,195,840 nominal FLOPs. Measured sweep times are in resources.csv.

[Matrix](candidate_matrix.csv) · [Subgroups](strata.csv) · [Intervals](paired_bootstrap.csv) · [Training](training.md)
