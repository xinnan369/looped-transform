# LC-050A · READY_FOR_REVIEW

Seed 42 on previously observed ShanghaiTech test sets. Both E80 endpoints sealed before scoring.

| Dataset | Arm | MAE | RMSE | GAME3 | NAE | Bias |
|---|---|---:|---:|---:|---:|---:|
| SHB | BJ-P | 10.53378 | 20.42671 | 33.14917 | 0.07849 | -5.68204 |
| SHB | BJ | 12.51160 | 24.14476 | 37.07243 | 0.08902 | -8.64828 |
| SHB | UJ-P | 11.42257 | 22.25901 | 34.09096 | 0.08371 | -7.25728 |
| SHB | BD | 9.94621 | 18.12800 | 32.59906 | 0.08127 | -2.47055 |
| SHB | UD | 10.02836 | 18.60816 | 32.70128 | 0.08282 | -2.57317 |
| SHB | BJ-R | 17.88825 | 34.12335 | 37.18955 | 0.10657 | -15.76770 |
| SHB | BJ-L | 13.87791 | 26.66399 | 35.60185 | 0.09234 | -11.13110 |
| SHB | UJ | 14.39953 | 28.18296 | 39.23941 | 0.09857 | -11.17489 |
| SHB | BJ-P-B | 10.34473 | 19.33025 | 32.55027 | 0.07901 | -5.99657 |
| SHB | BJ-P-W | 9.89255 | 19.70440 | 32.01691 | 0.07461 | -5.02834 |
| SHB | BJ-P-BW | 9.97731 | 18.74289 | 31.20249 | 0.07500 | -5.75301 |
| SHB | BJ-P-L3 | 12.54938 | 23.84857 | 33.98838 | 0.08755 | -9.32806 |
| SHA | BJ-P | 72.77353 | 119.47843 | 124.99173 | 0.19425 | -15.07331 |
| SHA | BJ | 73.46751 | 123.27904 | 127.14623 | 0.19266 | -18.97664 |
| SHA | UJ-P | 73.55567 | 115.84382 | 124.10933 | 0.19398 | -11.09607 |
| SHA | BD | 79.59525 | 127.67087 | 135.53021 | 0.21287 | +2.69894 |
| SHA | UD | 78.87478 | 128.25984 | 134.48799 | 0.20590 | -6.37582 |
| SHA | BJ-R | 72.62128 | 118.86764 | 127.74469 | 0.20202 | -8.59301 |
| SHA | BJ-L | 73.27831 | 119.68368 | 128.31575 | 0.20323 | -9.95750 |
| SHA | UJ | 74.44920 | 120.57523 | 126.27265 | 0.19675 | -18.24859 |
| SHA | BJ-P-B | 71.23846 | 116.32514 | 122.94273 | 0.18740 | -14.91059 |
| SHA | BJ-P-W | 73.56462 | 116.65703 | 124.91122 | 0.19086 | -13.44099 |
| SHA | BJ-P-BW | 71.91203 | 114.16483 | 123.17306 | 0.18717 | -12.52928 |
| SHA | BJ-P-L3 | 69.90150 | 115.00884 | 122.46083 | 0.18185 | -5.75572 |

## Screen and separate aspirations

- SHB BJ-P-L3 vs P · FAIL mae, rmse, game3. High MAE 26.11378. Separate MAE < 10 aspiration met · False.
- SHA BJ-P-L3 vs P · PASS. High MAE 119.27381. Separate MAE < 70 aspiration met · True.

SHB historical BJ-P high MAE 21.22257. BD overall MAE 9.94621. UJ-P MAE 11.42257 on SHB and 73.55567 on SHA.

## Paired differences and nominal 95% intervals

- SHB L3 - BJ-P mae · +2.01560 [+1.17023, +2.84356]
- SHB L3 - BJ-P rmse · +3.42185 [+1.70157, +5.15025]
- SHB L3 - BJ-P game3 · +0.83922 [+0.24448, +1.46422]
- SHB L3 - BJ-P-B mae · +2.20465 [+1.32282, +3.02954]
- SHB L3 - BJ-P-B rmse · +4.51832 [+2.76927, +6.24047]
- SHB L3 - BJ-P-B game3 · +1.43811 [+0.78298, +2.10845]
- SHB L3 - BJ-P-W mae · +2.65683 [+1.85460, +3.44865]
- SHB L3 - BJ-P-W rmse · +4.14417 [+2.59987, +5.84203]
- SHB L3 - BJ-P-W game3 · +1.97147 [+1.31451, +2.61360]
- SHB L3 - BJ-P-BW mae · +2.57208 [+1.75797, +3.41853]
- SHB L3 - BJ-P-BW rmse · +5.10567 [+3.56284, +6.55960]
- SHB L3 - BJ-P-BW game3 · +2.78589 [+2.12462, +3.47806]
- SHB L3 - BD mae · +2.60317 [+1.50587, +3.71958]
- SHB L3 - BD rmse · +5.72057 [+3.51372, +7.95936]
- SHB L3 - BD game3 · +1.38932 [+0.58188, +2.25786]
- SHB L3 - UJ-P mae · +1.12681 [+0.43808, +1.77866]
- SHB L3 - UJ-P rmse · +1.58956 [+0.36780, +2.79643]
- SHB L3 - UJ-P game3 · -0.10257 [-0.63754, +0.43022]
- SHA L3 - BJ-P mae · -2.87203 [-8.88035, +2.41928]
- SHA L3 - BJ-P rmse · -4.46959 [-17.23043, +8.05106]
- SHA L3 - BJ-P game3 · -2.53090 [-7.09439, +1.51504]
- SHA L3 - BJ-P-B mae · -1.33696 [-6.82892, +3.78318]
- SHA L3 - BJ-P-B rmse · -1.31630 [-13.61030, +11.26359]
- SHA L3 - BJ-P-B game3 · -0.48190 [-4.64166, +3.53982]
- SHA L3 - BJ-P-W mae · -3.66312 [-9.63874, +1.82523]
- SHA L3 - BJ-P-W rmse · -1.64820 [-13.14135, +9.25705]
- SHA L3 - BJ-P-W game3 · -2.45039 [-6.74220, +1.37927]
- SHA L3 - BJ-P-BW mae · -2.01053 [-7.46135, +3.42127]
- SHA L3 - BJ-P-BW rmse · +0.84401 [-9.83851, +12.32672]
- SHA L3 - BJ-P-BW game3 · -0.71223 [-4.54736, +3.05836]
- SHA L3 - BD mae · -9.69375 [-17.04616, -2.46554]
- SHA L3 - BD rmse · -12.66203 [-31.58080, +5.24706]
- SHA L3 - BD game3 · -13.06938 [-18.56977, -8.11388]
- SHA L3 - UJ-P mae · -3.65417 [-9.38345, +1.75591]
- SHA L3 - UJ-P rmse · -0.83499 [-12.12042, +8.95974]
- SHA L3 - UJ-P game3 · -1.64850 [-5.95327, +2.24740]

## Capacity and measured cost

- SHB BJ-P-L3 · 81.26 ms/image, 245366784 peak reserved bytes.
- SHA BJ-P-L3 · 61.25 ms/image, 245366784 peak reserved bytes.
- SHB BJ-P · 74.89 ms/image, 234881024 peak reserved bytes.
- SHA BJ-P · 52.39 ms/image, 236978176 peak reserved bytes.
- BJ-P-L3 · 3,761,793 parameters (+2,124,288), 33,082,884,096 FLOPs (-7,281,311,744), 1024 vs 4096 tokens at 512. Strict componentwise wins 2/6 against a composite reference. Passed all six numerical gates · False.

Pretrained Layer3 and stride16 attention changed together. Their individual effects remain unknown. Intervals condition on one training seed. No independent confirmation or empty-scene claim. No matched expanded unshared control was trained, so changes cannot be attributed to sharing alone. No deployment change or automatic follow-up.

[Gates](gates.csv) · [Training](training.md) · [Paired intervals](paired_bootstrap.csv) · [Protocol](protocol.md)
