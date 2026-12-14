# LC-048A · READY_FOR_REVIEW

Seed 42 on previously observed ShanghaiTech test sets. All four E80 endpoints sealed before scoring.

| Dataset | Arm | MAE | RMSE | GAME3 | NAE | Bias |
|---|---|---:|---:|---:|---:|---:|
| SHB | BJ-P | 10.53378 | 20.42671 | 33.14917 | 0.07849 | -5.68204 |
| SHB | BJ | 12.51160 | 24.14476 | 37.07243 | 0.08902 | -8.64828 |
| SHB | UJ-P | 11.42257 | 22.25901 | 34.09096 | 0.08371 | -7.25728 |
| SHB | BD | 9.94621 | 18.12800 | 32.59906 | 0.08127 | -2.47055 |
| SHB | UD | 10.02836 | 18.60816 | 32.70128 | 0.08282 | -2.57317 |
| SHB | BJ-R | 17.88825 | 34.12335 | 37.18955 | 0.10657 | -15.76770 |
| SHB | BJ-L | 13.87791 | 26.66399 | 35.60185 | 0.09234 | -11.13110 |
| SHB | BJ-P-B | 10.34473 | 19.33025 | 32.55027 | 0.07901 | -5.99657 |
| SHB | BJ-P-W | 9.89255 | 19.70440 | 32.01691 | 0.07461 | -5.02834 |
| SHA | BJ-P | 72.77353 | 119.47843 | 124.99173 | 0.19425 | -15.07331 |
| SHA | BJ | 73.46751 | 123.27904 | 127.14623 | 0.19266 | -18.97664 |
| SHA | UJ-P | 73.55567 | 115.84382 | 124.10933 | 0.19398 | -11.09607 |
| SHA | BD | 79.59525 | 127.67087 | 135.53021 | 0.21287 | +2.69894 |
| SHA | UD | 78.87478 | 128.25984 | 134.48799 | 0.20590 | -6.37582 |
| SHA | BJ-R | 72.62128 | 118.86764 | 127.74469 | 0.20202 | -8.59301 |
| SHA | BJ-L | 73.27831 | 119.68368 | 128.31575 | 0.20323 | -9.95750 |
| SHA | BJ-P-B | 71.23846 | 116.32514 | 122.94273 | 0.18740 | -14.91059 |
| SHA | BJ-P-W | 73.56462 | 116.65703 | 124.91122 | 0.19086 | -13.44099 |

## Screen and separate aspirations

- SHB BJ-P-B · PASS. High MAE 20.24112. Separate MAE < 10 aspiration met · False.
- SHB BJ-P-W · PASS. High MAE 19.65150. Separate MAE < 10 aspiration met · True.
- SHA BJ-P-B · PASS. High MAE 123.01478. Separate MAE < 70 aspiration met · False.
- SHA BJ-P-W · FAIL mae. High MAE 126.19898. Separate MAE < 70 aspiration met · False.

SHB historical BJ-P high MAE 21.22257. BD overall MAE 9.94621. UJ-P MAE 11.42257 on SHB and 73.55567 on SHA.

## Paired differences and nominal 95% intervals

- SHB B - BJ-P mae · -0.18905 [-0.61825, +0.23381]
- SHB B - BJ-P rmse · -1.09646 [-1.85719, -0.23779]
- SHB B - BJ-P game3 · -0.59889 [-0.97186, -0.22499]
- SHB W - BJ-P mae · -0.64123 [-1.13378, -0.16044]
- SHB W - BJ-P rmse · -0.72232 [-1.64175, +0.06368]
- SHB W - BJ-P game3 · -1.13225 [-1.55532, -0.69386]
- SHB B - W mae · +0.45218 [-0.07083, +0.97715]
- SHB B - W rmse · -0.37415 [-1.51606, +1.02558]
- SHB B - W game3 · +0.53336 [+0.05011, +1.00712]
- SHA B - BJ-P mae · -1.53507 [-3.14706, -0.08397]
- SHA B - BJ-P rmse · -3.15329 [-5.86253, -0.78595]
- SHA B - BJ-P game3 · -2.04901 [-3.22522, -0.94228]
- SHA W - BJ-P mae · +0.79109 [-3.24847, +4.54066]
- SHA W - BJ-P rmse · -2.82140 [-12.29749, +6.00219]
- SHA W - BJ-P game3 · -0.08051 [-3.12552, +2.81305]
- SHA B - W mae · -2.32616 [-5.91559, +1.48125]
- SHA B - W rmse · -0.33189 [-8.74445, +8.68861]
- SHA B - W game3 · -1.96849 [-4.66194, +0.97673]

## Capacity and measured cost

- SHB BJ-P-B · 73.50 ms/image, 239075328 peak reserved bytes.
- SHA BJ-P-B · 52.48 ms/image, 239075328 peak reserved bytes.
- SHB BJ-P-W · 71.34 ms/image, 245366784 peak reserved bytes.
- SHA BJ-P-W · 50.98 ms/image, 245366784 peak reserved bytes.
- SHB BJ-P · 74.89 ms/image, 234881024 peak reserved bytes.
- SHA BJ-P · 52.39 ms/image, 236978176 peak reserved bytes.
- BJ-P-B adds 590,848 parameters and 4,831,838,208 nominal FLOPs. Passed all six numerical gates · True.
- BJ-P-W adds 480,000 parameters and 15,428,296,704 nominal FLOPs. Passed all six numerical gates · False.

Consider only meaningful gains across both datasets without RMSE or GAME3 regressions for further review. Intervals condition on one training seed. Neither test cohort contains empty scenes. No matched expanded unshared control was trained, so changes cannot be attributed to sharing alone. No deployment change or automatic follow-up.

[Gates](gates.csv) · [Training](training.md) · [Paired intervals](paired_bootstrap.csv) · [Protocol](protocol.md)
