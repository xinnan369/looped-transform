# LC-051A · READY_FOR_REVIEW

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
| SHB | BJ-P-L3S | 12.22538 | 23.61836 | 34.43277 | 0.08390 | -8.97826 |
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
| SHA | BJ-P-L3S | 69.82748 | 114.09887 | 122.57833 | 0.18455 | -4.44645 |

## Screen and separate aspirations

- SHB BJ-P-L3S primary · FAIL mae, rmse, game3. High MAE 25.47536. Separate MAE < 10 aspiration met · False.
- SHA BJ-P-L3S primary · FAIL game3. High MAE 118.23802. Separate MAE < 70 aspiration met · True.

| Screen | Dataset | Metric | Value | Criterion | Pass |
|---|---|---|---:|---:|---|
| primary | SHB | mae | 12.225384 | < 10.533779 | False |
| original_P | SHB | mae | 12.225384 | < 10.533779 | False |
| componentwise | SHB | mae | 12.225384 | < 9.892547 | False |
| recovery | SHB | mae | 12.225384 | < 12.549382 | True |
| primary | SHB | rmse | 23.618362 | <= 20.426713 | False |
| original_P | SHB | rmse | 23.618362 | <= 20.426713 | False |
| componentwise | SHB | rmse | 23.618362 | < 18.127997 | False |
| recovery | SHB | rmse | 23.618362 | <= 23.848565 | True |
| primary | SHB | game3 | 34.432774 | <= 33.149165 | False |
| original_P | SHB | game3 | 34.432774 | <= 33.149165 | False |
| componentwise | SHB | game3 | 34.432774 | < 31.202491 | False |
| recovery | SHB | game3 | 34.432774 | <= 33.988381 | False |
| recovery | SHB | high_mae | 25.475364 | < 26.113780 | True |
| primary | SHA | mae | 69.827483 | <= 69.901499 | True |
| original_P | SHA | mae | 69.827483 | < 72.773525 | True |
| componentwise | SHA | mae | 69.827483 | < 69.901499 | True |
| primary | SHA | rmse | 114.098867 | <= 115.008835 | True |
| original_P | SHA | rmse | 114.098867 | <= 119.478430 | True |
| componentwise | SHA | rmse | 114.098867 | < 114.164828 | True |
| primary | SHA | game3 | 122.578335 | <= 122.460827 | False |
| original_P | SHA | game3 | 122.578335 | <= 124.991732 | True |
| componentwise | SHA | game3 | 122.578335 | < 122.460827 | False |

## SHB high density

- BJ-P · MAE 21.222574, bias -16.162904
- BJ-P-BW · MAE 19.524882, bias -14.786209
- BJ-P-L3 · MAE 26.113780, bias -23.608109
- BJ-P-L3S · MAE 25.475364, bias -22.892825
- SHB low contribution to overall MAE change vs L3 -0.10024
- SHB mid contribution to overall MAE change vs L3 -0.00759
- SHB high contribution to overall MAE change vs L3 -0.21617
- SHA low contribution to overall MAE change vs L3 -0.41945
- SHA mid contribution to overall MAE change vs L3 +0.64707
- SHA high contribution to overall MAE change vs L3 -0.30163

## Paired differences and nominal 95% intervals

- SHB L3S - BJ-P-L3 mae · -0.32400 [-0.67168, +0.04536]
- SHB L3S - BJ-P-L3 rmse · -0.23020 [-0.88452, +0.40594]
- SHB L3S - BJ-P-L3 game3 · +0.44439 [+0.15388, +0.76209]
- SHB L3S - BJ-P mae · +1.69160 [+0.88378, +2.49647]
- SHB L3S - BJ-P rmse · +3.19165 [+1.52080, +4.88210]
- SHB L3S - BJ-P game3 · +1.28361 [+0.69358, +1.93810]
- SHB L3S - BJ-P-B mae · +1.88066 [+1.02820, +2.71849]
- SHB L3S - BJ-P-B rmse · +4.28811 [+2.41649, +6.12637]
- SHB L3S - BJ-P-B game3 · +1.88250 [+1.23927, +2.55625]
- SHB L3S - BJ-P-W mae · +2.33284 [+1.56931, +3.09939]
- SHB L3S - BJ-P-W rmse · +3.91397 [+2.59464, +5.38601]
- SHB L3S - BJ-P-W game3 · +2.41586 [+1.78546, +3.05473]
- SHB L3S - BJ-P-BW mae · +2.24808 [+1.43335, +3.06677]
- SHB L3S - BJ-P-BW rmse · +4.87547 [+3.22702, +6.42258]
- SHB L3S - BJ-P-BW game3 · +3.23028 [+2.58695, +3.90723]
- SHB L3S - BD mae · +2.27918 [+1.20774, +3.38575]
- SHB L3S - BD rmse · +5.49037 [+3.16151, +7.80436]
- SHB L3S - BD game3 · +1.83371 [+0.99044, +2.75732]
- SHB L3S - UJ-P mae · +0.80281 [+0.19000, +1.43396]
- SHB L3S - UJ-P rmse · +1.35935 [+0.08101, +2.64174]
- SHB L3S - UJ-P game3 · +0.34182 [-0.23882, +0.92056]
- SHB L3S - BJ mae · -0.28622 [-0.90821, +0.37357]
- SHB L3S - BJ rmse · -0.52640 [-1.76676, +0.64955]
- SHB L3S - BJ game3 · -2.63966 [-3.18454, -2.07976]
- SHB L3S - UJ mae · -2.17415 [-3.01957, -1.33632]
- SHB L3S - UJ rmse · -4.56459 [-6.04132, -3.13858]
- SHB L3S - UJ game3 · -4.80664 [-5.52768, -4.08531]
- SHB L3S - UD mae · +2.19702 [+1.17170, +3.24153]
- SHB L3S - UD rmse · +5.01020 [+2.87560, +7.03938]
- SHB L3S - UD game3 · +1.73149 [+0.97291, +2.57507]
- SHB L3S - BJ-R mae · -5.66286 [-6.98884, -4.35633]
- SHB L3S - BJ-R rmse · -10.50498 [-12.67831, -8.37946]
- SHB L3S - BJ-R game3 · -2.75677 [-3.85697, -1.74493]
- SHB L3S - BJ-L mae · -1.65253 [-2.39697, -0.91324]
- SHB L3S - BJ-L rmse · -3.04562 [-4.52985, -1.75479]
- SHB L3S - BJ-L game3 · -1.16908 [-1.78927, -0.56760]
- SHA L3S - BJ-P-L3 mae · -0.07402 [-2.19825, +2.25610]
- SHA L3S - BJ-P-L3 rmse · -0.90997 [-4.93874, +3.46139]
- SHA L3S - BJ-P-L3 game3 · +0.11751 [-1.44830, +1.85730]
- SHA L3S - BJ-P mae · -2.94604 [-8.90702, +2.63272]
- SHA L3S - BJ-P rmse · -5.37956 [-17.13451, +5.39253]
- SHA L3S - BJ-P game3 · -2.41340 [-6.73116, +1.50599]
- SHA L3S - BJ-P-B mae · -1.41098 [-6.92372, +3.64347]
- SHA L3S - BJ-P-B rmse · -2.22627 [-13.93513, +8.62190]
- SHA L3S - BJ-P-B game3 · -0.36439 [-4.43888, +3.44696]
- SHA L3S - BJ-P-W mae · -3.73713 [-9.79267, +1.82442]
- SHA L3S - BJ-P-W rmse · -2.55817 [-12.71799, +6.58546]
- SHA L3S - BJ-P-W game3 · -2.33289 [-6.45844, +1.47699]
- SHA L3S - BJ-P-BW mae · -2.08455 [-7.55865, +3.34076]
- SHA L3S - BJ-P-BW rmse · -0.06596 [-9.62080, +9.19984]
- SHA L3S - BJ-P-BW game3 · -0.59472 [-4.34368, +2.95327]
- SHA L3S - BD mae · -9.76777 [-17.14645, -2.59525]
- SHA L3S - BD rmse · -13.57200 [-32.79065, +3.29585]
- SHA L3S - BD game3 · -12.95188 [-18.46423, -8.06885]
- SHA L3S - UJ-P mae · -3.72818 [-9.55419, +1.75165]
- SHA L3S - UJ-P rmse · -1.74496 [-12.09559, +7.18135]
- SHA L3S - UJ-P game3 · -1.53099 [-5.75604, +2.26279]
- SHA L3S - BJ mae · -3.64003 [-10.27641, +2.63342]
- SHA L3S - BJ rmse · -9.18017 [-23.26523, +2.86696]
- SHA L3S - BJ game3 · -4.56789 [-9.28490, -0.35871]
- SHA L3S - UJ mae · -4.62172 [-11.06085, +1.49706]
- SHA L3S - UJ rmse · -6.47636 [-17.94802, +4.11250]
- SHA L3S - UJ game3 · -3.69431 [-8.34486, +0.60617]
- SHA L3S - UD mae · -9.04729 [-16.83488, -1.97586]
- SHA L3S - UD rmse · -14.16097 [-35.81279, +4.50054]
- SHA L3S - UD game3 · -11.90966 [-18.06519, -6.50752]
- SHA L3S - BJ-R mae · -2.79380 [-9.19852, +3.19763]
- SHA L3S - BJ-R rmse · -4.76877 [-15.87119, +6.13640]
- SHA L3S - BJ-R game3 · -5.16636 [-9.66678, -1.01023]
- SHA L3S - BJ-L mae · -3.45083 [-9.53806, +2.18765]
- SHA L3S - BJ-L rmse · -5.58482 [-16.26601, +4.26258]
- SHA L3S - BJ-L game3 · -5.73742 [-10.04508, -1.78504]

## Capacity and measured cost

- SHB BJ-P-L3S training · 655.73 s, 4857004032 peak reserved bytes.
- SHB BJ-P-L3S · 75.18 ms/image, 253755392 peak reserved bytes.
- SHA BJ-P-L3S training · 517.11 s, 4873781248 peak reserved bytes.
- SHA BJ-P-L3S · 53.46 ms/image, 253755392 peak reserved bytes.
- SHB BJ-P training · 774.91 s, 6687817728 peak reserved bytes.
- SHB BJ-P · 74.89 ms/image, 234881024 peak reserved bytes.
- SHA BJ-P training · 594.43 s, 6721372160 peak reserved bytes.
- SHA BJ-P · 52.39 ms/image, 236978176 peak reserved bytes.
- SHB BJ-P-L3 training · 677.67 s, 4854906880 peak reserved bytes.
- SHB BJ-P-L3 · 81.26 ms/image, 245366784 peak reserved bytes.
- SHA BJ-P-L3 training · 526.40 s, 4873781248 peak reserved bytes.
- SHA BJ-P-L3 · 61.25 ms/image, 245366784 peak reserved bytes.
- BJ-P-L3S · 3,786,369 parameters (+2,148,864), 33,284,210,688 FLOPs (-7,079,985,152), 1024 vs 4096 tokens at 512. Strict componentwise wins 2/6 against a composite reference. Passed all six numerical gates · False.

Lateral fusion adds 24,576 parameters and 201,326,592 dense FLOPs vs L3. Addition and resize are outside the hook counts. A single lateral run cannot establish the cause of prior SHB degradation. Intervals condition on one training seed. No independent confirmation or empty-scene claim. No matched expanded unshared control was trained, so changes cannot be attributed to sharing alone. No deployment change or automatic follow-up.

[Gates](gates.csv) · [Training](training.md) · [Paired intervals](paired_bootstrap.csv) · [Protocol](protocol.md)
