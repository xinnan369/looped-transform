# LC-054A · Paired native-resolution inference

| Domain | Model | 512 MAE | Adaptive MAE | Δ MAE | 512 RMSE | Adaptive RMSE |
|---|---|---:|---:|---:|---:|---:|
| SHA | BJ-P | 73.13476 | 70.63938 | -2.49538 | 118.48968 | 113.11851 |
| SHA | UJ-P | 72.72632 | 70.62524 | -2.10107 | 116.30716 | 113.44058 |
| SHB | BJ-P | 11.01399 | 9.83406 | -1.17993 | 20.91302 | 15.73566 |
| SHB | UJ-P | 11.51860 | 9.09500 | -2.42360 | 22.30219 | 14.57176 |
| NWPU | BJ-P | 100.03553 | 100.03241 | -0.00311 | 481.09225 | 481.09224 |
| NWPU | UJ-P | 85.85895 | 85.85370 | -0.00525 | 449.08449 | 449.08447 |

Shanghai: arithmetic mean over three fixed seeds; NWPU public validation: one seed, descriptive only. Full SD, metrics and intervals in CSV files.
