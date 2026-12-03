# LC-019A · S3+U1 official SHB comparison

**COMPLETE / READY_FOR_REVIEW**. The only fresh arm completed 40 epochs and 7,200 updates. One E40 EMA plus live BN native pass covered 40 internal images and one official pass covered 316 images. F4 and U4 reuse historical predictions. SHA official remains sealed.

Three-metric point-estimate win against F4 **FAIL** and against U4 **FAIL**.

| Arm | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S3+U1 | 20.186709 | 28.871332 | 20.234177 | 28.943419 | 20.234177 | 25.310127 | 33.234177 | 44.556962 | 0.354639 |
| F4 | 20.170886 | 28.028354 | 20.275316 | 28.129841 | 20.275316 | 26.066456 | 33.819620 | 45.553797 | 0.353603 |
| U4 | 19.905063 | 27.004336 | 20.015823 | 27.082679 | 20.015823 | 25.015823 | 32.591772 | 44.579114 | 0.354199 |

| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |
|---|---:|---:|---:|
| S3+U1−F4 | +0.015823 [-0.996994, +1.050633] | +0.842978 [-0.812309, +2.475386] | +0.001036 [-0.001119, +0.003186] |
| S3+U1−U4 | +0.281646 [-0.978006, +1.588687] | +1.866995 [+0.033194, +3.714147] | +0.000440 [-0.002376, +0.003203] |

| Arm | Parameters | Nominal final-only FLOPs, 512 tile | Nominal four-readout FLOPs, 512 tile |
|---|---:|---:|---:|
| S3+U1 | 2,083,354 | 55,690,706,944 | 84,769,816,576 |
| F4 | 1,639,258 | 55,690,706,944 | 84,769,816,576 |
| U4 | 2,931,206 | 41,144,025,088 | 84,743,815,168 |

| Arm | High TP | High FP | High FN | Duplicate FP | Near-localization FP | Background FP |
|---|---:|---:|---:|---:|---:|---:|
| S3+U1 | 16561 | 9543 | 7911 | 7216 | 1983 | 344 |
| F4 | 16736 | 9826 | 7736 | 7477 | 2011 | 338 |
| U4 | 16615 | 9491 | 7857 | 7043 | 2083 | 365 |

E40 internal MAE, RMSE and Local nAP are 17.300000, 21.987496 and 0.345752. E36–40 averages are 16.545000, 21.423432 and 0.347259.

Original MAE/RMSE use 39,208 labels. Cleaned metrics and GAME remove 87 audited out-of-bounds labels. Local nAP uses the raw candidate pool with cleaned GT. Paired intervals use 2,000 image resamples with seed 2000 and recompute pooled AP. The single training seed and previously exposed SHB benchmark limit these results to architecture screening.

[Training freeze](freeze.json) · [Evaluation freeze](evaluation_freeze.json) · [Exact E40 archive](training/evidence.json) · [All metrics by density and bias](results/official_metrics.csv) · [FP categories](results/fp_by_density.csv) · [Bootstrap](results/paired_bootstrap.csv) · [Technical recomputation](results/technical_recomputation.csv) · [Native evidence](results/evidence.json)
