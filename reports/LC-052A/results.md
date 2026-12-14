# LC-052A · READY_FOR_REVIEW

## BJ-P minus BJ

| Dataset | Metric | Paired mean ± SD | Wins | Mean gate |
|---|---|---:|---:|---|
| SHB | mae | -2.18758 ± 0.40020 | 3/3 | PASS |
| SHB | rmse | -4.16348 ± 0.62309 | 3/3 | PASS |
| SHB | game3 | -4.11411 ± 0.17543 | 3/3 | PASS |
| SHA | mae | -0.78275 ± 0.27871 | 3/3 | PASS |
| SHA | rmse | -1.75096 ± 1.82191 | 3/3 | PASS |
| SHA | game3 | -1.88924 ± 0.74980 | 3/3 | PASS |

Negative error differences favor BJ-P. All seeds contribute equally. Deployment retains 1,637,505 parameters, 44.86131% fewer than UJ at 2,969,793. Both use 40,364,195,840 nominal dense FLOPs at 512.

- SHA mean MAE 73.13476 below 70 · False
- SHB mean MAE 11.01399 below 10 · False

## Historical seed 42 · BJ-P minus UJ-P

- SHA · mae -0.7821419053055507, rmse 3.6346087393974216, game3 0.8824048507498361
- SHB · mae -0.8887920473676054, rmse -1.83229587278052, game3 -0.941790676235172
- NWPU · mae 14.176572822819367, rmse 32.00775893941238, game3 12.147105480869342

NWPU public validation remains unfavorable on all three errors. No new NWPU evaluation.

[Training](training.md) · [Seed metrics](seed_metrics.csv) · [Seed differences](paired_seed_deltas.csv) · [Strata](strata.csv)

# ShanghaiTech · mean ± sample SD across seeds 42, 43 and 44

BJ-P uses progressive auxiliary weighting. BJ and UJ use fixed weights. UJ is the historical unshared control.

| Dataset | Model | MAE | RMSE | NAE | BIAS |
|---|---|---:|---:|---:|---:|
| SHA | BJ-P | 73.13476 ± 0.60499 | 118.48968 ± 0.85725 | 0.19182 ± 0.00344 | -14.72795 ± 6.63170 |
| SHA | BJ | 73.91751 ± 0.87707 | 120.24064 ± 2.65720 | 0.19476 ± 0.00488 | -14.31008 ± 9.23101 |
| SHA | UJ | 73.87504 ± 0.82487 | 120.18066 ± 0.83641 | 0.19523 ± 0.00238 | -15.23473 ± 7.46465 |
| SHB | BJ-P | 11.01399 ± 0.54673 | 20.91302 ± 0.88907 | 0.08055 ± 0.00262 | -6.95537 ± 1.22457 |
| SHB | BJ | 13.20157 ± 0.92913 | 25.07650 ± 1.50661 | 0.09243 ± 0.00447 | -10.00472 ± 1.56539 |
| SHB | UJ | 14.19507 ± 0.91795 | 27.37172 ± 1.90220 | 0.09759 ± 0.00429 | -11.10505 ± 1.56117 |

| Dataset | Model | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---|---:|---:|---:|---:|
| SHA | BJ-P | 73.15308 ± 0.60806 | 83.02151 ± 0.40365 | 97.63135 ± 0.39640 | 124.47050 ± 0.87060 |
| SHA | BJ | 73.86145 ± 0.87780 | 84.41615 ± 0.82770 | 99.36763 ± 1.18981 | 126.35975 ± 1.60941 |
| SHA | UJ | 73.87871 ± 0.92195 | 84.63163 ± 0.72868 | 99.71144 ± 0.93776 | 126.44023 ± 1.37398 |
| SHB | BJ-P | 10.92232 ± 0.51185 | 15.54736 ± 0.53893 | 21.54840 ± 0.49764 | 33.24412 ± 0.28426 |
| SHB | BJ | 13.08394 ± 0.91201 | 18.94772 ± 0.97750 | 25.11248 ± 0.81877 | 37.35823 ± 0.32672 |
| SHB | UJ | 14.05117 ± 0.90085 | 20.47624 ± 1.27007 | 26.58061 ± 1.28212 | 38.85738 ± 1.07404 |

# Interpretation limits

Previously observed official cohorts provide development evidence only. Three paired seeds support descriptive comparisons. Image bootstrap percentiles condition on each fitted seed and cannot quantify training variability. No empty-scene claim. UJ-P has only seed 42, so there is no multi-seed progressive sharing comparison. The LC-049A STOP and all prior negative screens remain in force. V8 unchanged. No follow-up run.
