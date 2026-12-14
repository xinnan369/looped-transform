# LC-053A · READY_FOR_REVIEW

## BJ-P minus UJ-P

| Dataset | Metric | Paired mean ± SD | Wins | Mean gate |
|---|---|---:|---:|---|
| SHB | mae | -0.50460 ± 0.35564 | 3/3 | PASS |
| SHB | rmse | -1.38917 ± 0.44065 | 3/3 | PASS |
| SHB | game3 | -0.68766 ± 0.29686 | 3/3 | PASS |
| SHA | mae | +0.40844 ± 1.08611 | 1/3 | FAIL |
| SHA | rmse | +2.18251 ± 1.97665 | 1/3 | FAIL |
| SHA | game3 | +0.26507 ± 0.64741 | 1/3 | FAIL |

Negative error differences favor BJ-P. All seeds contribute equally. Deployment retains 1,637,505 parameters, 44.86131% fewer than UJ at 2,969,793. Both use 40,364,195,840 nominal dense FLOPs at 512.

Passed 3/6 mean gates against UJ-P. Joint outcome FAIL.

## Factorial effects · mean ± sample SD

Interaction is (BJ-P − BJ) − (UJ-P − UJ).

| Dataset | Contrast | Metric | Mean ± SD | Negative / tied / positive |
|---|---|---|---:|---:|
| SHB | BJ minus UJ | mae | -0.99350 ± 0.79737 | 3 / 0 / 0 |
| SHB | BJ-P minus UJ-P | mae | -0.50460 ± 0.35564 | 3 / 0 / 0 |
| SHB | UJ-P minus UJ | mae | -2.67647 ± 0.49425 | 3 / 0 / 0 |
| SHB | BJ-P minus BJ | mae | -2.18758 ± 0.40020 | 3 / 0 / 0 |
| SHB | interaction | mae | +0.48890 ± 0.44643 | 0 / 0 / 3 |
| SHB | BJ minus UJ | rmse | -2.29522 ± 1.58867 | 3 / 0 / 0 |
| SHB | BJ-P minus UJ-P | rmse | -1.38917 ± 0.44065 | 3 / 0 / 0 |
| SHB | UJ-P minus UJ | rmse | -5.06953 ± 1.06658 | 3 / 0 / 0 |
| SHB | BJ-P minus BJ | rmse | -4.16348 ± 0.62309 | 3 / 0 / 0 |
| SHB | interaction | rmse | +0.90605 ± 1.15972 | 1 / 0 / 2 |
| SHB | BJ minus UJ | game3 | -1.49915 ± 0.99409 | 3 / 0 / 0 |
| SHB | BJ-P minus UJ-P | game3 | -0.68766 ± 0.29686 | 3 / 0 / 0 |
| SHB | UJ-P minus UJ | game3 | -4.92560 ± 0.58333 | 3 / 0 / 0 |
| SHB | BJ-P minus BJ | game3 | -4.11411 ± 0.17543 | 3 / 0 / 0 |
| SHB | interaction | game3 | +0.81148 ± 0.70684 | 1 / 0 / 2 |
| SHA | BJ minus UJ | mae | +0.04247 ± 0.89608 | 1 / 0 / 2 |
| SHA | BJ-P minus UJ-P | mae | +0.40844 ± 1.08611 | 1 / 0 / 2 |
| SHA | UJ-P minus UJ | mae | -1.14872 ± 0.29874 | 3 / 0 / 0 |
| SHA | BJ-P minus BJ | mae | -0.78275 ± 0.27871 | 3 / 0 / 0 |
| SHA | interaction | mae | +0.36597 ± 0.49056 | 1 / 0 / 2 |
| SHA | BJ minus UJ | rmse | +0.05998 ± 2.32319 | 2 / 0 / 1 |
| SHA | BJ-P minus UJ-P | rmse | +2.18251 ± 1.97665 | 1 / 0 / 2 |
| SHA | UJ-P minus UJ | rmse | -3.87349 ± 1.03525 | 3 / 0 / 0 |
| SHA | BJ-P minus BJ | rmse | -1.75096 ± 1.82191 | 3 / 0 / 0 |
| SHA | interaction | rmse | +2.12253 ± 1.53150 | 0 / 0 / 3 |
| SHA | BJ minus UJ | game3 | -0.08049 ± 0.83134 | 2 / 0 / 1 |
| SHA | BJ-P minus UJ-P | game3 | +0.26507 ± 0.64741 | 1 / 0 / 2 |
| SHA | UJ-P minus UJ | game3 | -2.23481 ± 0.26408 | 3 / 0 / 0 |
| SHA | BJ-P minus BJ | game3 | -1.88924 ± 0.74980 | 3 / 0 / 0 |
| SHA | interaction | game3 | +0.34556 ± 0.54213 | 0 / 0 / 3 |

## Measured cost across three seeds

Storage counts FP32 parameter bytes only, excluding buffers and optimizer state. BJ-P uses 6,550,020 bytes and UJ-P uses 11,879,172. Equal nominal FLOPs do not guarantee equal latency.

| Domain | Model | Mean training s | Mean sweep ms/image | Max train reserved MiB | Max eval reserved MiB |
|---|---|---:|---:|---:|---:|
| SHA | BJ-P | 613.60 | 50.44 | 6412.0 | 226.0 |
| SHA | UJ-P | 616.42 | 50.77 | 6436.0 | 232.0 |
| SHB | BJ-P | 804.27 | 70.66 | 6396.0 | 224.0 |
| SHB | UJ-P | 805.88 | 75.28 | 6418.0 | 232.0 |

Historical NWPU public validation seed 42 MAE was 100.03553 for BJ-P versus 85.85895 for UJ-P.

NWPU public validation remains unfavorable on all three errors. No new NWPU evaluation.

[Training](training.md) · [Seed metrics](seed_metrics.csv) · [Seed differences](paired_seed_deltas.csv) · [Strata](strata.csv)

# ShanghaiTech · mean ± sample SD across seeds 42, 43 and 44

BJ and UJ use fixed weights. BJ-P and UJ-P use the progressive schedule. B shares a core across four calls and U uses four independent cores.

| Dataset | Model | MAE | RMSE | NAE | BIAS |
|---|---|---:|---:|---:|---:|
| SHA | BJ-P | 73.13476 ± 0.60499 | 118.48968 ± 0.85725 | 0.19182 ± 0.00344 | -14.72795 ± 6.63170 |
| SHA | UJ-P | 72.72632 ± 1.11983 | 116.30716 ± 1.53763 | 0.19062 ± 0.00316 | -12.91561 ± 5.64853 |
| SHA | BJ | 73.91751 ± 0.87707 | 120.24064 ± 2.65720 | 0.19476 ± 0.00488 | -14.31008 ± 9.23101 |
| SHA | UJ | 73.87504 ± 0.82487 | 120.18066 ± 0.83641 | 0.19523 ± 0.00238 | -15.23473 ± 7.46465 |
| SHB | BJ-P | 11.01399 ± 0.54673 | 20.91302 ± 0.88907 | 0.08055 ± 0.00262 | -6.95537 ± 1.22457 |
| SHB | UJ-P | 11.51860 ± 0.48765 | 22.30219 ± 1.00025 | 0.08327 ± 0.00245 | -7.52550 ± 1.19746 |
| SHB | BJ | 13.20157 ± 0.92913 | 25.07650 ± 1.50661 | 0.09243 ± 0.00447 | -10.00472 ± 1.56539 |
| SHB | UJ | 14.19507 ± 0.91795 | 27.37172 ± 1.90220 | 0.09759 ± 0.00429 | -11.10505 ± 1.56117 |

| Dataset | Model | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---|---:|---:|---:|---:|
| SHA | BJ-P | 73.15308 ± 0.60806 | 83.02151 ± 0.40365 | 97.63135 ± 0.39640 | 124.47050 ± 0.87060 |
| SHA | UJ-P | 72.77027 ± 1.15735 | 83.00445 ± 0.63328 | 97.64473 ± 0.81101 | 124.20543 ± 1.11268 |
| SHA | BJ | 73.86145 ± 0.87780 | 84.41615 ± 0.82770 | 99.36763 ± 1.18981 | 126.35975 ± 1.60941 |
| SHA | UJ | 73.87871 ± 0.92195 | 84.63163 ± 0.72868 | 99.71144 ± 0.93776 | 126.44023 ± 1.37398 |
| SHB | BJ-P | 10.92232 ± 0.51185 | 15.54736 ± 0.53893 | 21.54840 ± 0.49764 | 33.24412 ± 0.28426 |
| SHB | UJ-P | 11.40628 ± 0.47465 | 16.32045 ± 0.81983 | 22.19637 ± 0.64117 | 33.93178 ± 0.49107 |
| SHB | BJ | 13.08394 ± 0.91201 | 18.94772 ± 0.97750 | 25.11248 ± 0.81877 | 37.35823 ± 0.32672 |
| SHB | UJ | 14.05117 ± 0.90085 | 20.47624 ± 1.27007 | 26.58061 ± 1.28212 | 38.85738 ± 1.07404 |

# Interpretation limits

Previously observed official cohorts provide development evidence only. Three paired seeds support descriptive comparisons. Image bootstrap percentiles condition on each fitted seed and cannot quantify training variability. No empty-scene claim. Interactions are descriptive. No statistical significance, universal superiority or equal-parameter claim. The LC-049A STOP and all prior negative screens remain in force. V8 unchanged. No follow-up run.
