# LC-041A · READY_FOR_REVIEW

Practical screen **FAIL**

| Metric | BJ-R | Requirement | Passed |
|---|---:|---:|---|
| mae | 77.74684043590538 | < 107.88442574319392 | True |
| mae495 | 48.838170319113615 | <= 69.93209299837649 | True |
| mae_gt500 | 306.4287279433627 | <= 429.91216255648976 | True |
| rmse | 443.2993980402482 | <= 552.7411331523164 | True |
| game3 | 108.08443100023142 | <= 135.6059598056695 | True |
| abs_bias | 49.556759232121316 | < 97.963931591217 | True |
| empty | 12.477522947203354 | <= 4.359697846520613 | False |

| Arm | MAE | RMSE | Bias | GAME3 | Empty mean | E40 mass | E80 mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| BJ-R | 77.746840 | 443.299398 | -49.556759 | 108.084431 | 12.477523 | 0.824794 | 0.934389 |
| BJ | 107.884426 | 552.741133 | -97.963932 | 135.605960 | 3.963362 | 0.455413 | 0.803920 |
| BD | 249.511146 | 865.309965 | -233.365359 | 280.303499 | 1.732636 | 0.005512 | 0.303276 |
| BD-R | 114.658439 | 545.871350 | -47.360342 | 184.532324 | 35.456637 | 0.721899 | 0.863668 |

[All metrics](metrics.csv) · [Bands and five individual extremes](strata.csv) · [Paired nominal 95% intervals](paired_bootstrap.csv) · [Training](training.md)

Seed 42 on previously seen public validation. The joint change cannot isolate either effect. Separate ablations and matched seeds require new registration. No paper result changes.
