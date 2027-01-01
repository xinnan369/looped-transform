# SHB native512, E80: matched-seed ablation

| Model | Source | Train params | Deploy params | GFLOPs/tile | MAE | RMSE | GAME(0) | GAME(1) | GAME(2) | GAME(3) | Mean signed error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 Narrow Untied | new | 1639979 | 1638033 | 25.974 | 10.809 ± 0.405 | 20.675 ± 0.744 | 10.692 ± 0.386 | 14.125 ± 0.522 | 19.932 ± 0.479 | 30.903 ± 0.408 | -7.043 ± 0.503 |
| E2 Basic Sharing | new | 1597595 | 1595649 | 40.364 | 10.996 ± 0.772 | 21.111 ± 1.655 | 10.887 ± 0.739 | 14.108 ± 0.677 | 19.804 ± 0.585 | 30.681 ± 0.450 | -7.326 ± 1.421 |
| E3 Sharing + LN | new | 1599899 | 1597953 | 40.364 | 10.929 ± 0.537 | 20.906 ± 1.216 | 10.807 ± 0.519 | 14.061 ± 0.461 | 19.751 ± 0.376 | 30.684 ± 0.242 | -7.305 ± 1.010 |
| B BJ-PLG-D | reused #172 | 1639451 | 1637505 | 40.364 | 10.956 ± 0.826 | 20.902 ± 1.886 | 10.835 ± 0.807 | 14.097 ± 0.723 | 19.778 ± 0.604 | 30.714 ± 0.427 | -7.292 ± 1.376 |
| U UJ-PLG-D | reused #172 | 2971739 | 2969793 | 40.364 | 10.962 ± 0.619 | 21.065 ± 1.460 | 10.853 ± 0.602 | 14.234 ± 0.713 | 20.028 ± 0.445 | 30.991 ± 0.270 | -6.977 ± 1.395 |

Mean ± sample SD across seeds 42, 43 and 44 (316 identical test images per seed). MAE/RMSE and signed error use the original count; GAME uses cleaned coordinates.
The image-paired 95% MAE-difference intervals are conditional on the fitted models; they do not quantify training-seed uncertainty. Negative MAE differences favor the first model. The sign of mean signed error indicates undercount or overcount, not superiority.
E1 changes width and sharing jointly; B−E1 is a matched-parameter-budget comparison, not a pure weight-sharing or matched-compute effect. No significance across training seeds is claimed.
