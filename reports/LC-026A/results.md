# LC-026A · SHA density and dual-head comparison

**COMPLETE / READY_FOR_REVIEW**.

Both E80 models scored the same 182 previously observed official SHA images once. J emitted density and point
outputs from the same tile forward. Continuous density mass is the primary count for D and J.
Controls come from saved coordinates. D and J differ in head and supervision. U80 is a point-only control.

| Output | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Bias | Total | Local nAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D-density | 79.595249 | 127.670866 | 16299.849953 | 79.634443 | 127.706732 | 79.634443 | 90.390585 | 106.795442 | 135.530211 | 2.698935 | 79461.206218 | N/A |
| J-density | 73.467512 | 123.279038 | 15197.721247 | 73.489960 | 123.123932 | 73.489960 | 84.332231 | 99.699355 | 127.146225 | -18.976645 | 75516.250662 | N/A |
| J-point | 147.785714 | 218.298276 | 47654.137363 | 147.631868 | 217.757716 | 147.631868 | 164.763736 | 179.554945 | 205.027473 | -109.972527 | 58955.000000 | 0.210756 |
| QPC-point | 131.357143 | 204.255483 | 41720.302198 | 131.247253 | 203.803544 | 131.247253 | 150.730769 | 165.906593 | 194.236264 | -73.258242 | 65637.000000 | 0.220440 |
| U80-point | 143.697802 | 225.994493 | 51073.510989 | 143.423077 | 225.486519 | 143.423077 | 159.357143 | 171.686813 | 196.049451 | -112.214286 | 58547.000000 | 0.226082 |

| Arm | Parameters | Nominal FLOPs per final 512 tile | Midpoint + final |
|---|---:|---:|---:|
| D | 1,637,505 | 40,364,195,840 | 54,866,001,920 |
| J | 1,639,451 | 54,948,315,136 | 54,967,189,504 |

- D improves both count point estimates versus QPC: **True**.
- J density retains or improves both D count point estimates: **True**.
- J point retains or improves QPC nAP: **False**.

Use both heads' point estimates and paired intervals in owner review before selecting any follow-up. F4-B + QPC
remains the existing point recipe under review. No further training was started.
The paired intervals are nominal single-seed image bootstrap intervals. They do not establish equivalence.

[Paired count intervals](results/paired_counts.csv) · [Point-only pooled AP intervals](results/paired_bootstrap.csv) · [Density strata and SSE](results/count_metrics.csv) · [J-point FP subtypes](results/official_density_decomposition.csv) · [J head disagreement](results/j_head_disagreement_grouped.csv) · [Training](training.md) · [Evidence](results/evidence.json)
