# LC-031A · COMPLETE / READY_FOR_REVIEW

SHA-trained E80 density deployments on the official NWPU-Crowd public validation split.
All 500 validation images were scored once per arm at native size. One source seed and one target cohort.
The exact-byte overlap audit cannot rule out near-duplicates. NWPU hidden-test metrics and nAP are unavailable.

Original GT 196,238, cleaned GT 196,238. Exact SHA train/test matches 0. GPU scope 1524.83 s, zero optimizer updates, zero downloads.

## Counts and GAME

| Arm | MAE | RMSE | MSE | Bias | GAME(0) | GAME(1) | GAME(2) | GAME(3) | NAE (positive n) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BD | 636.2403 | 967.9739 | 936973.5354 | 566.7857 | 636.2403 | 654.9562 | 686.5624 | 719.5438 | 10.4900 (465) |
| UD | 596.0201 | 936.5578 | 877140.4546 | 521.5703 | 596.0201 | 616.8260 | 650.4789 | 683.2990 | 9.5292 (465) |
| BJ | 544.7354 | 855.7083 | 732236.6873 | 481.0089 | 544.7354 | 563.8544 | 594.2070 | 622.7406 | 9.0255 (465) |
| UJ | 596.4052 | 910.6208 | 829230.2789 | 531.6366 | 596.4052 | 617.6496 | 646.0599 | 675.9259 | 9.8557 (465) |

## Paired contrasts

| Contrast | Metric | Difference | Relative % | Nominal 95% CI |
| --- | --- | ---: | ---: | --- |
| BD-UD | MAE | 40.2202 | 6.75 | [28.1935, 51.8570] |
| BJ-UJ | MAE | -51.6699 | -8.66 | [-66.7961, -35.9668] |
| BJ-BD | MAE | -91.5050 | -14.38 | [-122.5359, -60.5202] |
| UJ-UD | MAE | 0.3851 | 0.06 | [-29.2236, 32.2267] |
| interaction | MAE | -91.8901 | — | [-110.1019, -73.4943] |
| BD-UD | RMSE | 31.4162 | 3.35 | [-3.4081, 65.6782] |
| BJ-UJ | RMSE | -54.9125 | -6.03 | [-92.0471, -15.4583] |
| BJ-BD | RMSE | -112.2656 | -11.60 | [-191.4331, -27.0359] |
| UJ-UD | RMSE | -25.9369 | -2.77 | [-110.3379, 75.1504] |
| interaction | RMSE | -86.3287 | — | [-137.8474, -36.9045] |

An interval crossing zero leaves the sign uncertain in this cohort.

The [metrics CSV](metrics.csv) includes zero-person statistics, density strata and any exact-byte-disjoint sensitivity. The [paired CSV](paired_bootstrap.csv) uses 2,000 shared image draws (seed 2000).
The [inference archive](inference/) contains per-image counts, geometry checks, resources and native array hashes. Raw native maps remain in the local WSL run directory.
