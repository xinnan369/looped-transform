# LC-044A · READY_FOR_REVIEW

NWPU public development cohort, 500 images, seed 42.

| Arm | MAE | RMSE | Bias | GAME3 | Empty mean | Positive MAE |
|---|---:|---:|---:|---:|---:|---:|
| BJ-LS | 84.71036 | 539.91769 | -56.93511 | 118.04510 | 8.22495 | 90.46733 |
| BJ | 107.88443 | 552.74113 | -97.96393 | 135.60596 | 3.96336 | 115.70644 |
| BD | 249.51115 | 865.30997 | -233.36536 | 280.30350 | 1.73264 | 268.16114 |
| BD-R | 114.65844 | 545.87135 | -47.36034 | 184.53232 | 35.45664 | 120.61986 |
| BJ-R | 77.74684 | 443.29940 | -49.55676 | 108.08443 | 12.47752 | 82.65958 |
| UJ | 98.38324 | 533.68705 | -87.51090 | 125.04311 | 4.39385 | 105.45771 |
| BJ-L | 77.88531 | 459.02930 | -44.39901 | 110.61932 | 11.13134 | 82.90980 |
| BJ-I | 104.17328 | 556.40050 | -94.56619 | 129.50573 | 4.07208 | 111.70777 |
| BJ-LH | 86.90105 | 452.33508 | -52.92494 | 123.14778 | 8.87765 | 92.77378 |

Primary · FAIL on empty

Secondary · FAIL on mae, empty, rmse, game3

Separate MAE < 80 aspiration · False.

## Final readout training mass and empty crops

E1–40 maximum absolute step loss and final mass differences versus BJ-L were 0 and 0. See [step differences](prefix_step_deltas.csv) and [epoch means](mass_trajectory.csv). Analytical count slopes describe the loss as a function of mass, without establishing parameter-gradient causality.

- E40 · Mass ratio 0.812113 versus BJ-L 0.812113 (+0.000000). Empty crop mass 575.647 versus 575.647, empty MAE 0.70893 versus 0.70893. BJ-LH ratio 0.655880, empty mass 348.336, empty MAE 0.42899.
- E70 · Mass ratio 0.881606 versus BJ-L 0.906680 (-0.025074). Empty crop mass 166.429 versus 268.231, empty MAE 0.20778 versus 0.33487. BJ-LH ratio 0.852368, empty mass 195.949, empty MAE 0.24463.
- E80 · Mass ratio 0.915217 versus BJ-L 0.935024 (-0.019807). Empty crop mass 167.575 versus 290.084, empty MAE 0.20214 versus 0.34992. BJ-LH ratio 0.915279, empty mass 193.283, empty MAE 0.23315.

E80 mass ratio is below the BJ-L level. This comparison is descriptive.

## Paired differences

| Contrast | Metric | Difference | Nominal 95% interval |
|---|---|---:|---:|
| BJ-LS minus BJ-L | mae | 6.825053 | [0.990926, 15.354817] |
| BJ-LS minus BJ-LH | mae | -2.190684 | [-9.223587, 7.895654] |
| BJ-LS minus BJ-R | mae | 6.963522 | [0.027095, 16.982236] |
| BJ-LS minus BJ | mae | -23.174063 | [-31.809138, -16.004106] |
| BJ-LS minus BJ-L | rmse | 80.888382 | [2.780280, 143.935073] |
| BJ-LS minus BJ-LH | rmse | 87.582603 | [-15.518563, 167.562623] |
| BJ-LS minus BJ-R | rmse | 96.618288 | [3.798122, 171.787357] |
| BJ-LS minus BJ | rmse | -12.823447 | [-94.802666, 19.043218] |
| BJ-LS minus BJ-L | bias | -12.536102 | [-20.860989, -6.586461] |
| BJ-LS minus BJ-LH | bias | -4.010165 | [-14.653032, 3.601185] |
| BJ-LS minus BJ-R | bias | -7.378349 | [-17.546925, -0.530844] |
| BJ-LS minus BJ | bias | 41.028823 | [32.654650, 50.232267] |
| BJ-LS minus BJ-L | abs_bias | 12.536102 | [6.586461, 20.860989] |
| BJ-LS minus BJ-LH | abs_bias | 4.010165 | [-3.601185, 14.653032] |
| BJ-LS minus BJ-R | abs_bias | 7.378349 | [0.530844, 17.546925] |
| BJ-LS minus BJ | abs_bias | -41.028823 | [-50.232267, -32.654650] |
| BJ-LS minus BJ-L | game3 | 7.425774 | [1.851138, 15.811437] |
| BJ-LS minus BJ-LH | game3 | -5.102685 | [-12.139965, 5.398445] |
| BJ-LS minus BJ-R | game3 | 9.960666 | [3.261592, 19.848247] |
| BJ-LS minus BJ | game3 | -17.560863 | [-25.570341, -11.374811] |
| BJ-LS minus BJ-L | zero_mean_pred | -2.906385 | [-6.182606, -0.859995] |
| BJ-LS minus BJ-LH | zero_mean_pred | -0.652698 | [-2.319998, 0.609028] |
| BJ-LS minus BJ-R | zero_mean_pred | -4.252571 | [-14.796106, 0.933396] |
| BJ-LS minus BJ | zero_mean_pred | 4.261590 | [0.044174, 9.847894] |
| BJ-LS minus BJ-L | positive_mae | 7.557526 | [1.302794, 16.660972] |
| BJ-LS minus BJ-LH | positive_mae | -2.306446 | [-9.877796, 8.655309] |
| BJ-LS minus BJ-R | positive_mae | 7.807744 | [0.498625, 18.379231] |
| BJ-LS minus BJ | positive_mae | -25.239112 | [-34.225146, -17.529499] |

Intervals are conditional on one seed. Signed bias is directional. These observations do not establish a causal mechanism.

[Gates](gates.csv) · [Empty scenes](empty_images.csv) · [Strata](strata.csv) · [Training](training.md)

Retain all outcomes and stop for review. No model replacement or additional runs.

Close this NWPU background-loss search. Keep BJ-L and BJ-R with the documented background tradeoff.
