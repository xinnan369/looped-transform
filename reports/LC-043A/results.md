# LC-043A · READY_FOR_REVIEW

NWPU public development cohort, 500 images, seed 42.

| Arm | MAE | RMSE | Bias | GAME3 | Empty mean | Positive MAE |
|---|---:|---:|---:|---:|---:|---:|
| BJ-LH | 86.90105 | 452.33508 | -52.92494 | 123.14778 | 8.87765 | 92.77378 |
| BJ | 107.88443 | 552.74113 | -97.96393 | 135.60596 | 3.96336 | 115.70644 |
| BD | 249.51115 | 865.30997 | -233.36536 | 280.30350 | 1.73264 | 268.16114 |
| BD-R | 114.65844 | 545.87135 | -47.36034 | 184.53232 | 35.45664 | 120.61986 |
| BJ-R | 77.74684 | 443.29940 | -49.55676 | 108.08443 | 12.47752 | 82.65958 |
| UJ | 98.38324 | 533.68705 | -87.51090 | 125.04311 | 4.39385 | 105.45771 |
| BJ-L | 77.88531 | 459.02930 | -44.39901 | 110.61932 | 11.13134 | 82.90980 |
| BJ-I | 104.17328 | 556.40050 | -94.56619 | 129.50573 | 4.07208 | 111.70777 |

Primary · FAIL on empty

Secondary · FAIL on mae, empty, rmse, game3

Separate MAE < 80 aspiration · False.

## Final readout training mass and empty crops

- E40 · Mass ratio 0.655880 versus BJ-L 0.812113 (-0.156232). Empty crop mass 348.336 versus 575.647, empty MAE 0.42899 versus 0.70893.
- E80 · Mass ratio 0.915279 versus BJ-L 0.935024 (-0.019745). Empty crop mass 193.283 versus 290.084, empty MAE 0.23315 versus 0.34992.

E80 mass ratio is below the BJ-L level. This comparison is descriptive.

## Paired differences

| Contrast | Metric | Difference | Nominal 95% interval |
|---|---|---:|---:|
| BJ-LH minus BJ-L | mae | 9.015736 | [4.625170, 14.082769] |
| BJ-LH minus BJ-R | mae | 9.154206 | [5.053701, 13.746060] |
| BJ-LH minus BJ | mae | -20.983379 | [-32.842110, -11.958433] |
| BJ-LH minus BJ-L | rmse | -6.694221 | [-24.664395, 31.938088] |
| BJ-LH minus BJ-R | rmse | 9.035684 | [2.136102, 36.273875] |
| BJ-LH minus BJ | rmse | -100.406051 | [-158.061294, -25.980573] |
| BJ-LH minus BJ-L | bias | -8.525937 | [-13.687287, -3.225830] |
| BJ-LH minus BJ-R | bias | -3.368185 | [-8.829315, 2.881620] |
| BJ-LH minus BJ | bias | 45.038988 | [33.938199, 58.126625] |
| BJ-LH minus BJ-L | abs_bias | 8.525937 | [3.225830, 13.687287] |
| BJ-LH minus BJ-R | abs_bias | 3.368185 | [-2.881620, 8.829315] |
| BJ-LH minus BJ | abs_bias | -45.038988 | [-58.126625, -33.938199] |
| BJ-LH minus BJ-L | game3 | 12.528459 | [7.700333, 19.184675] |
| BJ-LH minus BJ-R | game3 | 15.063351 | [10.092818, 21.307856] |
| BJ-LH minus BJ | game3 | -12.458178 | [-22.480602, -4.745875] |
| BJ-LH minus BJ-L | zero_mean_pred | -2.253687 | [-4.414572, -0.600725] |
| BJ-LH minus BJ-R | zero_mean_pred | -3.599873 | [-12.618864, 0.539803] |
| BJ-LH minus BJ | zero_mean_pred | 4.914288 | [0.417974, 11.772411] |
| BJ-LH minus BJ-L | positive_mae | 9.863973 | [5.103016, 15.253151] |
| BJ-LH minus BJ-R | positive_mae | 10.114191 | [5.708350, 14.946090] |
| BJ-LH minus BJ | positive_mae | -22.932666 | [-35.395687, -13.050759] |

Intervals are conditional on one seed. Signed bias is directional. These observations do not establish a causal mechanism.

[Gates](gates.csv) · [Empty scenes](empty_images.csv) · [Strata](strata.csv) · [Training](training.md)

Retain all outcomes and stop for review. No model replacement or additional runs.
