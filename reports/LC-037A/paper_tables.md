# LC-037A · Paper tables from archived experiments

All model rows use the original seed-42 E80 checkpoints. MAE and RMSE use original count labels. GAME(3) uses cleaned points.
SHA BJ is the historical full-dual scored graph. SHB and NWPU BJ were scored with the density head deployed. Pruning conclusions come from the separate LC-037A parity sweep.

## B-Aux (BJ) main results

| Protocol | N | MAE | RMSE | GAME(3) |
| --- | ---: | ---: | ---: | ---: |
| SHA official test | 182 | 73.47 | 123.28 | 127.15 |
| SHB official test | 316 | 12.51 | 24.14 | 37.07 |
| NWPU-trained public dev val | 500 | 107.88 | 552.74 | 135.61 |
| SHA→NWPU zero-shot public val | 500 | 544.74 | 855.71 | 622.74 |

## Matched sharing × auxiliary supervision

BD and UD use density supervision. BJ and UJ also receive point supervision. B shares the core and U uses four independent cores. The cross-domain rows reuse SHA checkpoints on NWPU public validation.

| Protocol | Arm | MAE | RMSE | GAME(3) |
| --- | --- | ---: | ---: | ---: |
| SHA official test | BD | 79.60 | 127.67 | 135.53 |
| SHA official test | UD | 78.87 | 128.26 | 134.49 |
| SHA official test | BJ | 73.47 | 123.28 | 127.15 |
| SHA official test | UJ | 74.45 | 120.58 | 126.27 |
| SHB official test | BD | 9.95 | 18.13 | 32.60 |
| SHB official test | UD | 10.03 | 18.61 | 32.70 |
| SHB official test | BJ | 12.51 | 24.14 | 37.07 |
| SHB official test | UJ | 14.40 | 28.18 | 39.24 |
| NWPU-trained public dev val | BD | 249.51 | 865.31 | 280.30 |
| NWPU-trained public dev val | UD | 332.48 | 958.36 | 352.73 |
| NWPU-trained public dev val | BJ | 107.88 | 552.74 | 135.61 |
| NWPU-trained public dev val | UJ | 98.38 | 533.69 | 125.04 |
| SHA→NWPU zero-shot public val | BD | 636.24 | 967.97 | 719.54 |
| SHA→NWPU zero-shot public val | UD | 596.02 | 936.56 | 683.30 |
| SHA→NWPU zero-shot public val | BJ | 544.74 | 855.71 | 622.74 |
| SHA→NWPU zero-shot public val | UJ | 596.41 | 910.62 | 675.93 |

## NWPU-trained official hidden test

CrowdBenchmark export with owner-confirmed order. Platform labels are retained and these aggregates have no paired hidden-test uncertainty estimate.

| Arm | SID | O_MAE | O_MSE | O_NAE |
| --- | ---: | ---: | ---: | ---: |
| BD | 3587 | 303.027 | 944.63 | 0.550072 |
| BJ | 3588 | 159.721 | 623.789 | 0.310912 |
| UD | 3589 | 374.265 | 1017.88 | 0.763964 |
| UJ | 3590 | 145.191 | 587.45 | 0.289423 |

These observations are mixed. BJ improves SHA MAE against BD and UJ; BJ has worse SHB MAE than BD, and worse official NWPU hidden-test scores than UJ. The SHA→NWPU zero-shot release is a separate evaluation protocol.
