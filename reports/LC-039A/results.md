# LC-039A · Native tile comparison

**READY_FOR_REVIEW**

All cohorts are development observations. Negative paired MAE changes indicate improvement.

| Domain | Tile | MAE | RMSE | Bias | ΔMAE | Relative | 95% paired interval | Improved images |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SHA | 512 | 73.4675 | 123.2790 | -18.9766 | — | — | — | — |
| SHA | 768 | 71.9231 | 115.8148 | -8.5668 | -1.5444 | -2.10% | [-5.1392, +1.7759] | 47.8% |
| SHA | 1024 | 71.4751 | 114.2746 | -7.2438 | -1.9924 | -2.71% | [-6.1669, +1.7471] | 48.9% |
| SHB | 512 | 12.5116 | 24.1448 | -8.6483 | — | — | — | — |
| SHB | 768 | 10.0074 | 17.3318 | -5.0255 | -2.5042 | -20.02% | [-3.4787, -1.6317] | 58.2% |
| SHB | 1024 | 9.4581 | 14.4111 | +1.4483 | -3.0535 | -24.41% | [-4.9985, -1.2838] | 49.4% |
| NWPU | 512 | 107.8844 | 552.7411 | -97.9639 | — | — | — | — |
| NWPU | 768 | 110.3100 | 556.5884 | -99.8312 | +2.4255 | +2.25% | [+0.8750, +3.9513] | 34.2% |
| NWPU | 1024 | 113.2195 | 560.3819 | -102.7959 | +5.3351 | +4.95% | [+2.9440, +7.4657] | 29.8% |

## Decision

768 misses the registered threshold. Retain the 512 primary protocol.
1024 remains exploratory. The paper results stay fixed. Intervals describe image sampling conditional on seed 42.

## Replay and subsets

- SHA 512 replay. Maximum absolute difference 0, bitwise agreement 100.000%, ΔMAE 0, ΔRMSE 0.
- SHB 512 replay. Maximum absolute difference 0, bitwise agreement 100.000%, ΔMAE 0, ΔRMSE 0.
- SHB high (107), 768 vs 512. MAE 18.840 vs 26.545.
- SHB high (107), 1024 vs 512. MAE 16.196 vs 26.545.
- NWPU 512 replay. Maximum absolute difference 0, bitwise agreement 100.000%, ΔMAE 0, ΔRMSE 0.
- NWPU empty-scene mean prediction (35), 768 vs 512. 3.504 vs 3.963.
- NWPU extreme cases’ contribution to overall MAE (5), 768 vs 512. 38.523 vs 38.652.
- NWPU MAE excluding the five extreme cases (495), 768 vs 512. 72.512 vs 69.932.
- NWPU empty-scene mean prediction (35), 1024 vs 512. 3.212 vs 3.963.
- NWPU extreme cases’ contribution to overall MAE (5), 1024 vs 512. 38.394 vs 38.652.
- NWPU MAE excluding the five extreme cases (495), 1024 vs 512. 75.581 vs 69.932.

## Resource trade-offs

| Domain | Tile | Padded images | Processed MP | Median ms | P95 ms | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| SHA | 512 | 72 | 207.1 | 54.2 | 75.4 | 0.21 |
| SHB | 512 | 0 | 497.0 | 61.3 | 82.3 | 0.21 |
| NWPU | 512 | 3 | 7956.9 | 463.0 | 1752.3 | 0.21 |
| SHA | 768 | 161 | 185.2 | 29.1 | 41.9 | 0.21 |
| SHB | 768 | 0 | 372.8 | 34.4 | 41.2 | 0.21 |
| NWPU | 768 | 6 | 6935.2 | 319.1 | 1133.8 | 0.21 |
| SHA | 1024 | 182 | 190.8 | 21.7 | 27.5 | 0.31 |
| SHB | 1024 | 316 | 331.4 | 24.1 | 27.6 | 0.29 |
| NWPU | 1024 | 20 | 6874.5 | 323.8 | 1118.7 | 0.29 |

SHB has no padding at 512 or 768. All SHB images require padding at 1024. Context, overlap and padding can change together. This design cannot isolate a GroupNorm effect.

[All metrics](metrics.csv) · [Paired intervals](paired_bootstrap.csv) · [Strata](strata.csv) · [Protocol](protocol.md)
