# LC-014A · SHA development results

**COMPLETE / READY_FOR_REVIEW**. Execution commit $Revision. Training process exit code 0.

| Arm | E40 EMA MAE | RMSE | Local nAP | GAME(0) | GAME(1) | GAME(2) | GAME(3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 196.933 | 308.617 | 0.194405 | 196.933 | 216.400 | 235.800 | 266.733 |
| B | 192.900 | 287.054 | 0.190003 | 192.900 | 211.300 | 227.100 | 253.633 |
| C | 183.700 | 279.714 | 0.195089 | 183.700 | 202.033 | 221.033 | 251.167 |
| D | 182.100 | 271.058 | 0.194385 | 182.100 | 202.233 | 220.567 | 247.167 |

Fixed decision gates. C improves on A: True. C beats D: False. Intervention promising: False. These estimates are exploratory and conditional on one seed and the same 30 validation images.

[Density groups and E40 metrics](results/e40_metrics.csv) · [Paired bootstrap contrasts](results/paired_bootstrap.csv) · [E36–40 means](results/e36_40_means.csv)

[Archive index](results/evidence.json) · [Execution log](results/training.log.gz) · [Frozen protocol](protocol.md)
