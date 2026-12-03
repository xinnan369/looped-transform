# LC-014B · SHA scale diversity results

**COMPLETE / READY_FOR_REVIEW**. Execution commit f89df83c8e1d70e699acd75d57ea73b04046fd26. Training exit status 0.

| Arm | Source | E40 EMA MAE | RMSE | Local nAP | GAME(0) | GAME(1) | GAME(2) | GAME(3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S | current | 252.533 | 385.060 | 0.176600 | 252.533 | 270.400 | 285.067 | 311.800 |
| U | current | 224.667 | 321.926 | 0.175731 | 224.667 | 244.400 | 258.867 | 280.800 |
| A | historical | 196.933 | 308.617 | 0.194405 | 196.933 | 216.400 | 235.800 | 266.733 |
| B | historical | 192.900 | 287.054 | 0.190003 | 192.900 | 211.300 | 227.100 | 253.633 |

Pre-registered disposition **FAIL / STOP**. S improved on A under the full criterion: False. S beat U under the full criterion: False.

The 95% paired intervals are conditional on this 30-image SHA internal validation cohort and a single training seed. A/B are historical controls. No official test evaluation ran.

- Monotonic seconds, S / U / queue: 1118.795 / 1042.471 / 2161.291. Calendar elapsed seconds: 2178.
- The process monotonic clock measures the queue after launch guards. The calendar clock spans the native worker startup and can be corrected by the host. Any residual difference is retained as a clock discrepancy and is not used to claim throughput.

[E40 and density groups](results/e40_metrics.csv) · [Paired bootstrap](results/paired_bootstrap.csv) · [E36–40 means](results/e36_40_means.csv) · [Scale exposure](results/scale_exposure.csv)

[Archive index](results/evidence.json) · [Execution log](results/training.log.gz) · [Frozen protocol](protocol.md)
