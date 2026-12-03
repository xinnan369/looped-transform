# LC-016A · SHB development factorial results

**COMPLETE / READY_FOR_REVIEW**. Execution commit 95d0424e351f0213eba09d0f5f42d40644c18842. Exit status 0.

| Arm | E40 EMA MAE | RMSE | Local nAP | GAME(0) | GAME(1) | GAME(2) | GAME(3) | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 17.950 | 23.835 | 0.349971 | 17.950 | 24.200 | 32.300 | 42.950 | 1599706 |
| B | 19.525 | 24.426 | 0.344640 | 19.525 | 24.475 | 33.275 | 43.775 | 1599706 |
| C | 19.025 | 24.767 | 0.347184 | 19.025 | 23.875 | 31.275 | 43.025 | 1598918 |
| D | 18.825 | 23.617 | 0.337557 | 18.825 | 23.275 | 31.175 | 42.675 | 1598918 |
| U768 (historical context) | 19.975 | 26.169 | 0.353257 | — | — | — | — | 2931206 |

**MIXED_OR_FAIL / STOP**. Pareto arms: A, D. Arms improving both A counting metrics without lower nAP: .

| Contrast | Metric | Difference | 95% paired CI |
|---|---|---:|---:|
| B-A | mae | 1.575 | [-2.45062, 5.025] |
| B-A | rmse | 0.59106 | [-4.83158, 5.47074] |
| B-A | local_nap | -0.00533061 | [-0.0108588, -3.3609E-05] |
| C-A | mae | 1.075 | [-2.05063, 3.97562] |
| C-A | rmse | 0.93257 | [-2.90438, 5.50686] |
| C-A | local_nap | -0.00278666 | [-0.00907388, 0.00341271] |
| D-B | mae | -0.7 | [-3.125, 1.8] |
| D-B | rmse | -0.808648 | [-3.93756, 2.21022] |
| D-B | local_nap | -0.00708316 | [-0.0139097, -0.000538112] |
| D-C | mae | -0.2 | [-3.12562, 2.52562] |
| D-C | rmse | -1.15016 | [-4.25159, 1.89675] |
| D-C | local_nap | -0.00962711 | [-0.0163794, -0.00294612] |
| D-A | mae | 0.875 | [-3.35, 4.87562] |
| D-A | rmse | -0.217588 | [-6.25159, 5.34117] |
| D-A | local_nap | -0.0124138 | [-0.0193345, -0.00541587] |
| D-B-C+A | mae | -1.775 | [-5.07563, 2.12562] |
| D-B-C+A | rmse | -1.74122 | [-5.74942, 2.47331] |
| D-B-C+A | local_nap | -0.0042965 | [-0.0119572, 0.00432553] |
| marginal_remove_shift | mae | 0.6875 | [-2.4, 3.28781] |
| marginal_remove_shift | rmse | -0.279549 | [-4.23821, 3.05643] |
| marginal_remove_shift | local_nap | -0.00747886 | [-0.0123547, -0.00294267] |
| marginal_remove_HQR | mae | 0.1875 | [-1.8625, 2.38781] |
| marginal_remove_HQR | rmse | 0.061961 | [-2.77003, 3.3299] |
| marginal_remove_HQR | local_nap | -0.00493491 | [-0.0102371, 0.000148622] |

All effects are conditional on fixed LoopNorm and QP-LCU. Uncertainty is conditional on the repeatedly used SHB development cohort and one seed. An interval crossing zero leaves insufficient evidence of a direction. Both official datasets stayed sealed.

[E40 density and complexity tables](results/e40_metrics.csv) · [Paired contrasts](results/paired_bootstrap.csv) · [E36–40 means](results/e36_40_means.csv)

[Archive hashes](results/evidence.json) · [Raw log](results/training.log.gz) · [Frozen protocol](protocol.md)
