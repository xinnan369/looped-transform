# LC-029A · Fixed versus progressive shared spatial residual

**COMPLETE / READY_FOR_REVIEW**.

B uses archived predictions. F and P add one shared, zero-initialized depthwise kernel. They differ in dilation schedule. Results are separate by dataset.

## SHA

| Arm | MAE | RMSE | MSE | Bias | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 79.595249 | 127.670866 | 16299.849953 | 2.698935 | 79.634443 | 90.390585 | 106.795442 | 135.530211 |
| P | 80.178084 | 126.610069 | 16030.109596 | 1.821329 | 80.211669 | 90.169731 | 106.152553 | 135.225675 |
| F | 80.110716 | 127.495515 | 16255.106347 | 5.695818 | 80.165564 | 91.240976 | 107.024769 | 136.228502 |

| Contrast | Metric | Difference | Nominal 95% CI |
|---|---|---:|---:|
| P-B | mae | +0.582835 | [-1.551056, +2.854784] |
| P-B | rmse | -1.060797 | [-4.482055, +3.056232] |
| P-B | bias | -0.877606 | [-3.326696, +1.390894] |
| P-B | GAME0 | +0.577226 | [-1.550305, +2.847415] |
| P-B | GAME1 | -0.220854 | [-2.334726, +2.004713] |
| P-B | GAME2 | -0.642888 | [-2.569417, +1.388769] |
| P-B | GAME3 | -0.304536 | [-1.892758, +1.362732] |
| P-F | mae | +0.067368 | [-2.102107, +2.392680] |
| P-F | rmse | -0.885446 | [-3.445773, +1.631288] |
| P-F | bias | -3.874489 | [-6.160204, -1.667125] |
| P-F | GAME0 | +0.046105 | [-2.146696, +2.359114] |
| P-F | GAME1 | -1.071244 | [-2.982724, +0.815340] |
| P-F | GAME2 | -0.872216 | [-2.704777, +0.914203] |
| P-F | GAME3 | -1.002827 | [-2.570647, +0.410851] |
| F-B | mae | +0.515467 | [-1.571274, +2.677249] |
| F-B | rmse | -0.175351 | [-3.645786, +3.694718] |
| F-B | bias | +2.996882 | [+0.866999, +5.155845] |
| F-B | GAME0 | +0.531121 | [-1.555617, +2.715108] |
| F-B | GAME1 | +0.850391 | [-1.029550, +2.784175] |
| F-B | GAME2 | +0.229328 | [-1.540222, +2.015596] |
| F-B | GAME3 | +0.698291 | [-0.915297, +2.361471] |

P improves both count point estimates versus **neither control**.

[SHA strata](./SHA/results/metrics.csv) · [Per-image](./SHA/results/per_image.csv) · [Paired intervals](./SHA/results/paired_bootstrap.csv) · [Resources](./SHA/results/resources.json)

## SHB

| Arm | MAE | RMSE | MSE | Bias | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 9.946208 | 18.127997 | 328.624280 | -2.470546 | 9.914176 | 15.087507 | 20.905879 | 32.599061 |
| P | 9.933113 | 18.749446 | 351.541732 | -2.658926 | 9.923941 | 15.054792 | 21.010118 | 32.607409 |
| F | 9.945229 | 18.536496 | 343.601693 | -2.301287 | 9.928704 | 15.079542 | 21.049160 | 32.659468 |

| Contrast | Metric | Difference | Nominal 95% CI |
|---|---|---:|---:|
| P-B | mae | -0.013096 | [-0.293369, +0.276968] |
| P-B | rmse | +0.621449 | [+0.131467, +1.088969] |
| P-B | bias | -0.188380 | [-0.498866, +0.106094] |
| P-B | GAME0 | +0.009765 | [-0.271370, +0.300828] |
| P-B | GAME1 | -0.032716 | [-0.324550, +0.244089] |
| P-B | GAME2 | +0.104238 | [-0.194457, +0.389784] |
| P-B | GAME3 | +0.008348 | [-0.260609, +0.269227] |
| P-F | mae | -0.012117 | [-0.243458, +0.214574] |
| P-F | rmse | +0.212950 | [-0.335076, +0.796807] |
| P-F | bias | -0.357639 | [-0.593971, -0.129426] |
| P-F | GAME0 | -0.004763 | [-0.241982, +0.224925] |
| P-F | GAME1 | -0.024751 | [-0.252064, +0.193023] |
| P-F | GAME2 | -0.039042 | [-0.265306, +0.206711] |
| P-F | GAME3 | -0.052059 | [-0.282711, +0.180516] |
| F-B | mae | -0.000979 | [-0.284535, +0.283894] |
| F-B | rmse | +0.408499 | [-0.227209, +1.057749] |
| F-B | bias | +0.169259 | [-0.143971, +0.453439] |
| F-B | GAME0 | +0.014528 | [-0.272880, +0.308723] |
| F-B | GAME1 | -0.007965 | [-0.306863, +0.291838] |
| F-B | GAME2 | +0.143280 | [-0.141405, +0.399566] |
| F-B | GAME3 | +0.060407 | [-0.197771, +0.318737] |

P improves both count point estimates versus **neither control**.

[SHB strata](./SHB/results/metrics.csv) · [Per-image](./SHB/results/per_image.csv) · [Paired intervals](./SHB/results/paired_bootstrap.csv) · [Resources](./SHB/results/resources.json)

F and P have 1,639,233 parameters and 40,420,818,944 nominal dense FLOPs per final 512-pixel tile.
Intervals are conditional on one training seed and 2,000 paired image resamples at seed 2000.
Both official datasets have been observed. No follow-up run is launched.

[Training](training.md) · [Frozen protocol](freeze.json) · [SHA-256 inventory](evidence.json)
