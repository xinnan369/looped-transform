# LC-022A · F4-B versus U4 on official SHA

**COMPLETE / READY_FOR_REVIEW**.

Both models trained from the cached ImageNet initialization on the same 299 retained SHA training images.
The approved exclusion removed train/IMG_121. The official 182-image test set retained test/IMG_98.
Each model completed 6,000 updates with zero validation sweeps. Each fixed E40 EMA + live BN endpoint
scored the official images once. This is independent SHA training. Prior work audited official labels and ran
internal SHA pilots. See the exposure audit for the scope of available historical evidence.

Evaluator revision `06a0f79cf6985bf90c30ab15790bc4227d259ab6`. Recorded 364 model-image traversals.

| Model | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 165.164835 | 245.856699 | 60445.516484 | 164.626374 | 245.281628 | 164.626374 | 177.208791 | 186.857143 | 207.274725 | 0.223645 |
| U | 147.983516 | 241.236865 | 58195.225275 | 147.609890 | 240.722687 | 147.609890 | 165.181319 | 176.708791 | 200.258242 | 0.223754 |

B has lower original MAE and RMSE at the point estimate **no**.
B has higher pooled local nAP at the point estimate **no**.

| B minus U | Difference | Nominal 95% CI |
|---|---:|---:|
| official_mae | +17.181319 | [+8.537225, +25.676786] |
| official_rmse | +4.619834 | [-9.622820, +20.510352] |
| local_nap | -0.000108 | [-0.003586, +0.003455] |

| Model | Parameters | Final-only FLOPs, 512 tile | Midpoint/final FLOPs |
|---|---:|---:|---:|
| B | 1,639,258 | 54,942,023,680 | 54,954,606,592 |
| U | 2,931,206 | 41,144,025,088 | 55,677,288,448 |

| Model | High-density SSE / 182 | TP | FP | FN | Duplicate FP | Near-localization FP | Background FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 38944.230769 | 17688 | 9362 | 21218 | 5358 | 3674 | 330 |
| U | 41019.857143 | 17799 | 9281 | 21107 | 5114 | 3853 | 314 |

Original counts use 78,970 labels. Clean metrics and GAME use 78,862 labels, omitting 108
out-of-frame annotations. Original spatial GAME is undefined for those annotations. Pooled local nAP
uses cleaned GT and the raw candidate order. Count >.31 and raw >.05 were fixed before evaluation.
The paired bootstrap uses 2,000 resamples with seed 2000 and recomputes pooled AP per draw.
Intervals quantify paired image sampling under a single training seed. B and U differ in several architectural choices.

For historical SHB context only, B and U scored 16.667722/25.704935/.352932 and 17.142405/28.787689/.357209
respectively on original MAE/RMSE and local nAP.

[Training archive](training/evidence.json) · [Exposure audit](data_audit.json) · [Evaluation freeze](evaluation_freeze.json)
[Grouped metrics](results/official_metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · [FP and MSE decomposition](results/official_density_decomposition.csv) · [Native inventory](results/evidence.json)
