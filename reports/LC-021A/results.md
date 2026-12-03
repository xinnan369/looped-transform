# LC-021A · Full-train SHB official evaluation

**COMPLETE / READY_FOR_REVIEW**. A, B, C, D and U each trained on the same 400 official SHB training images for 8,000 updates with zero validation sweeps. The fixed E40 EMA plus live BN checkpoints then each scored the same 316 official images once. The count threshold >.31 was transferred prospectively from LC-020A and the raw AP floor stayed >.05. These screening results do not confirm unseen-dataset generalization.

Official evaluator commit `367871703da4ca1f0e7779d80afcf49f7338cebd`. 1,580 model-image traversals.

| Model | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 17.784810 | 28.900418 | 17.787975 | 28.854447 | 17.787975 | 22.939873 | 30.237342 | 41.699367 | 0.356013 |
| B | 16.667722 | 25.704935 | 16.715190 | 25.706227 | 16.715190 | 21.981013 | 29.993671 | 42.145570 | 0.352932 |
| C | 16.955696 | 29.610552 | 16.958861 | 29.568254 | 16.958861 | 22.389241 | 30.382911 | 41.819620 | 0.355767 |
| D | 16.613924 | 26.643331 | 16.636076 | 26.607258 | 16.636076 | 21.965190 | 29.895570 | 41.629747 | 0.351464 |
| U | 17.142405 | 28.787689 | 17.170886 | 28.725567 | 17.170886 | 21.860759 | 29.284810 | 40.639241 | 0.357209 |

Three-metric point-estimate Pareto frontier: **B, C, D, U**. Shared configurations with lower MAE and RMSE and higher nAP than U: **none**.

| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |
|---|---:|---:|---:|
| B-A | -1.117089 [-2.221677, -0.072627] | -3.195484 [-5.467183, -0.959144] | -0.003081 [-0.005648, -0.000366] |
| C-A | -0.829114 [-1.683544, +0.069858] | +0.710134 [-0.617693, +2.135804] | -0.000246 [-0.002332, +0.001882] |
| D-B | -0.053797 [-0.971598, +0.936788] | +0.938396 [-0.767773, +2.899798] | -0.001468 [-0.003603, +0.000701] |
| D-C | -0.341772 [-1.651978, +0.905142] | -2.967221 [-5.374418, -0.570567] | -0.004303 [-0.006704, -0.001616] |
| D-A | -1.170886 [-2.291218, -0.117089] | -2.257087 [-4.051098, -0.448486] | -0.004549 [-0.007130, -0.001886] |
| D-B-C+A | +0.775316 [-0.481487, +2.069620] | +0.228262 [-2.026481, +2.708286] | -0.001222 [-0.004262, +0.001816] |
| marginal_remove_shift | -0.729430 [-1.742366, +0.243750] | -3.081352 [-5.008185, -0.993607] | -0.003692 [-0.005784, -0.001450] |
| marginal_remove_HQR | -0.441456 [-1.061748, +0.196242] | +0.824265 [-0.289926, +1.885419] | -0.000857 [-0.002397, +0.000663] |
| A-U | +0.642405 [-0.557041, +1.756408] | +0.112730 [-1.717581, +1.772972] | -0.001195 [-0.004405, +0.001789] |
| B-U | -0.474684 [-1.917801, +0.889241] | -3.082754 [-5.889506, -0.330534] | -0.004276 [-0.007309, -0.001359] |
| C-U | -0.186709 [-1.256725, +0.841851] | +0.822864 [-0.853050, +2.615468] | -0.001442 [-0.004397, +0.001482] |
| D-U | -0.528481 [-1.851424, +0.810206] | -2.144358 [-4.614606, +0.061927] | -0.005745 [-0.008912, -0.002569] |

| Model | Parameters | Final-only FLOPs, 512 tile | Midpoint/final FLOPs | Four-readout FLOPs |
|---|---:|---:|---:|---:|
| A | 1,639,258 | 55,690,706,944 | 55,703,289,856 | 84,769,816,576 |
| B | 1,639,258 | 54,942,023,680 | 54,954,606,592 | 84,021,133,312 |
| C | 1,638,470 | 41,144,336,384 | 55,677,599,744 | 84,744,126,464 |
| D | 1,638,470 | 40,395,653,120 | 54,928,916,480 | 83,995,443,200 |
| U | 2,931,206 | 41,144,025,088 | 55,677,288,448 | 84,743,815,168 |

| Model | High-density global MSE contribution | TP | FP | FN | Duplicate FP | Near-localization FP | Background FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 694.898734 | 15672 | 7566 | 8800 | 5677 | 1601 | 288 |
| B | 511.579114 | 15904 | 8135 | 8568 | 6152 | 1692 | 291 |
| C | 757.569620 | 15580 | 7420 | 8892 | 5501 | 1606 | 313 |
| D | 565.085443 | 15858 | 7947 | 8614 | 5916 | 1731 | 300 |
| U | 704.518987 | 15440 | 7094 | 9032 | 5196 | 1585 | 313 |

Original counts use 39,208 labels. Cleaned metrics and GAME exclude the 87 audited out-of-frame points. Original spatial GAME(1–3) are unavailable on images with out-of-frame GT. Local nAP pools the raw candidate order and uses cleaned GT. The bootstrap resamples paired images 2,000 times with seed 2000, recalculating pooled AP for each draw. Confidence intervals are nominal, with no multiple-comparison adjustment and one training seed.

A–D form the matched 2×2 factorial. U also differs in time-gating, LoopNorm, HQR and QP-LCU. The older 360-train experiments have different data exposure. FLOPs describe the stated readout scope, without a speed claim. The 182-image SHA official set remains sealed. Architecture selection is reserved for owner review.

[Training archive](training/evidence.json) · [Evaluation freeze](evaluation_freeze.json) · [Grouped metrics](results/official_metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · [FP and MSE decomposition](results/official_density_decomposition.csv) · [Native inventory](results/evidence.json)
