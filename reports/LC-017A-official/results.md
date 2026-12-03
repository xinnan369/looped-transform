# LC-017A · SHB official evaluation

**COMPLETE / READY_FOR_REVIEW**. F4, V4, V2 and V3 each use one official sweep of the same 316 images. A and U reuse 632 historical predictions.

Primary V4/F4 joint point-estimate gate: **NO JOINT WIN**. F4/V4 beating historical U on all three primary metrics: none.

| Arm | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F4 | 20.170886 | 28.028354 | 20.275316 | 28.129841 | 20.275316 | 26.066456 | 33.819620 | 45.553797 | 0.353603 |
| V4 | 21.107595 | 29.305462 | 21.212025 | 29.418467 | 21.212025 | 26.553797 | 34.851266 | 46.199367 | 0.352508 |
| V2 | 21.765823 | 29.590881 | 21.882911 | 29.716115 | 21.882911 | 27.155063 | 35.294304 | 46.674051 | 0.348180 |
| V3 | 21.797468 | 30.068171 | 21.920886 | 30.206096 | 21.920886 | 27.313291 | 35.395570 | 46.218354 | 0.352631 |
| A | 21.012658 | 29.106526 | 21.129747 | 29.230370 | 21.129747 | 26.889241 | 34.351266 | 45.990506 | 0.353881 |
| U | 19.905063 | 27.004336 | 20.015823 | 27.082679 | 20.015823 | 25.015823 | 32.591772 | 44.579114 | 0.354199 |

Original counts use 39,208 GT. Cleaned counts and GAME remove 87 OOB points. Original GAME(1–3) are unavailable. Local nAP is the project's pooled raw-pool AP on cleaned GT.

| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |
|---|---:|---:|---:|
| V4-F4 | +0.93671 [-0.21527, +2.01907] | +1.27711 [-0.44996, +3.04673] | -0.00110 [-0.00332, +0.00121] |
| F4-A | -0.84177 [-1.73434, +0.05388] | -1.07817 [-2.43104, +0.14057] | -0.00028 [-0.00209, +0.00150] |
| F4-U | +0.26582 [-0.94304, +1.46210] | +1.02402 [-0.55249, +2.77298] | -0.00060 [-0.00375, +0.00244] |
| V4-A | +0.09494 [-0.99715, +1.17745] | +0.19894 [-1.25107, +1.66489] | -0.00137 [-0.00345, +0.00081] |
| V4-U | +1.20253 [-0.06653, +2.55696] | +2.30113 [+0.30444, +4.61839] | -0.00169 [-0.00459, +0.00114] |
| V2-V4 | +0.65823 [-0.23734, +1.53489] | +0.28542 [-1.41344, +1.97916] | -0.00433 [-0.00548, -0.00323] |
| V3-V4 | +0.68987 [+0.13908, +1.24367] | +0.76271 [+0.06769, +1.45813] | +0.00012 [-0.00049, +0.00073] |

| Model | Params | Nominal final-only FLOPs 512 | Nominal FLOPs all-stage readouts | New sweep seconds |
|---|---:|---:|---:|---:|
| F4 | 1,639,258 | 55,690,706,944 | 84,769,816,576 | 26.92 |
| V4 | 1,639,258 | 55,690,706,944 | 84,769,816,576 | 25.88 |
| V2 | 1,639,258 | 47,665,799,168 | 47,678,382,080 | 21.82 |
| V3 | 1,639,258 | 51,491,082,240 | 66,036,928,512 | 23.48 |
| A | 1,599,706 | 55,690,395,648 | 84,769,505,280 | historical |
| U | 2,931,206 | 41,144,025,088 | 84,743,815,168 | historical |

Each all-stage diagnostic decodes each executed call (2 for V2, 3 for V3, 4 for the other rows). Final-only HQR also decodes midpoint geometry. Sweep times describe this session.

F and V match updates and crop exposure, with different realized training FLOPs. V2 and V3 are fixed secondary comparisons. Intervals use 2,000 paired image resamples, seed 2000, with pooled AP recomputed for each draw. SHB has already been used for architecture screening. These intervals quantify image-sampling variation for one training seed. SHA remains sealed.

[Density, bias, TP/FP/FN and metrics](results/official_metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · [Freeze](freeze.json) · [Native SHA-256 inventory](results/evidence.json)
