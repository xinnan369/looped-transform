# LC-009B frozen protocol

The candidate is `S4-shift-768-LN-HQR-PRS`, seed 42, stacked on the accepted HQR result `a28cbd8d37fdaae22939ae49f9a92f82003eae3a`. Use the cached ShanghaiTech B 360/40 train/internal-validation split, native 768 px batch-two training in BF16 and 512 px validation tiles with 128 px overlap. Keep 40 epochs × 180 updates, original augmentation, AdamW, warmup cosine, EMA 0.99, and original count and localization conventions. Only one formal attempt is in scope, at most 1,800 charged seconds, zero retries and downloads. [Issue #59](https://github.com/xinnan369/looped-transform/issues/59) · [Parent technical review](https://github.com/xinnan369/looped-transform/pull/58#pullrequestreview-6123652282)

Freeze the E36–40 overall EMA final endpoint and E31–35 original final loss reference. All seven conditions must pass.

| Measure | Boundary |
| --- | ---: |
| MAE | ≤ 18.155 |
| RMSE | ≤ 23.222588272729265 |
| Raw p-only nAP | > 0.3512938785239617 |
| FP | < 1730 |
| FN | < 1224.8 |
| Sample MAE CV | < 0.04555234370687862 |
| Absolute drift of original final binary plus regression loss | ≤ 0.03 |

Raw candidates use p > 0.05. Owned counting uses p > 0.30. The original ten distance thresholds, tie order, matcher and EMA validation stages are fixed. Report the original final, HQR total final and PRS total final losses and all three drifts. The latter two are diagnostic. A pass is single-seed evidence on internal validation against historical runs. A failed gate or partial run stops with available evidence. A pass also stops for owner decision.

The formal Shared-2 aux+EMA baseline and prior negative decisions remain in force. CPU freeze covers generated fixtures and local metadata/hashes only. Exact-head technical review and an exact-scope owner record are required to use the single-attempt launcher.
