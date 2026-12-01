# LC-009E frozen protocol

QP-LCU is enabled only on the HQR training objective. The exact parent is 05e035954497539a7cb06a7a0f97ec7bc14bb00f. Preserve LC-009D STOP_LCU_PROPOSAL, earlier negative outcomes and the formal Shared-2 aux+EMA baseline. [Issue #65](https://github.com/xinnan369/looped-transform/issues/65) · [Parent technical review](https://github.com/xinnan369/looped-transform/pull/64#pullrequestreview-6127531484)

CPU review uses generated tensors and retained local metadata. Formal execution requires acceptance of the exact draft head and a separately scoped owner record. The one authorized configuration would be seed 42 on RTX 3090 BF16, native 768 batch two, original 360/40 ShanghaiTech B internal split, validation tiles 512 with overlap 128, 40 epochs and 7,200 updates with original AdamW, schedule and EMA 0.99. The one-attempt budget is 1,800 charged seconds, zero additional downloads, retries or disposable updates. The launch rule measures physical headroom of at least 4 GiB.

| E36–40 EMA final metric | Frozen gate |
| --- | ---: |
| MAE | ≤18.155 |
| RMSE | ≤23.222588272729265 |
| Raw p-only nAP | >0.3512938785239617 |
| Owned FP | <1730 |
| Owned FN | <1224.8 |
| Sample MAE CV | <0.04555234370687862 |
| Absolute original final binary plus regression drift | ≤0.03 from E31–35 to E36–40 |
| High-density owned FN | ≤726.4 |

Preserve strict raw p > .05, owned p > .30 and the original matcher and ten deltas. Report all three final objective drifts, high-density raw nAP against HQR 0.3272539384336135, strict-delta AP and late-loop retention. Any outcome ends this one attempt. [Launch plan](../../configs/lc009e_launch.json)
