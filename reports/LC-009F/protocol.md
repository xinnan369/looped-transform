# LC-009F frozen CPU and single-run protocol

Base exact LC-009E result e5e7e9dc49034538e111b17750acc6e107597899. Verify the original manifest, weight, state, full-image training spacing and all 40 exposure rows. Bind the retained QP-LCU E40 ledger and checkpoint against its published index and seal. CPU preparation covers synthetic tensors and retained local metadata. The conditional single fit needs technical acceptance at the exact draft head and the recorded owner execution scope. [Issue #67](https://github.com/xinnan369/looped-transform/issues/67) · [Parent technical review](https://github.com/xinnan369/looped-transform/pull/66#pullrequestreview-6131989121)

Use one fresh seed-42 RTX 3090 BF16 run, native 768 batch two, original 360/40 ShanghaiTech B internal cohort, eval tiles 512 overlap 128, AdamW, original schedule, EMA .99 and fixed 40×180 updates. Use the inherited strict raw p > .05, owned p > .30 and ten-delta evaluator. Physical free headroom is at least 4 GiB. Bound one attempt at 1,800 charged seconds with zero retries, downloads or disposable steps.

| E36–40 EMA final metric | Frozen boundary |
| --- | ---: |
| MAE | ≤18.155 |
| RMSE | ≤23.222588272729265 |
| Raw p-only nAP | >0.3512938785239617 |
| Owned FP | <1730 |
| Owned FN | <1224.8 |
| Sample MAE CV | <0.04555234370687862 |
| Absolute original final loss drift | ≤.03 |
| High-density owned FN | ≤726.4 |

Compare QP-LCU MAE, FP and CV in the same late window as preservation diagnostics. All outcomes end at STOP. Preserve the formal Shared-2 aux+EMA baseline and all previous negative outcomes. [Launch plan](../../configs/lc009f_launch.json)
