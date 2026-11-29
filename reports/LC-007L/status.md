# LC-007L status

`COMPLETE / READY_FOR_REVIEW`

Issue #39 freezes one seed-42 S4-shift-768-LN run on accepted PR #38 result `0b07826eb17fb0e3389126e2a6e27fc810f7e028`. CPU preflight reproduced historical S768 initialization and matched all 40 actual S768 and U768 crop records. The two historical crop joint gates and the historical sharing gate retain their failed outcomes. Shared-2 aux+EMA remains the formal baseline. [PR #38 acceptance](https://github.com/xinnan369/looped-transform/pull/38#pullrequestreview-6096762049)

The owner directed direct launch of the exact single run. It started at 07:03:28 Asia/Shanghai on 2026-11-29 using execution commit `1c594bd356909022fee9d0bf6fc8ee4235e1f2c8`. PR #40 had no independent review at launch, as recorded in the local authorization. Config, training recipe and resource limits match the CPU freeze. [Protocol](protocol.md) · [Initialization and exposure](initialization_audit.json) · [Tests](test_results.md) · [Resource plan](resource_plan.md)

The queue completed at 07:17:38 and passed CPU archival. The model reduced MAE relative to both references and missed both local nAP targets, with the loss-change guard also failing. Both joint decisions remain fail. [Result and diagnostics](training_results/README.md) · [Resource audit](training_results/resource_audit.md)
