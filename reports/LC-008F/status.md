# LC-008F status

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW / STOP.** The single RTX 3090 attempt completed 40 epochs and 7,200 updates in 17m15s. E36–40 EMA final MAE was 21.890 and p-only nAP was 0.345507. MAE, nAP, absolute final loss drift, RMSE and FP missed the frozen gates. The research line closes under the original stop rule. [Run report](training_results.md) · [Decision](training_results/decision.json) · [Authorization](execution_authorization.md)

LCPR adds 788 zero-initialized parameters for 1,599,706 total. All 93 original S768-LN tensors and the post-initialization Torch RNG matched. CPU preflight matched the 40-epoch crop/order/LR exposure and verified 240 local historical candidate files. The run used zero downloads. [Design](design.md) · [Initialization audit](initialization_audit.json) · [Resource plan](resource_plan.md)

The run executed at verified head `e7acf12a6bc46c4f897e3c018eb3f8ea0914de4f`. The formal Shared-2 baseline, LC-008A2 `NONE` and the prior negative results remain documented. [Protocol](protocol.md) · [Archive index](training_results/index.json)
