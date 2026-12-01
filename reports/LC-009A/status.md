# LC-009A status

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW / STOP.** One RTX 3090 attempt completed 40 epochs and 7,200 updates in 17m15s. E36–40 EMA MAE was 18.155 and RMSE was 23.223, both meeting the frozen gates. Raw p-only nAP was 0.346201. nAP, FP, FN, the strict U768 CV check and original loss drift missed their joint thresholds. [Run report](training_results.md) · [Decision](training_results/decision.json) · [Authorization](execution_authorization.md)

HQR adds 788 parameters for 1,599,706 total. All 93 original S768-LN tensors and the post-init RNG matched. CPU preflight matched 40 epochs against seven historical arms and verified 280 candidate files. The run used zero downloads. [Design](design.md) · [Initialization audit](initialization_audit.json) · [Resources](resource_plan.md)

HQR executed at the reviewed head `46e9267cc2ef2f6296adc662dbecbf7f9f27c3f8`. This attempt stops under its frozen decision, alongside LC-008F `STOP` and the formal Shared-2 baseline. [Protocol](protocol.md) · [Archive index](training_results/index.json)
