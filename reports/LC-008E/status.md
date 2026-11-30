# LC-008E status

**TRAINING_COMPLETE / JOINT_GATE_FAIL / READY_FOR_REVIEW.** The RTX 3090 finished all 40 epochs and 7,200 updates in 14m50s. E36–40 EMA MAE was 20.285 and p-only nAP was 0.346469. Both missed the frozen gates. Secondary fused nAP was 0.339777. [Run report](training_results.md) · [Decision](training_results/decision.json) · [Execution authorization](execution_authorization.md)

The opt-in DQS final quality head adds 386 zero-initialized parameters for a total of 1,599,304. At initialization, 93 original tensors matched S768-LN, with 65 unique AdamW parameters and FP32 EMA shadows and 30 live BN buffers. CPU preflight matched the 40-epoch exposure and verified 200 retained candidate files. Secondary fused AP reused the original p-floor population and scheduled validation forward. The run used zero downloads. [Initialization audit](initialization_audit.json) · [Loss design](loss_design.md) · [Protocol](protocol.md)

The formal Shared-2 baseline, LC-008A2 `NONE`, and negative LCSR/QACS outcomes remain recorded. [Review handoff](next_steps.md)
