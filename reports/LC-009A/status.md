# LC-009A status

**CPU_FREEZE_READY_FOR_REVIEW / GPU_NOT_RUN.** HQR implements one integrated candidate with native-anchored final coordinates and train-only history-aware hard-background ranking. It adds 788 parameters for 1,599,706 total. All 93 original S768-LN tensors and the post-init RNG matched. The original binary p and output semantics are preserved. [Design](design.md) · [Audit](initialization_audit.json)

The clean audit matched 40 epochs against seven historical arms and verified 280 candidate files without replay. The conditional resource forecast is 1,604 seconds against 1,800 seconds. The final-only path adds a fusion read and 35.35% dense arithmetic versus LN/U768. CPU preparation recorded zero GPU time, probes, real-image forwards, optimizer updates, replays and downloads. [Resource plan](resource_plan.md) · [Tests](test_results.md)

The stronger U768 criteria are frozen at source `5c427e1e68647852416e62d075c91ec3a2afda66`. Prior negative results, LC-008F `STOP` and the formal Shared-2 baseline are preserved. Technical acceptance and separate authorization precede the one HQR GPU attempt. [Protocol](protocol.md) · [Frozen hashes](freeze_manifest.json)
