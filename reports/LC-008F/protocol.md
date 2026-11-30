# LC-008F final accuracy screen

The CPU freeze follows Issue #55 and PR #54 result `28ed7d1d6127288d2d44c9a0844e92cbe18cbfbd`, review 6114279373. Earlier S768-LN achieved MAE 18.915 and raw nAP 0.345699052; U768 achieved 19.160 and 0.351293879. LCSR, QACS and DQS missed their respective joint gates. LC-008A2 retains `NONE`; the existing evidence supports ranking and cutoff explanations and does not establish geometry as the main deficit. This screen tests a prospective coordinate-state mechanism. Iterative residual updates are design inspiration. The formal Shared-2 aux+EMA baseline remains in force. [DQS review](https://github.com/xinnan369/looped-transform/pull/54#pullrequestreview-6114279373) · [Design](design.md)

One prospective seed-42 S4-shift-768-LN-LCPR attempt uses native 768 training crops, batch 2 BF16, 512 evaluation tiles with 128 overlap, 360/40 ShanghaiTech B, 40 epochs and 7,200 updates. AdamW, schedule, augmentation, EMA .99 with live BN buffers, binary classification and midpoint/final SmoothL1 objectives follow S768-LN. Preserve p-only AP, raw strict `p > .05`, owned strict `p > .30`, all ten original deltas and stable tie order. The candidate uses no additional loss, threshold selection, seed, dataset, model variant or control rerun. [Recipe](../../configs/lc008f_lcpr.json) · [Launch envelope](../../configs/lc008f_launch.json)

| E36–40 EMA final metric | Frozen gate |
| --- | ---: |
| MAE | ≤18.5852 |
| Raw p-only nAP | >0.3512938785239617 |
| Sample MAE CV | ≤0.10 |
| Absolute relative final loss change from E31–35 to E36–40 | ≤0.03 |
| RMSE | ≤1.03 × 25.973794355869085 |
| Owned FP at δ=.50 | ≤1816.5 |
| Owned FN at δ=.50 | ≤1286.04 |

Report raw improvement checks MAE <18.915 and nAP >0.3512938785239617. Keep the completed historical S768, U768, S768-LN, LCSR, QACS and DQS comparisons, with the single seed and noncontemporaneous cohort limits. The final loss drift uses the original classification plus regression form applied to LCPR coordinates. E40 attribution remains secondary to the joint gate.

**Final stop rule.** The archive always records `next_execution=STOP`. Any failed joint gate or incomplete/invalid execution closes this research line and preserves the negative or partial evidence. Passing all gates records a one-seed result for a separate owner decision. Both branches end this task after one attempt. No automatic retry, replacement mechanism, threshold or stage choice, schedule extension or replication. [Handoff](next_steps.md)
