# LC-009A one-candidate screen

Issue #57 authorizes CPU preparation for one HQR candidate after the LC-008F `STOP`. The accepted base is PR #56 result `4d9be085a438e51670d29d92d16e93e34b474556`. Earlier interventions showed that count and ranking can move in different directions. QACS added high-density cutoff misses, DQS fusion hurt high-density ranking, and LCPR's same-checkpoint fixed-common gain did not meet the trained joint gate. HQR tests an integrated hypothesis under the original p-only semantics. Preserve all negative results, LC-008A2 `NONE` and the formal Shared-2 aux+EMA baseline. [Base review](https://github.com/xinnan369/looped-transform/pull/56#pullrequestreview-6123035631) · [Design](design.md)

The future screen uses one seed-42 HQR arm, native 768, batch two BF16, 360/40 ShanghaiTech B train/internal-val, 512 evaluation tiles and overlap 128, 40×180 updates, original AdamW and EMA .99. Preserve strict raw `p > .05`, owned `p > .30`, original matcher, native tie order and ten deltas. No official test, alternate datasets, ablation, control rerun, threshold selection or additional seed. [Recipe](../../configs/lc009a_hqr.json) · [Execution plan](../../configs/lc009a_launch.json)

| E36–40 EMA final metric | Joint gate |
| --- | ---: |
| MAE | ≤18.5852 |
| Raw p-only nAP | >0.3512938785239617 |
| RMSE | **<**25.973794355869085 |
| Owned FP at δ=.50 | **<**1730 |
| Owned FN at δ=.50 | **<**1224.8 |
| MAE sample CV | ≤0.10 and **<**0.04555234370687862 |
| Absolute original final loss drift E31–35→E36–40 | ≤0.03 |

Report the extra raw MAE <18.915 check, original and total final objectives and their drifts, and CV and loss drift versus U768 (absolute original drift 0.0497346253097393). Report each density stratum and all historical arms. Strata are diagnostic and not additional gates. Resource comparison includes actual parameter counts and arithmetic estimates beside latency evidence, without equating accuracy and efficiency. All trained comparisons are one-seed and noncontemporaneous.

Launch only with technical acceptance and separate exact-head owner authorization. Archive and stop after the one attempt, whether it completes, fails any gate or passes. A passing screen would be one-seed evidence for a separate owner decision. [Review handoff](next_steps.md)
