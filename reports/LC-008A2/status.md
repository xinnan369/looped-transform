# LC-008A2 status

**CPU_ANALYSIS_COMPLETE / READY_FOR_REVIEW.** Reused all 120 native candidate files (107,184,360 bytes) from the accepted LC-008A replay. Verified three retained checkpoint hashes and the original validation manifest, recomputed all 48 grouped records and 480 individual archived AP values, and matched 120 historical final-image count records. Each case used the same 40 ordered images and 4,295 GT. GPU use, optimizer updates, new inference sweeps and asset downloads were all zero. Results are E40-only. [Accepted parent review](https://github.com/xinnan369/looped-transform/pull/42#pullrequestreview-6103006669) · [Ledger audit](ledger_audit.json)

## Late-loop attribution

All entries are changes in pooled raw nAP. The score and coordinate terms use IDs present at both stages and retain earlier row order for ties. The membership residual is full gain minus common-pool gain and includes any tie-order difference between full and common evaluations. The factorial is conditional on candidates visible at both endpoints, so it excludes borderline candidates that only appear at one stage.

| Model | Transition | Full gain | Coordinate | Score | Interaction | Membership residual |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S768 | 2→3 | +.005476 | +.000018 | +.005443 | +.000014 | +.000001 |
| S768 | 3→4 | +.001987 | −.000407 | +.002404 | +.000009 | −.000018 |
| U768 | 2→3 | −.003989 | −.000574 | −.003427 | −.000058 | +.000069 |
| U768 | 3→4 | +.011395 | +.000761 | +.010884 | −.000103 | −.000147 |
| S768-LN | 2→3 | +.005964 | +.000304 | +.005706 | −.000035 | −.000011 |
| S768-LN | 3→4 | +.000547 | −.000397 | +.000964 | +.000023 | −.000042 |

Score changes explain most of the raw nAP movements on the common pool. The shared arms' relative advantage at 2→3 reverses at 3→4. At 3→4, U768's full raw gain exceeds those of S768 and S768-LN by .009408 and .010848. The owned pool behaves differently. At 2→3, S768-LN's full owned nAP gain is +.022975, of which +.019263 is outside the common-pool gain. At 3→4, U768's owned gain is +.034276 and the membership residual is +.016890. Pool membership at the .30 cutoff is material to owned behavior. [All combinations, densities and image rows](fixed_pool_factorial.csv)

At final δ=.05, maximum-cardinality matches are 2,316 / 2,270 / 2,308 for S768 / U768 / S768-LN. At δ=.15 they are 3,815 / 3,807 / 3,814, and at δ=.50 they are 4,245 / 4,247 / 4,247. U768 has higher final E40 AP at each of the ten tolerances while some strict-tolerance geometry bounds are lower. The ideal δ=.50 rank bound for U768 and LN is .988824 with the label-informed oracle. [AP, geometry bounds, rank ceilings and duplicate bins](ap_by_delta.csv)

At δ=.50 the raw 3→4 recovered/lost GT were 5/3, 3/4 and 3/3, whereas the corresponding owned counts were 50/100, 253/119 and 71/100. On surviving raw candidates at the same δ, the FP→TP / TP→FP counts were 461/460, 819/814 and 517/517. GT-retained splits and stable candidate–GT joins are reported separately. For example 66 S768-LN raw candidate IDs remain TP but switch to a different GT at 3→4. Among that model's 3,661 unchanged TP–GT pairs, mean normalized distance worsened by .000274, whereas U768's 3,316 pairs improved by .000541. Stage 3 has no direct supervision. [Transitions by stage, image and density](late_transition.csv)

U768's final raw stage had 4,275 entries and 18,683 exits relative to stage3, and all of those observed membership changes arose at the .05 score floor. U768 lost 10,328 raw duplicates and 4,079 background candidates by original δ=.50 matching over the same transition. In its owned pool, 724 candidates entered and 483 exited at .30 with ownership unchanged. These aggregate category changes do not trace each exiting ID to a duplicate, and the retained data do not include logits or coordinates below .05. [Threshold and FP transitions](late_transition.csv)

## Paired uncertainty

Using seed 2000 and 2,000 paired image-cluster draws, the raw common-pool score effect difference for S768-LN minus U768 was +.009134 at 2→3 (95% percentile interval [+.003173, +.015183]) and −.009920 at 3→4 ([−.014005, −.005720]). U768 minus S768 likewise reverses, from −.008870 ([−.014664, −.002737]) to +.008480 ([+.004244, +.012236]). Final raw nAP was .345710 / .353257 / .345003 for S768 / U768 / S768-LN. The LN-minus-U final gap was −.008254 ([−.015146, −.002030]). The tables provide both pools and all ten deltas without multiple-delta significance claims. These intervals are conditional on these 40 images and the single E40 checkpoint per arm. [Paired bootstrap](paired_bootstrap.csv)

## Scope of the decision

**NONE.** The predeclared rule requires a consistent relative deficit. The two late transitions showed a reversal, owned membership is material, and reachable same-cell competition remains limited. Keep Shared-2 as the formal baseline and S768-LN exploratory. [Mechanism decision](mechanism_decision.md) · [Handoff](next_steps.md)
