# LC-037A · Proposed next stage for owner review

## Minimum evidence to prioritize

1. First audit paper citations, metric protocol and availability of a matched parameter CNN and independent-block Transformer baseline. Reuse UJ as the already registered independent-block control in the factorial. A CNN or different Transformer must use the same input tiles, data, density/auxiliary targets and horizon to support a controlled comparison. If compute permits only one new architecture, preregister the closest eligible CNN and state the exact parameter and FLOP mismatch.
2. Replicate the headline comparison on SHA and SHB with paired BJ and UJ seeds 43 and 44, using the archived seed-42 pairs as the third seed. Train-only E80, identical class/point targets, original cohorts, matched seed-wise data order, identical evaluation and no model selection. Proposed scope is eight new runs. With 3,040 updates for SHA and 4,000 for SHB per arm, the proposal totals 28,160 updates and 1,992 single-pass model-image evaluations. Propose a 14,400-second combined cap and at least 12 GiB free on one RTX 3090. Report all seeds and both seed-level and paired image summaries. Confirm the budget and device with the owner before any authorized launch.
3. Then consider fixed-K2 and other independent-depth retraining or removal of LoopNorm/time gates only if the paper asserts a causal benefit. Hold the data, objective, seed, schedule, and evaluator constant, and register which single factor changes. Historical midpoint readouts and earlier point-only ablations do not satisfy this control. Skip claims that need evidence beyond the approved budget.

## Optional after review

NWPU replication is a separate decision because of its 31,120 updates per arm and official submission requirements. Register the public reporting split, hidden-test quota and score export protocol before requesting approval. Leave qualitative case selection deterministic and archive all outcomes. Submit no additional hidden predictions as part of phase I.
