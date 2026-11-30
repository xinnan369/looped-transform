# LC-008D archive fields

| Artifact | Scope |
| --- | --- |
| `density_summary.csv` | Model, four stages, all and three density groups, both original pools and all ten deltas. Candidate/error totals, MAE/RMSE, matching/FP composition, score bins, score-distance moments and pooled AP. |
| `oracle_decomposition.csv` | Per-model, per-image, per-stage and per-delta nested pool cardinalities and each greedy result. Deficits telescope to `owned30_fn`. |
| `oracle_density_summary.csv` | The same quantities summed within each cohort, with coverage and the oracle-minus-greedy gap for each pool. |
| `per_image_retention.csv` | Stage 3 to final per-image transitions. Original fields describe pool-specific membership/matching. `shared_` fields describe common raw IDs and separate count-pool absence from matched TP/FP transitions. |
| `lcsr_same_forward.csv` | LCSR native-to-refined saved union with the same coordinates, preserving original scores and assignment populations. Score-delta sums and denominators are conditioned on before TP/FP status. |
| `image_metrics.jsonl.gz` | Per-image sufficient statistics across stages, deltas and pools. |
| `spacing.jsonl.gz` | GT support, TP/FN and duplicate attribution by fixed nearest-neighbor bin under full-image assignments. AP, negative background and count error stay at image/density level because the GT bins do not define candidate or background exposure. |
| `detail.jsonl.gz` | Shared native candidates from QACS, LN, U768 and LCSR. Includes all shared raw candidates at δ=.50 and all shared count-side candidates present at either endpoint there. At other deltas it keeps shared IDs associated with lost GT. |
| `paired_bootstrap.csv` | Paired oracle deficit contrasts and the common-pool four variants, effects, full-pool gains and membership/order residuals. Empty interval cells identify descriptive pooled points. |
| `cell_capacity.csv` | Exact-coordinate nominal and strict capacity for each manifest image and each tile geometry region. These counts are shared across models. |

Each `detail.jsonl.gz` line has model, image, pool, delta and a list of candidates. The columns are packed native ID, before x/y/score, after x/y/score, before/after assigned GT index (`-1` for no assignment), score crossing, ownership changed, prior GT lost, legitimate downward crossing, before and after distance to the prior GT, before and after nearest eligible GT distance at δ=.50, and before/after presence in the reported pool. `null` means unavailable. The score margins and signed change are computable as `score − .30` and `after_score − before_score`. Decode IDs with `((tile * 128 + row) * 128 + col) * 2 + slot`. Both operations preserve the fixed threshold and candidate identity.

In raw diagnostics, background FP means no strict eligible edge at that δ. A duplicate FP has an eligible edge to an already matched GT and is attributed to same/cross tile by the nearest eligible GT with the original tie rule. Score-distance associations condition on a match or on an eligible edge. Both are selected populations. The `raw_deficit` includes scores below the exported floor and differences in actual coverage. The membership/order residual includes changes in both candidate set and tie order. No individual GT identity is assigned to the differences between distinct maximum-cardinality solutions.
