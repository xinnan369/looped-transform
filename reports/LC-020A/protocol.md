# LC-020A · Offline count threshold calibration

Use only the reviewed LC-019A and LC-018A native ledgers. Controls use the historical F4 and U4 actual endpoints, including F4 HQR offsets. The hybrid uses its exact E40 EMA plus live BN endpoint. Internal and official evidence retain their separate cohorts. Internal original-label metrics reinsert the exact logged out-of-bounds annotations at their audited indices. Internal selection uses the cleaned policy.

Try the fixed 51-point grid from .10 to .60 on the 40 internal images. Count owned candidates using the strict threshold in the archive score dtype. Minimize the equally weighted normalized MAE and RMSE, each divided by its own baseline at .30. Break ties by nearest .30 and then smaller threshold. Stop on a zero baseline denominator. The fixed LOO sensitivity analysis uses the same procedure and re-estimates the baseline on each training fold. The chosen thresholds, sources and SHA-256 bindings are committed before new official metrics are scored.

Evaluate only the .30 baseline and the committed threshold in each arm on the official ledgers. Local AP uses the original in-frame raw pool above .05 and the historical cleaned GT matcher. Scores, coordinates, candidate order and ownership are hashed before and after. Each bootstrap uses 2,000 paired image draws with seed 2000, with pooled AP recomputed and the threshold fixed.

Group contributions are sums of squared errors divided by the complete split size. Report signed bias, squared bias and population variance, image tails, and strict matching results. Duplicate FP have a feasible GT within normalized .50. Near-localization FP have a feasible GT within 1.0 and none within .50. Background FP have no feasible GT within 1.0. Cutoff changes recompute matching with the selected owned pool. SHA stays sealed.

[Issue #95](https://github.com/xinnan369/looped-transform/issues/95) · [Reviewed LC-019A base](https://github.com/xinnan369/looped-transform/pull/94)
