# LC-008A2 handoff

Submit the CPU attribution for independent review. Keep the formal Shared-2 auxiliary-supervision and EMA baseline, with S768-LN exploratory. The E40 snapshots remain secondary to the E36–40 primary archives.

The frozen decision is **NONE**, so the conditional LC-008B proposal is inactive. An independently supported later experiment would require its own issue and scope. The historical matched design to preserve is S768-LN seed 42, native 768 crop and evaluation tile 512/overlap 128, 40 × 180 = 7,200 updates, original data/cache/optimizer/EMA/augmentation, and final loss plus .25 midpoint loss. Historical S768, U768 and S768-LN would remain the controls. Keep stage diagnostics and the original evaluation unchanged.

If a later issue is opened after new evidence, retain the prior joint gates against U768 (MAE ≤18.5852, nAP >.3512938785239617, CV ≤10%, absolute loss change ≤3%, RMSE ≤1.03× and FP/FN ≤1.05× the reference). Separately track raw MAE <18.915 and nAP >.3512938785. A coordinate updater would require an actual parameter/FLOP/latency audit against its proposed parameter target of 1.65M. Any future GPU work requires its own approval. Fix line-ending and exit-code handling of the old untracked external wrapper before any future use.

[Decision](mechanism_decision.md) · [Status](status.md)
