# LC-009C frozen offline protocol

The input scope is the HQR, HQR-PRS and U768 E40 EMA final ledgers for the shared 40-image internal-validation cohort. Verify each Issue #61 index digest against the published and retained files before evaluating any splice. A missing or mismatched binding yields BLOCKED. The accepted parent is PR #60 at `c524bbe62e3b07e946d1c3b375cb37567fb6f18f`. [Issue #61](https://github.com/xinnan369/looped-transform/issues/61) · [Parent technical review](https://github.com/xinnan369/looped-transform/pull/60#pullrequestreview-6124875261)

The Issue #61 erratum confirms the PRS index digest `5c5bdf4e07c4da31d9681f20298ae140e339db0c1c739edfa84457ba90081fc0`. The previous input audit is retained separately. The routing and gates below are identical to the original protocol. [Initial audit](input_audit_blocked.json)

Use the entire PRS final output for each low- or mid-density image and the entire HQR final output for each high-density image. Preserve the original cohort order, within-image IDs, geometry, probabilities, ownership, scores and stable tie semantics. Use raw p > .05, owned p > .30 and the original ten matcher deltas. Label the mixture `COUNTERFACTUAL_GT_ROUTED_NOT_MODEL`. The subgroup rule is informed by observed validation results and this analysis is retrospective. Image-level GT density and local point density are distinct measurements.

Compare all three parents and the splice using pooled E40 AP and nAP, original owned count metrics, duplicate/background false positives, matched distance and nested deficits. Use paired image-cluster bootstrap seed 2000, 2,000 draws with identical image multiplicities across arms. Calculate the separate E36–40 count context from the original five sets of per-image count rows with the same image rule. Late-window mixed AP and nAP are `NOT_COMPUTABLE` from those tables.

| Diagnostic criterion | Frozen boundary |
| --- | --- |
| A · Overall splice E40 pooled raw nAP | Strictly greater than 0.353256598881246 |
| B · E40 splice minus HQR raw nAP paired 95% lower bound | Strictly greater than zero |
| C · E36–40 splice counting | Mean MAE ≤ 18.155 and RMSE ≤ 23.222588272729265 |
| D · Separate readiness checks | FP < 1730, FN < 1224.8, MAE CV < 0.04555234370687862 |

Only A, B and C determine support for DA-PRS design review. A failed input binding leaves the criteria unevaluated. Both completed scientific outcomes end the offline task. Preserve the prior HQR and PRS STOP positions and the formal Shared-2 aux+EMA baseline.
