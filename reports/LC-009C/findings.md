# LC-009C offline density complementarity

**DENSITY_COMPLEMENTARITY_INSUFFICIENT / STOP_DA_PRS_PROPOSAL.** The fixed `COUNTERFACTUAL_GT_ROUTED_NOT_MODEL` uses PRS for 29 low/mid images and HQR for 11 high images. The 40-image pooled E40 raw nAP is **0.350283136**. The late-window mean MAE is **18.760** and mean RMSE is **23.554285**. [Decision](decision.json)

| Diagnostic check | Observed | Frozen limit | Outcome |
| --- | ---: | ---: | --- |
| A · Pooled E40 raw nAP | 0.350283136 | >0.353256598881246 | Fail |
| B · Paired 95% lower bound vs HQR E40 raw nAP | -0.002089314 | >0 | Fail |
| C · E36–40 MAE / RMSE | 18.760 / 23.554285 | ≤18.155 / ≤23.222588272729265 | Fail |

Separate readiness checks yielded FP 1781.2 (limit <1730), FN 1210.0 (limit <1224.8), and sample MAE CV 7.9716% (limit <4.555234370687862%). Their outcomes were fp fail, fn pass, cv fail. These checks are outside the A–C design decision. [Late counts](late_count_window.csv)

## E40 cohort

| Group | HQR raw nAP | HQR-PRS raw nAP | U768 raw nAP | `COUNTERFACTUAL_GT_ROUTED_NOT_MODEL` raw nAP |
| --- | ---: | ---: | ---: | ---: |
| all | 0.346374379 | 0.347465642 | 0.353256599 | 0.350283136 |
| low | 0.444268160 | 0.446352635 | 0.464499529 | 0.446352635 |
| mid | 0.350402919 | 0.358208738 | 0.360718986 | 0.358208738 |
| high | 0.326894557 | 0.321460292 | 0.328038580 | 0.326894557 |

Computed all-image AP uses one global stable descending score ranking over the original per-image greedy match arrays. The splice reproduces the selected parent subgroup exactly. The group table preserves the original 13/16/11 images and 566/1,511/2,218 GT. [All ten AP thresholds](e40_ap.csv)

| Reference | Splice minus reference E40 raw nAP | Paired 95% interval |
| --- | ---: | ---: |
| HQR | +0.003908757 | [-0.002089314, +0.009074718] |
| HQR-PRS | +0.002817494 | [+0.000640116, +0.005310940] |
| U768 | -0.002973463 | [-0.009992331, +0.003766046] |

Each percentile interval uses the same deterministic image-cluster draws for every arm with seed 2000 and 2,000 draws. Repeated images retain the resampled order and stable inter-image tie handling. The parent PRS–HQR and PRS–U768 direct point estimates and intervals reproduce the prior archive. Uncertainty describes this validation cohort and seed. [Paired AP and overall count bootstrap](paired_bootstrap.csv)

| E40 overall | MAE | RMSE | Signed count error | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HQR | 18.750 | 23.720245 | 608 | 3099 | 1804 | 1196 |
| HQR-PRS | 18.225 | 23.148974 | 513 | 3067 | 1741 | 1228 |
| U768 | 19.975 | 26.169161 | 577 | 3092 | 1780 | 1203 |
| COUNTERFACTUAL_GT_ROUTED_NOT_MODEL | 18.700 | 23.654809 | 600 | 3090 | 1805 | 1205 |

| E36–40 overall | Mean MAE | Mean RMSE | Mean FP | Mean FN | Sample MAE CV |
| --- | ---: | ---: | ---: | ---: | ---: |
| HQR | 18.155 | 23.222588 | 1761.4 | 1228.8 | 6.5654% |
| HQR-PRS | 18.495 | 23.417598 | 1760.8 | 1217.4 | 6.4822% |
| U768 | 19.160 | 25.973794 | 1730.0 | 1224.8 | 4.5552% |
| COUNTERFACTUAL_GT_ROUTED_NOT_MODEL | 18.760 | 23.554285 | 1781.2 | 1210.0 | 7.9716% |

The late-window rows average five epoch-level count outcomes. The CV describes the retrospective splice of archived counts. Training loss drift has no mixed counterpart. Late-window mixed AP and nAP are `NOT_COMPUTABLE`. [Per-image count differences](per_image.csv) · [Count tables](e40_counts.csv)

## Candidate ranking and retention

| Splice E40 density | Raw coverage deficit | Ownership deficit | Score cutoff deficit | Greedy deficit | Raw greedy TP mean p | Raw FP mean p | Raw TP mean normalized distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 59 | 6 | 1124 | 16 | 0.369678 | 0.127335 | 0.163630 |
| low | 8 | 0 | 119 | 0 | 0.402921 | 0.122770 | 0.116055 |
| mid | 25 | 0 | 336 | 5 | 0.383338 | 0.128306 | 0.141958 |
| high | 26 | 6 | 669 | 11 | 0.351955 | 0.127678 | 0.190433 |

At δ=.50 the splice inherits the HQR high-density score-cutoff deficit of 669 versus 690 for PRS. High-density geometry plus ownership accounts for 32 misses. Low and mid E40 raw nAP differences versus U768 are -0.018147 and -0.002510. Overall owned background/same-tile/cross-tile FP counts are 320/1471/14 for the splice and 334/1433/13 for U768. Scores and match distances are descriptive because greedy assignments depend on scores. [All nested deficits](e40_deficits.csv) · [Score profiles](e40_score_profiles.csv)

If the owner opens a later diagnosis, prioritize GT-matched candidate retention across the last loop in high-density images. The existing owned δ=.50 ledger shows stage 3 to final net losses of 62 HQR and 63 PRS GT. Track stage-3 matched GT through final score and ownership before considering assignment changes. [HQR retention](../LC-009A/training_results/e40_retention.csv) · [PRS retention](../LC-009B/training_results/e40_retention.csv)

This is retrospective selection at image level using observed GT density. Candidate-level local spacing measures a different quantity. The result is conditional on the observed validation images and checkpoints.

CPU-only processing elapsed 32.649 s. The audit verified 120 native candidate files and the three original checkpoint digests. GPU time, probes, real-image forwards, replays, optimizer updates, download bytes and new dependencies were zero. [Input audit](input_audit.json) · [Original blocked audit](input_audit_blocked.json)
