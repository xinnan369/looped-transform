# LC-009D candidate competition and uniqueness

**UNIQUENESS_OPPORTUNITY_INSUFFICIENT / STOP_LCU_PROPOSAL.** Oracle A fixes a single deletion mask on HQR final raw δ=.50. Oracle B counts GT whose stage-3 winning ID survives at final with valid geometry and ownership, below the count threshold. Results describe the archived cohort and one seed. [Decision](decision.json)

| Oracle A gate | Observed | Frozen boundary | Outcome |
| --- | ---: | ---: | --- |
| E40 pooled raw nAP | 0.360861570 | >0.353256598881246 | Pass |
| Paired 95% lower bound versus HQR | 0.012060873 | >0 | Pass |
| Owned MAE | 13.650000000 | ≤18.75 | Pass |
| Owned RMSE | 20.068632240 | ≤23.720244518132606 | Pass |
| Owned FP | 1005.000000000 | <1804 | Pass |
| Owned FN | 1197.000000000 | ≤1196 | Fail |
| High-density owned FN | 713.000000000 | ≤712 | Fail |

## Duplicate categories and original stage parity

The audit reproduced both stages and both pools against their historical AP, per-image owned counts, duplicate totals and stage-3-to-final retention. The taxonomy links each false positive with a feasible matched GT to its nearest matched GT by normalized distance, using GT ID for ties. Candidate IDs determine tile, slot and Chebyshev cell distance. Multiple feasible GT and feasible unmatched GT are recorded separately. Blank distance and margin fields represent inapplicable measurements. Score tails use the fixed original p > .75 diagnostic bin.

| E40 final owned δ=.50 | Same cell, different slot | Adjacent | Farther | Cross tile | Background |
| --- | ---: | ---: | ---: | ---: | ---: |
| HQR | 0 | 1276 | 194 | 8 | 326 |
| HQR-PRS | 0 | 1277 | 163 | 15 | 286 |
| U768 | 0 | 1203 | 230 | 13 | 334 |

The per-image and grouped tables provide all ten deltas, both stages, both pools, p and geometric quantiles, TP-minus-FP score margins and ambiguity. The grouped tables carry HQR–U768 and PRS–HQR contrasts. [Duplicate groups](duplicate_groups.csv) · [Per-image duplicate taxonomy](duplicate_per_image.csv)

## Stage 3 to final retention

| High density, owned δ=.50 | Retained GT | Recovered GT | Lost GT | Net change | Lost with feasible final owned candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| HQR | 1486 | 20 | 82 | -62 | 11 |
| HQR-PRS | 1460 | 23 | 86 | -63 | 10 |
| U768 | 1362 | 127 | 66 | 61 | 10 |

Within each arm, the stage-3 winning candidate ID is tracked into final, and recovered GT are traced in reverse. The reason chain distinguishes the same winner, an out-of-frame ID, absence from the raw pool, displacement outside the strict GT radius, ownership loss, score cutoff, assignment to a different GT and an eligible unselected ID. Missing raw scores are censored. Score and displacement summaries use IDs present in both stages. Alternate candidate availability and nearby ambiguous GT are separate flags. [Retention by group](retention_groups.csv) · [Per-image retention](retention_per_image.csv)

| Oracle B, HQR owned δ=.50 | Lost GT | Same ID geometrically valid and owned, p ≤ .30 | With nearby raw duplicate competition |
| --- | ---: | ---: | ---: |
| all | 143 | 138 | 138 |
| low | 15 | 15 | 15 |
| mid | 46 | 45 | 45 |
| high | 82 | 78 | 78 |

The overlap flag requires a same-tile neighbor within one cell of the tracked ID, feasible for that GT, unmatched in the final raw greedy pool, with an original raw TP for the GT. Oracle B applies no score edits. Its counts describe retention opportunities.

## Fixed Oracle A

| E40 group | HQR raw nAP | HQR-PRS raw nAP | U768 raw nAP | Filtered HQR raw nAP |
| --- | ---: | ---: | ---: | ---: |
| all | 0.346374379 | 0.347465642 | 0.353256599 | 0.360861570 |
| low | 0.444268160 | 0.446352635 | 0.464499529 | 0.464674727 |
| mid | 0.350402919 | 0.358208738 | 0.360718986 | 0.364843730 |
| high | 0.326894557 | 0.321460292 | 0.328038580 | 0.341110763 |

| Paired overall reference | nAP difference | 95% percentile interval |
| --- | ---: | ---: |
| HQR | +0.014487191 | [+0.012060873, +0.017455508] |
| U768 | +0.007604972 | [+0.000202121, +0.016008091] |

The paired comparisons use seed 2000, 2,000 image-cluster draws and common image multiplicities with the original pooled ordering. The archive includes both all-ten-delta raw AP and owned MAE, RMSE, FP and FN intervals. [Paired bootstrap](paired_bootstrap.csv)

| Raw delta | Fixed removals | Removed original TP | Net greedy TP change after rematch |
| --- | ---: | ---: | ---: |
| 0.05 | 18804 | 632 | -344 |
| 0.10 | 18804 | 660 | -291 |
| 0.15 | 18804 | 536 | -241 |
| 0.20 | 18804 | 428 | -179 |
| 0.25 | 18804 | 351 | -115 |
| 0.30 | 18804 | 256 | -76 |
| 0.35 | 18804 | 183 | -44 |
| 0.40 | 18804 | 125 | -29 |
| 0.45 | 18804 | 56 | -16 |
| 0.50 | 18804 | 0 | +0 |

At owned δ=.50, the filtered output changes overall FP by -799 and FN by +1. Its raw coverage, ownership, cutoff and greedy deficit changes are +0, +1, +11, -11. The deletion uses the original raw δ=.50 FP assignment. After rematching, a candidate removed from the raw pool can still have been an owned TP or a TP at another delta. E36–40 oracle nAP is `NOT_COMPUTABLE`. [Oracle per image](oracle_per_image.csv) · [Oracle counts](oracle_counts.csv) · [Oracle AP](oracle_ap.csv)

The fixed deletion missed Owned FN, High-density owned FN. The preserved comparison separates raw-ranking effects from usable owned coverage. The observed cutoff and eligibility transitions identify final-stage candidate retention as a constraint on this narrow uniqueness proposal. Stop LCU design progression under LC-009D.

CPU-only processing used 46.502 process seconds and 46.682 elapsed seconds. Three index/seal bindings and 120 native file digests were checked. GPU time, probes, model forwards, replays, optimizer updates, downloads and new dependencies were zero. [Input audit](input_audit.json)
