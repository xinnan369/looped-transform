# LC-008D mechanism decision

**`DQS_DESIGN_REVIEW`.** In the 11 high-density E40 images, QACS missed 970 GT at δ=.50 and S768-LN missed 719. The excess cutoff deficit was 246 of the 251 extra misses (98.0%), with a paired 95% image-cluster interval of [183.975, 309.025]. The excess raw-plus-ownership deficit was 2, interval [−4, 8]. The cutoff contrast was positive at δ=.15/.25/.35/.45 (+154/+199/+216/+232). These checks meet the predeclared design-review rule. [Rule](protocol.md) · [Decision data](mechanism_decision.json) · [Paired intervals](paired_bootstrap.csv)

| High-density E40 final at δ=.50 | S768 | U768 | S768-LN | LCSR | QACS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw-floor/geometry deficit | 24 | 28 | 21 | 23 | 22 |
| Ownership deficit | 8 | 9 | 7 | 6 | 8 |
| Score cutoff deficit | 686 | 685 | 683 | 669 | 929 |
| Greedy competition deficit | 13 | 7 | 8 | 11 | 11 |
| Observed FN | 731 | 729 | 719 | 709 | 970 |

Each column partitions 2,218 GT using nested maximum-cardinality pools. The high-density exact-coordinate strict capacity is 2,218 in visible tiles and 2,217 with ownership for all five models. The raw-floor deficit combines unavailable scores and actual geometry. The oracle compares possible assignment counts under existing candidates and is a diagnostic upper bound. [Density coverage](oracle_density_summary.csv) · [Per-image capacities](cell_capacity.csv)

QACS predicted a lower count on every high-density image than either control, by 20–89 heads versus LN and 27–86 versus U768. Absolute count error was higher on eight of 11 images versus each control. Excess FN was 251 [187.975, 314.000] versus LN and 241 [189, 283] versus U768. The U768 excess cutoff contrast was +244 [186.975, 292.000]. [Paired intervals](paired_bootstrap.csv) · [Per-image error rows](image_metrics.jsonl.gz)

| High-density owned stage 3 to final at δ=.50 | QACS | S768-LN | U768 |
| --- | ---: | ---: | ---: |
| Retained GT | 1,234 | 1,464 | 1,362 |
| Recovered GT | 14 | 35 | 127 |
| Lost GT | 150 | 54 | 66 |
| Still missed GT | 820 | 665 | 663 |
| Downward crossings among prior TP | 157 | 61 | 77 |
| Downward crossings among prior FP | 206 | 170 | 161 |
| Lost GT whose prior candidate crossed down, stayed owned and remained eligible | 150 | 52 | 66 |

For QACS, all 363 high-density count-pool exits were score-only, with 33 entries. These ID counts are separate from GT matches and reassignment. At the same coordinates in LCSR’s high-density native/refined union, 159 count candidates crossed upward and zero exited. The entrants include 49 matched candidates and 110 FP. The mean score shift among prior TP/FP was +0.00414/+0.00545. In the high-density final raw pool, QACS assigned TP/FP averaged scores 0.3244/0.1245, versus 0.3463/0.1306 for LN and 0.3527/0.1311 for U768. QACS matched-score versus normalized-distance Pearson *r* was −0.352 in raw and −0.228 in owned, conditional on matching and the respective floor. These are selected groups and the correlations are observational. [Per-image transitions](per_image_retention.csv) · [LCSR union](lcsr_same_forward.csv) · [Score profiles](density_summary.csv)

The high-density QACS-minus-U768 raw common-pool nAP score-effect contrast was −0.007815 [−0.013090, −0.002126]. Across all images it was −0.010121 [−0.014731, −0.005623]. The high-density QACS-minus-LN contrast was +0.000196 [−0.001744, +0.002609]. The raw ranking deficit versus U768 remains relevant even though the count-side review gate passed. [Factorial contrasts](paired_bootstrap.csv)

These estimates cover a single seed and noncontemporaneous models on the same 40 images. The 11-image interval conditions on that high-density cohort. Secondary deltas reuse those images, scores and assignments and offer no independent or multiplicity-adjusted confirmation. The results motivate reviewing separate presence and localization-quality heads. They do not establish what retraining would change. [Prospective design and metric guard](next_steps.md)
