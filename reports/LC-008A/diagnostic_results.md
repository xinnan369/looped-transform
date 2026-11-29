# LC-008A E40 replay and localization attribution

The three models completed a single read-only BF16 replay on the 40 ShanghaiTech B internal validation images. All 480 per-image stage counts, all 48 pooled and density-group rows, and the ten saved AP values for each grouped row matched the historical E40 archives under the frozen tolerance. The full CPU analysis independently reproduced AP and count parity from the native identity exports. The E36–40 aggregates remain the primary historical criteria. [Status and historical metrics](status.md) · [Replay evidence and hashes](results/index.json)

## Execution

The owner authorized a single read-only replay with an elapsed ceiling of 180 seconds after review of commit `b638fb0be09dcdfe4fdb82c3c04048053dfa620f`. The launcher ran from a clean local checkout of that commit. It was invoked at 17:41:16 and exited at 17:41:43 on 2026-11-29 Asia/Shanghai, approximately 27 seconds at the clock's one-second resolution. The runner charged 21.705 seconds including preflight, reconstruction, replay, parity and cleanup. The process peaked at 186.42 MiB allocated and 224 MiB reserved. It completed 120 image sweeps, with zero optimizer updates, downloads or retries. The GPU had 23,304 MiB free at device preflight. [Scope review](https://github.com/xinnan369/looped-transform/pull/42#pullrequestreview-6102302361) · [Runner status](results/replay/progress.json) · [Phase ledger](results/replay/gpu_phases.jsonl)

The frozen launcher returned 0 and the wrapper recorded that code before its final shell exit. The wrapper's trailing Windows carriage return then caused its own final `exit` command to report a numeric-argument error. The runner summary, per-case parity, 120 raw hashes and CPU archive all agree on a completed run. There was one GPU invocation. [Frozen launcher exit record](results/replay/exit_status.txt)

## Fixed-pool results

All rows use 4,295 GT. Raw AP pools include non-owned candidates and scores strictly above .05. The owned column uses only owned candidates above .30. The owned nAP is auxiliary. TP and maximum-cardinality matching use δ=.50.

| Model | Raw candidates | Raw nAP | Raw AP δ=.05 / .50 | Raw TP / max | Owned candidates | Owned TP / max | Owned nAP | Owned MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S768 | 117,949 | .345710 | .053775 / .471363 | 4,245 / 4,245 | 4,886 | 3,068 / 3,088 | .455527 | 20.325 |
| U768 | 107,748 | .353257 | .057319 / .477045 | 4,247 / 4,247 | 4,872 | 3,092 / 3,109 | .464152 | 19.975 |
| S768-LN | 118,335 | .345003 | .054172 / .468404 | 4,247 / 4,247 | 4,872 | 3,095 / 3,112 | .457820 | 19.375 |

The final raw pool reaches the maximum matching cardinality under the original greedy matching for all three models at δ=.50. U768 and S768-LN attain the same 4,247 TPs out of 4,295 GT at this tolerance, with raw AP .477045 and .468404. Their fixed-pool ideal AP upper bound is .988824 if every oracle match could be ranked first. That gap measures potential ordering headroom at δ=.50, with GT used by the oracle. The gap does not assign the ten-delta nAP difference to score ranking alone, since localization and score ordering both vary across the observed pools.

| Model | E40 final raw nAP low (566 GT) | Mid (1,511 GT) | High (2,218 GT) |
| --- | ---: | ---: | ---: |
| S768 | .437303 | .350459 | .327090 |
| U768 | .464500 | .360719 | .328039 |
| S768-LN | .447828 | .348200 | .324505 |

| E40 pair | Observed owned MAE difference | Paired 95% interval | Observed raw nAP difference | Paired 95% interval |
| --- | ---: | --- | ---: | --- |
| U768 minus S768 | −0.350 | [−2.900, 2.325] | +.007547 | [+.000724, +.014661] |
| S768-LN minus S768 | −0.950 | [−3.026, 1.225] | −.000707 | [−.005041, +.003245] |
| S768-LN minus U768 | −0.600 | [−2.750, 1.450] | −.008254 | [−.015626, −.001812] |

The intervals are percentiles of 2,000 paired image-cluster resamples of these 40 images and one checkpoint per case. All MAE intervals span zero. The U768 advantage in pooled E40 nAP has a paired interval above zero against each shared model. Inference across training seeds or historical runs is outside this comparison. [Bootstrap intervals](results/analysis/paired-bootstrap.json) · [Paired per-image results](results/analysis/paired-images.json)

## Duplicate, score and stage evidence

| Model | Final raw FP | Same-tile duplicate | Cross-tile duplicate | Background | Duplicate from non-owned rows | Duplicate near 4 px seam |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S768 | 113,704 | 43,779 | 43,931 | 25,994 | 42,728 | 2,763 |
| U768 | 103,501 | 39,957 | 40,174 | 23,370 | 39,034 | 2,571 |
| S768-LN | 114,088 | 43,997 | 43,775 | 26,316 | 42,909 | 2,789 |

Across models, about 77% of raw FPs are duplicates, with roughly half of duplicates from a different tile than the corresponding TP. Between 93.7% and 94.3% of duplicates fall in (.05,.30], and about 3% fall within the four-pixel seam band. The five images with the most raw FPs account for 26.8–27.3% of raw FPs. The owned fixed pool has only 12–13 cross-tile duplicates per model, while 1,423–1,446 same-tile duplicates remain. The move from raw to owned applies ownership and the .30 cutoff together, so these pool totals cannot measure the effect of either filter in isolation. Final raw assigned-distance versus score Pearson correlations are −.308, −.332, and −.318 for S768, U768, and S768-LN. The same artifact gives nearest-eligible distances, score bins, density groups and all stage counts. [Grouped attribution](results/analysis/summary.json.gz)

Raw E40 stage1 → early → stage3 → final nAP changes were .290699 → .338247 → .343722 → .345710 for S768, .284936 → .345850 → .341861 → .353257 for U768, and .301366 → .338492 → .344456 → .345003 for S768-LN. For stage3 → final, the raw pool gained 5,238 / 4,275 / 4,889 IDs and lost 5,794 / 18,683 / 5,811 IDs, respectively. All these raw appearances and disappearances are score-floor crossings in the retained replay. At δ=.50, 540 / 928 / 583 GT kept a match but switched its candidate ID. Recovered and lost GT were 5/3, 3/4, and 3/3. For surviving raw IDs the median displacement was .079 / .147 / .078 px and median signed score change was .00000 / −.00668 / −.00103. Full distributions for signed x/y, displacement and score, all three transitions, both pools and density groups are in the offline review evidence. [S768 transitions](results/analysis/S768-transition-totals.json) · [U768 transitions](results/analysis/U768-transition-totals.json) · [S768-LN transitions](results/analysis/S768-LN-transition-totals.json) · [Offline review evidence](results/analysis/review-analysis.json.gz)

## What the fixed cells can explain

The ideal geometry of the grid covered 4,295 labels across visible tiles and 4,294 in ownership tiles. For emitted candidates, restrict original δ=.50 edges to the candidate's stride-4 tile cell and to targets in its ideal sigmoid interior, with the ownership region enforced in the owned pool. Under this stricter graph the final raw candidate pools cover 3,907 / 3,821 / 3,899 GT, with maximum match counts 3,903 / 3,816 / 3,895. Only 34 / 32 / 34 raw slots have multiple reachable GT, and competition reduces the upper bound by 4 / 5 / 4 GT. Respectively 587 / 525 / 541 GT have both slots present in at least one tile, while 2,333 / 2,276 / 2,329 have eligible slots in multiple tiles. In the owned pool, no GT has more than one feasible candidate, and only 5 / 5 / 6 slots compete for more than one GT. These statistics depend on the emitted, score-filtered candidates. The original matcher is more permissive, with 2,931 / 2,931 / 2,956 final raw TPs assigned across cell boundaries. Such a tolerance match does not provide a feasible coordinate-regression target for its slot. [Geometry inventory](checkpoint_inventory.json) · [Offline review evidence](results/analysis/review-analysis.json.gz)

The comparison shows rank headroom and overlap-related duplicates, while slot competition among eligible targets is small. It does not isolate score ranking from location precision or duplicate effects across the ten deltas. Neither a new matching loss nor a ranking training intervention is selected from this E40 analysis. Shared-2 remains the formal baseline and S768-LN remains exploratory. [Decision](next_steps.md)

## Inspecting the evidence

The published index records SHA-256 and byte counts for every artifact. All 120 native NPZ files were rehashed against the case records; their 107,184,360 bytes remain in the local WSL replay directory listed in the index. The PR contains the native file ledgers, case parity, grouped and paired metrics, transitions, bootstrap resample indices, and full pooled precision-recall for both pools. [Published index](results/index.json) · [Original CPU analysis index](results/analysis/full-analysis-index.json)

In `pooled-pr.npz`, the key prefix is `{model}-{stage}-{density}-{pool}`. The `_scores` array is in stable descending rank order. The `_tp_bits` array packs the ten rows of per-rank true-positive indicators in delta order, and `_gt` is the GT denominator. Decode via `np.unpackbits(bits, axis=1, count=len(scores))` and take the cumulative sum along ranks. Divide by rank starting at one for precision, or by GT for recall. Packing was checked losslessly against every archived curve. [Pooled precision-recall arrays](results/analysis/pooled-pr.npz)
