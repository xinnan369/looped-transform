# LC-008A status

**DIAGNOSTIC_COMPLETE / READY_FOR_REVIEW**. A single authorized read-only BF16 GPU replay completed all 120 image sweeps and passed frozen E40 parity. The 40 ordered ShanghaiTech B internal validation images contain 4,295 annotated heads. Raw and owned-pool analyses, paired bootstrap and the two offline review follow-ups are available. No training updates or downloads occurred. [Diagnostic report](diagnostic_results.md) · [Checkpoint and archive inventory](checkpoint_inventory.json)

The baseline is the accepted PR #40 head `dc18255da0d666900b9b260f07faf4f231ac4127` (review 6100929355). PR #37 is relevant sibling evidence and was not merged. All historical joint criteria for the crop, unshared, and loop normalization proposals failed. Keep Shared-2 as the formal baseline and S768-LN as an exploratory candidate. [Issue #41](https://github.com/xinnan369/looped-transform/issues/41) · [PR #40](https://github.com/xinnan369/looped-transform/pull/40) · [PR #37](https://github.com/xinnan369/looped-transform/pull/37)

| E36–40 EMA final (historical primary) | MAE ↓ | Pooled nAP ↑ |
| --- | ---: | ---: |
| S768 | 19.700 | .346196325464257 |
| U768 | 19.160 | .3512938785239617 |
| S768-LN | 18.915 | .3456990523847639 |

| E36–40 final density subgroup nAP | Low | Mid | High |
| --- | ---: | ---: | ---: |
| U768 | .459391835 | .360165892 | .325758566 |
| S768-LN | .451976145 | .348196481 | .324933636 |

Pooled nAP comes from a joint score ordering across images. It cannot be recovered by weighting these subgroup AP values. S768-LN's E36–40 stage MAEs were 76.39, 16.95, 21.175, and 18.915, and its stage nAPs were .300289751, .339006006, .344791885, and .345699052. These runs share seed 42 and were made at different times. Aggregate metrics leave candidate identity, score ranking, duplicate sources, and coordinate precision unresolved.

| Archived E40 EMA final (secondary snapshot) | MAE ↓ | Pooled nAP ↑ |
| --- | ---: | ---: |
| S768 | 20.325 | .3457095495779688 |
| U768 | 19.975 | .353256598881246 |
| S768-LN | 19.375 | .3450030322193666 |

[LC-007I archive](../LC-007I/training_results/metrics.csv) · [LC-007K archive](../LC-007K/training_results/metrics.csv) · [LC-007L archive](../LC-007L/training_results/metrics.csv)
