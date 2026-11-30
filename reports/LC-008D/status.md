# LC-008D status

**CPU_DIAGNOSTIC_COMPLETE / DQS_DESIGN_REVIEW / READY_FOR_REVIEW.** Issue #51 was executed from PR #50 result head `15e38227c4b4de4e188863a0bf094a8d4c9bc2ee`. All five E40 ledgers passed, covering 200 local candidate files and 40 aligned validation images with 4,295 GT per model. All 800 original per-image count rows and 80 grouped rows reconciled. The archive also reproduced raw AP at all ten deltas in each model/stage/density group. [Ledger audit](ledger_audit.json) · [Archive guide](artifact_guide.md) · [Tests](test_results.md)

At E40 high density, the QACS count-side cutoff deficit explained 246 of 251 excess FN relative to S768-LN. Shared exact-coordinate slot capacity and the paired geometry comparison supplied no corresponding large geometry deficit. At high density, QACS still had a negative raw score-effect contrast against U768. [Mechanism decision](mechanism_decision.md)

| Frozen E36–40 EMA final | MAE | Raw nAP | FP | FN |
| --- | ---: | ---: | ---: | ---: |
| S768-LN | 18.915 | 0.345699052 | 1,759.4 | 1,212.8 |
| U768 | 19.160 | 0.351293879 | 1,730.0 | 1,224.8 |
| LCSR | 20.805 | 0.349374011 | 1,831.8 | 1,186.0 |
| QACS | 20.355 | 0.345864916 | 1,048.6 | 1,632.4 |

| E40 final owned MAE | Low (13 images) | Mid (16) | High (11) |
| --- | ---: | ---: | ---: |
| S768 | 11.154 | 19.063 | 33.000 |
| U768 | 9.000 | 21.000 | 31.455 |
| S768-LN | 11.385 | 20.625 | 27.000 |
| LCSR | 11.231 | 23.438 | 33.000 |
| QACS | 7.154 | 11.438 | 49.455 |

E36–40 remains the scientific selection endpoint. E40 provides secondary attribution. The formal Shared-2 baseline, LC-008A2 `NONE`, and negative LCSR and QACS outcomes are preserved. The diagnosis used zero GPU time, device queries, new forwards, model checkpoints, training updates, new dependencies or download bytes. The draft is for independent technical acceptance and review of the prospective design. [Protocol](protocol.md) · [Next steps](next_steps.md)
