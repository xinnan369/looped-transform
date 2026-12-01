# LC-009E CPU verification

| Interpreter | Passed | Skipped | Runtime |
| --- | ---: | ---: | ---: |
| WSL Python 3.10.16 | 82 | 0 | 43.26 s |
| WSL Python 3.11.11 | 82 | 0 | 17.11 s |
| Windows Python 3.13.2 | 75 | 7 | 22.14 s |

Windows skips seven GNU timeout and shell wrapper cases exercised in WSL. The matrix covers retained targets, refinement, HQR and PRS behavior, exact QP-LCU sparse/full-query parity at bin and distance boundaries, overflow and outside-crop ambiguity, crop translation, strict anchor cutoff, decoded frame and padding exclusion, stable ID ties, selected-negative FP32/BF16 gradients, HQR loss/readout parity, both resume mismatch directions, frozen high-density gate, partial archive and wrapper exit handling. Source `c39bd084cd8fab70a822221ee64b74e0835590be`. [Initialization audit](initialization_audit.json)

The generated maximum-batch fixture exercised selected pairs. Learned pair availability, GPU behavior and end-to-end trained archiving await the separately authorized run. The matrix takes no optimizer steps or real-image forwards.
