# LC-009A CPU verification

| Environment | Passed | Skipped | Pytest elapsed |
| --- | ---: | ---: | ---: |
| WSL conda Python 3.10.16 | 123 | 0 | 37.98 s |
| WSL existing venv Python 3.11.11 | 123 | 0 | 34.74 s |
| Windows Python 3.13.2 | 117 | 6 | 35.05 s |

The focused matrix exercises original targets and confidence refinement plus LC-008A through LC-009A. WSL used a clean bundle at `5c427e1e68647852416e62d075c91ec3a2afda66`; Windows used the same tracked code. Windows skipped six POSIX cases exercised in WSL, including the HQR dummy exit and shared timed-wrapper timeout. No optimizer step was taken.

HQR tests cover original state and RNG, FP32 native offset equality and BF16 rounding, fixed-weight p, no extra training stage read, residual bounds and midpoint gradients, deterministic history ranking with overflow and padding exclusion, empty crops and weight floor, extreme FP32/BF16 logits, detached quality and selection, original loss routing, mismatch rejection, scheduled E40 capture and exact stronger U768 gate boundaries. Native logits, bounded residual logits and refined offsets are reconciled with the paired geometry fixture. Partial evidence preserves the stop decision.

The first resource check extrapolated absolute shifted-window counts from 64 px. Small-grid padding changes the absolute count. The final check scales only the incremental decoder and updater arithmetic against native-size archival counts and confirms the LN/U768 fixture counts agree. The clean audit verified all 40 exposure rows versus seven historical arms, 280 retained candidate files and 44,856 original train-only spacings. Full GPU behavior and end-to-end trained archive behavior remain unmeasured. [Audit](initialization_audit.json)
