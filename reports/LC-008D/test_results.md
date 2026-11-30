# LC-008D CPU verification

The focused LC-008A, LC-008A2, LC-008B1, LC-008B2, LC-008C and LC-008D suites passed on WSL Python 3.11.11, NumPy 1.26.4, SciPy 1.13.0 and pytest 8.3.5 with CUDA visibility disabled. **58 passed, zero skipped.** This covers the new nested matching/telescoping tests, strict edge and cutoff boundaries, score and ownership crossings, tie-preserving repeated image draws, empty graphs, capacity at cell boundaries, and missing-ledger and decision guards. A synthetic greedy-gap fixture was corrected to produce a competition edge under the original normalized-distance rule. The first analysis pass was also tightened to distinguish candidates absent from the count pool from observed FP and to label score bins using retained score precision. The final outputs come from a full CPU reanalysis at the source listed below.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m pytest -q tests/test_lc008a.py tests/test_lc008a2.py \
  tests/test_lc008b1.py tests/test_lc008b2.py tests/test_lc008c.py tests/test_lc008d.py
```

The full evidence run at `4ba736f40ca6a2b365fb724b5426e3c980c99077` checked 200 archive sizes and SHA-256 values, the manifest-derived 13/16/11 density split, all 800 original grouped-by-image count comparisons, 80 grouped comparisons and 800 raw AP delta checks. Every common-pool resampling checked its unresampled point against the original pooled matcher. A second table-only reconciliation verifies published row counts, score/assignment identities, nesting and interval inputs from the staged outputs. The test scope has no GPU execution, model replay, original image decoding or new evaluation dataset. [Ledger audit](ledger_audit.json) · [Frozen hashes](freeze_manifest.json)
