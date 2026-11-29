# LC-008A2 CPU tests and reproducibility

| Existing CPU environment | Scope | Result | Test log SHA-256 |
| --- | --- | --- | --- |
| WSL Python 3.11.11 | Full local suite | 230 passed in 167.06 s | 57b44ca12e350764aba99f71d566891c559d6a0a545fa532654a35833d27854d |
| WSL Python 3.10.16 | LC-008A2 synthetic regression | 6 passed in 6.03 s | a9f50396ba3a1c004e4c14696c943de041b007edb0906a0389dde18d20259e48 |
| Windows Python 3.13.2 | LC-008A2 synthetic regression | 6 passed in 7.44 s, one pytest plugin warning | 9073aa251e24ac0b51fd6ad02d0a63e8d948a6600b7260b166db3a43badb11ff |

The focused tests compare exact pooled AP against the existing implementation with score ties, reordered and repeated image instances. They also cover all four factorial combinations, within/across-tile duplicates and count cutoff behavior, a case where maximum-cardinality matching exceeds greedy matching, stable candidate vs GT identity and missing or duplicate IDs. The broader suite includes pre-existing synthetic CPU smoke fixtures. The LC-008A2 experiment itself uses only saved arrays and local source hashes. [Tests](../../tests/test_lc008a2.py)

The final CPU analysis used source freeze `3628113`. It verified 120 native files, 48 grouped parity rows with 480 AP values and 120 historical final-image rows. Evidence checks reconciled the hash index, CSV row counts, oracle inequalities, transition partitions, factorial identity and bootstrap point estimates. Original native NPZ files, datasets and checkpoints remain local. [Evidence hashes](ledger_audit.json)

From the clean source checkout with the existing WSL environment active and the existing repo on the Python import path, point the analysis at the previous LC-008A replay and a fresh output directory.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008a2 \
  --source /path/to/previous/replay \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl \
  --output /path/to/new-output
```
