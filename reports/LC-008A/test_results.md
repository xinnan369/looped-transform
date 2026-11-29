# LC-008A CPU test results

The full suite passed in the three existing CPU environments with CUDA hidden. WSL tests used a clean local bundle checkout. Windows used the source freeze in the working tree. The test report and LF-canonical inventory digest are the only changes after source freeze 07ba2f2cac39d451a2048747f8caf8966fafc12f.

| Environment | Result | Test log SHA-256 |
| --- | --- | --- |
| WSL Python 3.10.16 | 222 passed in 261.92 s | 7f97e16bdf7ed11e1cb1af7d8eacfac038ddf8e0e84388dada20b609758dba4f |
| WSL Python 3.11.11 | 222 passed in 265.71 s | d94deb32365366cc1fe92c0395876b124894277f4aac60eff95723ef9e0d86e9 |
| Windows Python 3.13.2 | 222 passed in 191.65 s, 13 warnings | 6a2a0ce8db394a29028703441de6483a2a6e2a5574460ff368eff132b7783b6c |

The seven added regression cases exercise retained identity and source hashes, stable score ordering and strict ownership filtering, FP and seam categories, fixed-pool PR, bipartite competition and slot capacity, GT and candidate transitions, repeat-image bootstrap, archive analysis with parity refusal, and scoped authorization. Existing training smoke tests use generated fixtures.

The independent clean-checkout CPU audit reproduced the checked-in checkpoint inventory byte-for-byte, with SHA-256 1081aab2cded8dddf3a4240fabe9345d47dea49a03e104aa406757438267fb04. Three historical files reconstructed with identical source/config hashes, E40 step 7,200, unique FP32 EMA shadows and preserved live buffers. Validation coverage was 40 images and 4,295 GT. Real checkpoint inference was not executed. No packages or experiment assets were downloaded.

[Checkpoint inventory](checkpoint_inventory.json) · [Synthetic regression cases](../../tests/test_lc008a.py)

## Post-replay offline checks

WSL Python 3.11 passed all 224 tests on the follow-up source, including nine focused LC-008A tests. The two added cases cover whether a tolerance match is also reachable within the candidate cell and whether surviving candidate score and coordinate changes follow stable IDs when candidate order changes. The frozen CPU archive verified AP/count parity for the native replay. All 120 native files and original analysis files were rehashed, and all 96 pooled precision-recall curves round-tripped exactly through the packed representation.

[Diagnostic results](diagnostic_results.md) · [Artifact index](results/index.json)
