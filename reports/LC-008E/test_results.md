# LC-008E CPU test evidence

| Existing environment | Passed | Skipped | Pytest wall time |
| --- | ---: | ---: | ---: |
| WSL conda Python 3.10.16 | 97 | 0 | 49.14 s |
| WSL existing venv Python 3.11.11 | 97 | 0 | 49.11 s |
| Windows Python 3.13.2 | 93 | 4 | 25.53 s |

The same focused selection covered `test_targets`, `test_confidence_refinement`, LC-008A, LC-008A2, LC-008B1/B2, LC-008C, LC-008D and LC-008E. WSL used a clean local bundle at `36201be94afe6f6476761445e17ef816f7e44226`. Windows used the same tracked source with CUDA visibility disabled. Windows skipped four existing POSIX-only cases and exercised DQS authorization there without its POSIX shell sub-check. Both WSL runs exercised the DQS wrapper with `bash -n` and a dummy process returning 23, including terminal log and exit status propagation. No optimizer step was taken.

The DQS assertions cover all ten strict quality boundaries, native-pixel units, full-image neighbor identity through crop and synthetic reflection, singleton/duplicate spacing, overflow, padding, separate positive and negative normalization, extreme FP32/BF16 logits and detach. They also cover state/RNG and base-gradient parity, two-direction objective mismatch, exact p/xy outputs, shared and head gradients, no added direct offset gradient, same-forward E36–40 EMA and E40 ledger routing, original count/AP and fused tie behavior, FP promotions and demotions in the original pool, loss-field reconciliation, paired fusion bootstrap and partial archive evidence. Shared features receive a DQS gradient once the quality weights are nonzero. At exact zero initialization their gradient from the quality branch is initially zero.

The manifest-only audit matched all 40 crop/order/LR/exposure rows to historical S768-LN and the retained S768/U768 controls. The first preflight rejected a mistyped S768 index hash. After binding the digest from the existing replay progress, the clean rerun verified 200 historical candidate files, computed spacing for 44,856 original training GT, and used the hashed local ResNet18 cache. It opened zero real images. The tests used generated fixtures and no GPU/device probe, checkpoint replay, download or optimizer update. Future full-run reconciliation could only be checked on synthetic paths in this phase. [Initialization audit](initialization_audit.json)
