# LC-009B CPU verification

| Interpreter | Passed | Skipped | Pytest elapsed |
| --- | ---: | ---: | ---: |
| WSL conda 3.10.16 | 142 | 0 | 22.97 s |
| WSL existing PyTorch venv 3.11.11 | 142 | 0 | 20.91 s |
| Windows 3.13.2 | 135 | 7 | 32.87 s |

Source commit `550bc3d3cefc7fda689b9637b34a06d9a4bd4af9`. The Windows skips cover GNU timeout and shell wrapper cases exercised in WSL. The Windows run emitted existing GradScaler deprecation warnings on the training and resume paths. The fixtures prohibit AdamW steps. The matrix covers pair values and first gradients against a brute-force reference, FP32/BF16 extremes, every tier boundary and ties, padding and overflow, cross-crop comparisons, detached quality and geometry, original HQR loss and model parity, both directions of resume rejection, strict gate boundaries, partial archive, launch scope and wrapper behavior.

The clean WSL audit checks the cached manifest, cached weight and original spacing hashes, exact HQR initialization and all 40 exposure rows across eight reference arms. It verifies 320 native candidate files from eight frozen indices. Separately, the new archive diagnostic reconciled 400 raw Greedy TP counts from all 40 retained HQR E40 images and ten thresholds, producing 4,000 image-distance rows and 400 grouped rows. This diagnostic reads existing candidate ledgers without model execution.

No dataset image forward, optimizer update, checkpoint replay, device probe, new dependency or download occurred in this phase. GPU throughput, learned ranking and the complete new trained archive remain unmeasured. [Source freeze](freeze_manifest.json)
