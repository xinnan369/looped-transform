# LC-008C CPU test results

| Existing Python environment | Result | Local log SHA-256 |
| --- | --- | --- |
| WSL 3.10.16 | 54 passed in 15.77 s | df650323f0436a3bd9f00c35ba37b488b0a2449877f45d8cbf95c8064fe15efa |
| WSL 3.11.11 | 54 passed in 15.77 s | a97dcc9cf7d4e5253bae7e0fceae6b0003016e768bf229abec17ed73c4774ae6 |
| Windows 3.13.2 | 50 passed, four shell cases skipped, in 24.38 s | c2c5b3a3d149878801a65867133d8659f98b5834ba0784d29aafffbc3e08d609 |

The POSIX shell cases passed in WSL. Windows emitted seven warnings from existing pytest and GradScaler APIs. The focused matrix exercises exact/half-cell/diagonal quality, monotonicity, FP32/BF16 finite extremes, q=1 loss and gradient parity, negatives and invalid padding, overflow, detached quality, gradient sign, regression and midpoint invariance, default-off state/config behavior, resume rejection, inference decoder counts, parameter/AdamW/EMA coverage and the scheduled E40-only seal. Archive tests include same-forward metric parity, stable IDs and a synthetic paired attribution case whose identical model contrast is zero. No test uses optimizer steps. The synthetic fit exercises epoch routing with a metadata-only checkpoint serializer. [Loss and ledger cases](../../tests/test_lc008c.py) · [Launcher regression](../../tests/test_lc008b2.py)

The tests and audit ran on source `c939bf37924d3fcbb39a4e825e80c90d521fe0a5`. The WSL checkouts were created from the local Git bundle. Both the accepted model state and RNG were reproduced, and all 40 trajectories and 120 historical candidate files were verified. [Hash manifest](freeze_manifest.json) · [Train-only audit](initialization_audit.json)

With the existing WSL environment active, run the CPU audit with a fresh output path.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.run_lc008c --cpu-verify-only --benchmark-loss \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl \
  --output /path/to/fresh-qacs-cpu-audit.json
```
