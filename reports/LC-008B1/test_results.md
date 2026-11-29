# LC-008B1 CPU tests

The test selection contains backward checks and checkpoint-rejection paths. Existing synthetic tests that execute optimizer steps were left out of this CPU freeze. WSL used clean checkouts of the frozen source and Windows used that source in the workspace. CUDA was hidden in each environment.

| Environment | Result | Test log SHA-256 |
| --- | --- | --- |
| WSL Python 3.10.16 | 67 passed in 27.68 s | e52ae8fa7d07e6a181d00e36982237963fa91bc721560a7e4b5c47824f886bc0 |
| WSL Python 3.11.11 | 67 passed in 27.93 s | 2fc4962e0e3d25afa0ac7985b58c3d82a225184ae7c0eee09e04d73209e85fc5 |
| Windows Python 3.13.2 | 67 passed in 33.67 s, three warnings | a72114af75a170c93fe44ca536b4bc2934a020b0b46f2bdeabe2d68d8fb6ee38 |

Nine LCSR cases cover FP32/BF16 exact four-readout, loss and old-gradient parity; initially active final-layer gradients and zero first-layer gradients; stable slots across padding and tiles; native vs refined z4 and no extra offset pass; detach and intact recurrent gradients after perturbation; extreme finite logits; parameter/optimizer/EMA bijection, live BN, optional-off config and checkpoint compatibility. Both config mismatch directions reject resume before any update. The resume fixture initially lacked its synthetic PNG and was corrected before the final runs. The warnings were from existing pytest and GradScaler APIs. [Focused tests](../../tests/test_lc008b1.py)

The CPU audit independently reconstructs old and new initializations, checks accepted fingerprints, and generates the full train-only exposure and synthetic cost evidence. The tested model, recipe and test files are frozen at the same bytes in `f7fb1a35a1431dff57000991d1edcb97d9d3d629`. The only source change after the three test invocations was the separate audit benchmark sizing. The recipe file SHA-256 is `06962bffed0fa53788d22f4f40515332a0f57fa4ba33dc27c4585e858239d2b1`. The checks used no optimizer updates, GPU execution, real image inference or asset downloads. [Audit](initialization_audit.json)

With the existing WSL environment activated and the checkout on the Python import path, use a new writable output path for the audit.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.prepare_lc008b1 \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl \
  --output /path/to/new-init-audit.json
```
