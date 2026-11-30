# LC-008B2 CPU test results

| Existing environment | Result | Local log SHA-256 |
| --- | --- | --- |
| WSL Python 3.10.16 | 39 passed in 14.96 s | 7d419058e7f9b072df83bb0236e1b82cdd104cf1441f726ef6a80fb632401a72 |
| WSL Python 3.11.11 | 39 passed in 15.04 s | 25e44855d64d17d3ed6d89f2e2368c14166dfeb09b6590e193646949f21f0c56 |
| Windows Python 3.13.2 | 35 passed, 4 shell cases skipped, in 17.92 s | 76833cfa62da180a82fabb85744934db71770f97533f08c5000d1a208a26b955 |

The skipped Windows cases exercise POSIX shell and GNU timeout and passed in both WSL environments. Windows reported four warnings from the pre-existing pytest plugin and GradScaler API. The focused regression selection used LCSR, LC-008A2 matcher/resampling, and confidence-refinement tests, with no optimizer calls. The grouped/fit tests use generated images and a simulated epoch clock and checkpoint serializer. Wrapper tests use only dummy shell processes. The launch-hardening regression uses a temporary Git checkout to prove both cleanliness checks reject an untracked Python module. The threshold-crossing fixture was corrected to place both intended .30-crossing IDs inside the frame and owned region before the final matrix.

The WSL runs and metadata preflight used a clean local checkout of source commit `1bfa13e4a4d6d3ddbf49a9fed2dcc67b40cc7bb9`. The CPU audit SHA-256 is `03d35081e05027799740e4dfed2e9820237ce25259dbb125bb5cd3c7b92f5e03`. It verifies the launch plan's SHA-256, the accepted initial state and RNG, cached weights and manifest, 40 epoch trajectories and 40 local LN reference candidate files. Resource counts for dataset image inference, GPU/device probes, optimizer updates, downloads and dependencies remain zero. These are local test and audit results. No external independent rerun has been claimed. [Hash manifest](freeze_manifest.json) · [Synthetic tests](../../tests/test_lc008b2.py)

With the existing WSL environment activated, the preflight is reproducible with a fresh output path.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.run_lc008b2 --cpu-verify-only \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl \
  --output /path/to/fresh-cpu-audit.json
```
