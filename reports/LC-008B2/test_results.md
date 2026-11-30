# LC-008B2 CPU test results

| Existing environment | Result | Local log SHA-256 |
| --- | --- | --- |
| WSL Python 3.10.16 | 38 passed in 14.11 s | 54aa1cdd58e368daea58105b03c68d6a069f5e23aa5d2fac17665c09ce9bfc01 |
| WSL Python 3.11.11 | 38 passed in 14.13 s | 471660eacbee14d97a8f8f0562e4d2584b9a46927a747005565d46e08a7403d3 |
| Windows Python 3.13.2 | 34 passed, 4 shell cases skipped, in 19.96 s | 6e7566bc577dc050a0d889eadf5c11df400cfee6970398fac57aa7e4e7a113d9 |

The skipped Windows cases exercise POSIX shell and GNU timeout and passed in both WSL environments. Windows reported four warnings from the pre-existing pytest plugin and GradScaler API. The focused regression selection used LCSR, LC-008A2 matcher/resampling, and confidence-refinement tests, with no optimizer calls. The grouped/fit tests use generated images and a simulated epoch clock and checkpoint serializer. Wrapper tests use only dummy shell processes. The threshold-crossing fixture was corrected to place both intended .30-crossing IDs inside the frame and owned region before the final matrix.

The WSL runs and metadata preflight used a clean local checkout of source commit `687aeced8cadf3bba33bcc999d0aa25cf2530b6b`. The CPU audit SHA-256 is `03d35081e05027799740e4dfed2e9820237ce25259dbb125bb5cd3c7b92f5e03`. It verifies the launch plan's SHA-256, the accepted initial state and RNG, cached weights and manifest, 40 epoch trajectories and 40 local LN reference candidate files. Resource counts for dataset image inference, GPU/device probes, optimizer updates, downloads and dependencies remain zero. These are local test and audit results. No external independent rerun has been claimed. [Hash manifest](freeze_manifest.json) · [Synthetic tests](../../tests/test_lc008b2.py)

With the existing WSL environment activated, the preflight is reproducible with a fresh output path.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.run_lc008b2 --cpu-verify-only \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl \
  --output /path/to/fresh-cpu-audit.json
```
