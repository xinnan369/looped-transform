# LC-008A resource plan

The CPU freeze used retained files and existing Python environments. A separately authorized session can replay three checkpoints over the same 40 images, giving 120 image sweeps with four readouts per tile. LC-007H measured 39.77 s across four prior sweeps, a rough three-sweep proxy of 30 s before differences in I/O and matcher/export work. LC-008A GPU duration is unmeasured. [LC-007H status](../LC-007H/status.md)

The launcher allows up to 175 s and gives processes up to five further seconds to exit after TERM. The internal guard charges setup, inference, export, parity and cleanup. Record device allocation and reservation peaks and snapshots of other jobs. Require an RTX 3090 with BF16, at least 1 GiB of physical GPU headroom, and free disk sufficient for the computed upper bound on the raw exports. The launcher leaves the allocator at its default settings. Zero optimizer updates, backward passes, retries, downloads and new dependencies. CPU analysis and bootstrap execute after GPU exit. Official test data, NWPU, WiderPerson and Stage 2 are outside scope.

On insufficient resources, changed cache/provenance, OOM, nonfinite output, parity failure or deadline, retain completed artifacts and stop. Report the exit status and available evidence. The single-attempt marker binds one invocation to the approval record path on the local filesystem. Keep that authorization file and marker with the logs.

The draft is for independent review and a separate owner authorization for this exact read-only scope. Bind the authorization to Issue #41, the reviewed commit and source tree, the configuration SHA-256, the exact limits, the independent review reference, and the owner message reference and time. Use the existing WSL environment. The GPU runner accepts a fresh output directory and exact authorization record.

```bash
source artifacts/lc002-env.sh
bash scripts/run_lc008a.sh --authorization /path/to/authorization.json \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl --output /path/to/new-replay
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008a \
  --source /path/to/new-replay --output /path/to/new-analysis
```
