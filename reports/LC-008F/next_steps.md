# LC-008F handoff

The last LCPR attempt completed and missed the joint gate. The research line is closed and the results are ready for retrospective review. Retain the formal Shared-2 baseline and the previous exploratory LN/U768 metrics. [Run report](training_results.md) · [Frozen stop rule](protocol.md)

To reproduce the CPU archive from the retained run and exact execution checkout, disable GPU visibility.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008f \
  --run-root /path/to/attempt --manifest /path/to/frozen-manifest.jsonl \
  --output /path/to/fresh-cpu-archive
```

The archive index records the byte counts and hashes for the original metrics, paired diagnostics and lossless runner log. [Artifact index](training_results/index.json)
