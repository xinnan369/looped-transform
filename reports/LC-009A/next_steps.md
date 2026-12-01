# LC-009A review handoff

The single HQR attempt completed, missed the joint gate and is ready for retrospective review. The result records gains in counting error with the remaining U768 gaps in localization and other gates. The frozen HQR stop decision and the previous results are retained independently. [Run report](training_results.md) · [Protocol](protocol.md)

To reproduce the CPU reconciliation from the retained run and exact execution checkout, disable CUDA visibility.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc009a \
  --run-root /path/to/attempt --manifest /path/to/frozen-manifest.jsonl \
  --output /path/to/fresh-archive
```

The archive index contains the original metrics, diagnostics and runner-log hashes. [Artifact index](training_results/index.json)
