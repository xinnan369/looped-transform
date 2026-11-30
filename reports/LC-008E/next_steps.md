# LC-008E review handoff

Review the single-run result, presence-only gates, and secondary fusion and high-density diagnostics. The run missed the joint gate. Keep the formal Shared-2 baseline, the historical S768-LN result, LC-008A2 `NONE`, and negative LCSR, QACS and DQS evidence. [Training results](training_results.md)

To reproduce the CPU reconciliation from the exact execution checkout and retained run directory, disable CUDA visibility.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008e \
  --run-root /path/to/dqs-attempt --manifest /path/to/frozen-manifest.jsonl \
  --output /path/to/fresh-cpu-archive
```

One seed and one validation cohort constrain the scientific interpretation. [Artifact index](training_results/index.json)
