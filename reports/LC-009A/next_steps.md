# LC-009A review handoff

Review the CPU freeze and stronger U768 gates. Any later single run requires a real technical review referring to the exact execution head and a separate HQR owner record, together with the execution tree, plan, freeze, recipe and asset digests. The original review authorship and scope remain part of the record. [Protocol](protocol.md) · [Resource plan](resource_plan.md)

Reconcile any separately authorized attempt from its retained directory with CUDA visibility disabled.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc009a \
  --run-root /path/to/attempt --manifest /path/to/frozen-manifest.jsonl \
  --output /path/to/fresh-archive
```

Publish the joint verdict, resource counters, original metrics and any partial evidence. `next_execution=STOP` applies to all outcomes. Preserve the old results and baseline independently of the new screen. [Diagnostic schema](diagnostic_schema.md)
