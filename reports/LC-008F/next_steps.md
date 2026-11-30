# LC-008F handoff

Review the CPU freeze and resource projection in the stacked draft. Bind any subsequent final run to the exact reviewed head, source tree, plan, freeze, recipe, assets and a separate LCPR-scoped owner record. Retain the actual GitHub technical review and its authorship. Prior owner records for other mechanisms do not cover this screen. [Frozen protocol](protocol.md) · [Resource plan](resource_plan.md)

After the single authorized attempt, reconcile the retained output with GPU visibility disabled.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008f \
  --run-root /path/to/attempt --manifest /path/to/frozen-manifest.jsonl \
  --output /path/to/fresh-cpu-archive
```

Publish the measured gate, run logs and any partial evidence for retrospective review. Advance no further mechanisms under this research line. [Stop rule](protocol.md)
