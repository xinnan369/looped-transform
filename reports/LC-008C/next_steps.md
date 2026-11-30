# LC-008C handoff

Stop at technical acceptance of the stacked draft. The next scope is one fresh QACS screen under a separate exact-commit authorization. The prior LCSR direct-launch record does not authorize QACS. Keep the failed LCSR result and the Shared-2 baseline. [Launch envelope](resource_plan.md) · [Frozen scientific protocol](protocol.md)

After the single run exits, use the existing environment with GPU visibility disabled to reconcile the evidence.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008c \
  --run-root /path/to/qacs-result --output /path/to/fresh-local-archive
```

Report actual training time, allocator peaks, all primary gates and E40 diagnostics. Preserve failure evidence when applicable. Broader selection requires evidence beyond this one seed.
