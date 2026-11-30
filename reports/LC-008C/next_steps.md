# LC-008C handoff

The single QACS run has completed and missed the joint gate. Review the result and retain it alongside the failed LCSR result and the formal Shared-2 baseline. The QACS result is from seed 42. Broader selection requires evidence beyond this one seed. [Result report](training_results.md) · [Frozen scientific protocol](protocol.md)

To reproduce the CPU reconciliation from the sealed run directory, use the existing environment with GPU visibility disabled.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008c \
  --run-root /path/to/qacs-result --output /path/to/fresh-local-archive
```

The artifact index records the hashes for the archived metrics, execution evidence and E40 diagnostics. [Artifact index](training_results/index.json)
