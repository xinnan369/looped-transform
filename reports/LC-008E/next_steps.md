# LC-008E review handoff

Review the single-mechanism CPU freeze, including full-image train-only spacing, masking, p-only metric parity, the fused ranking label, and checkpoint/exposure provenance. The historical S768-LN result, LC-008A2 `NONE`, negative LCSR and QACS results, and the formal Shared-2 baseline remain the basis for any eventual interpretation. [Loss design](loss_design.md) · [Test evidence](test_results.md)

The next proposed execution is one separately reviewed and authorized DQS run at the exact execution commit. Use its own owner record and a clean WSL checkout with the frozen cached assets. The earlier LCSR and QACS records cover their own runs. This issue leaves GPU execution pending. [Protocol](protocol.md) · [Resource plan](resource_plan.md)

After any separately authorized attempt, the CPU archive reconciles the existing output using disabled CUDA visibility. The same command preserves available evidence if the attempt stops before completion.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008e \
  --run-root /path/to/dqs-attempt --manifest /path/to/frozen-manifest.jsonl \
  --output /path/to/fresh-cpu-archive
```

Use p-only gates for the scientific decision. Report fused ranking, high-density FN attribution and both loss drifts separately, including any missing comparator artifacts. A result on one seed carries the same scope limits as the historical controls.
