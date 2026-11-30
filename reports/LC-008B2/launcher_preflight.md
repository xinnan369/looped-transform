# LC-008B2 launcher preflight

## Current CPU evidence

The launcher preflight verified the accepted LC-008B1 audit and recipe hashes, reproduced the same 93 common tensors and seed-42 post-init RNG, confirmed 65 added parameters and 1,598,983 total, and reconciled all 40 crop/image-order/LR and exposure rows against S768, U768 and S768-LN. It checks the frozen B manifest and the cached ResNet18 weights locally. It verifies the historical LN E40 parity record and 40 referenced native files without a replay. [Freeze manifest](freeze_manifest.json) · [Tests](test_results.md)

The wrapper scripts are LF and pass `bash -n`. WSL dummy commands test success, nonzero program exit, timeout, and early failure before command execution. The wrapper stores the numeric code and timestamps even when the inner process exits nonzero. No GPU probe was run.

## Future launch, after independent acceptance and separate owner authorization

Use a clean WSL checkout of the reviewed final PR head and the existing cached Python environment. The launcher checks tracked changes and untracked files at source verification and again immediately before fit. Put the fresh output directory outside the checkout so its logs and preflight artifacts do not trip that guard. The exact invocation for the later scope is shown below. The authorization and output paths will be provided with that scope.

```bash
bash scripts/run_lc008b2.sh /path/to/exact-owner-authorization.json \
  /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl /path/to/fresh-lc008b2-run
```

The input authorization must bind `issue=47`, `approval_scope`, `limits`, `code_commit`, `source_tree`, `reviewed_commit`, `independent_review`, `owner_message_ref`, `approved_at`, `config_sha256` (launch plan file), `freeze_manifest_sha256`, `recipe_file_sha256`, `recipe_sha256`, `manifest_sha256`, `weight_sha256`, and `initial_sha256`. The reviewed commit is the actual later reviewed PR head and equals the executing revision. The launch verifies the technical digests and requires the review and owner references as external attestations. Earlier reviews and budgets do not satisfy this record. [Launch plan](../../configs/lc008b2_launch.json)

After CPU provenance and cache checks, the runner atomically creates `~/.local/state/loopcrowd/lc008b2-seed42.attempt.json` before touching the device. A different output directory cannot rearm the attempt. The parent output must be fresh. A separate device preflight uses the original RTX 3090 BF16 execution environment, snapshots concurrent activity and requires actual free memory at least 4,127,064,064 bytes as a conservative starting headroom estimate. The number is not an allocator quota or measured peak. The runner preserves unrelated processes, records initial/end snapshots and measured allocator peaks, and stops on invalid evidence, insufficient real headroom, nonfinite output, OOM, or timeout. The GNU timeout envelope gives 1,795 seconds before TERM and five seconds before forced cleanup. The in-process guard also watches session time, phases, and successful updates. There are no retries, resume, disposable steps or downloads.

The future job uses fresh seed 42, 360/40 B images, 40×180=7,200 updates, crop 768, batch 2 BF16, tile 512/overlap 128, identical cache and train trajectory, AdamW and live BN/EMA .99, final loss plus .25 midpoint loss. Review actual costs later. Nominal dense deltas from PR #46 remain +26.19% training forward, +35.27% final-only and +.0037% four-readout validation, excluding further optional E40 export I/O. [Recipe](../../configs/lc008b1_lcsr.json) · [Prior resource report](../LC-008B1/resource_plan.md)

After the runner exits, the CPU reconciler uses the prior local LN replay directory. It works with a fresh archive path and returns nonzero when evidence is blocked.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m scripts.archive_lc008b2 \
  --run-root /path/to/fresh-lc008b2-run \
  --reference-ln /home/xinnan/loopcrowd-lc008a-run.LADCzY/replay/S768-LN \
  --output /path/to/fresh-local-archive
```

The owner subsequently directed this single launch explicitly with “直接启动训练”. The revised authorization supports that instruction when bound to the exact executing commit and all original digests and limits, and leaves independent-review fields empty for this path. The change applies to launch authorization, with the original CPU test matrix retained under its source and the direct path checked by targeted tests. [Authorization test](../../tests/test_lc008b2.py)
