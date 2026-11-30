# LC-008C resources and future launcher

This issue used cached metadata and weights, generated CPU forward/backward fixtures, and CPU archive tests. Zero optimizer updates, real-image inference, GPU seconds, device probes, asset downloads and new dependencies. For the batch-two 768 geometry (147,456 dense slots), six alternated synthetic loss-only CPU repetitions had median forward/backward times of **2.766 ms binary** and **3.213 ms QACS** on two Torch threads. These timings measure the loss alone on CPU. The named extra FP32 working tensors are conservatively estimated at 4,718,592 bytes. The point model, inference reads and dense FLOPs are unchanged against S768-LN. GPU overhead and actual allocator peaks remain unmeasured. [Measured samples](initialization_audit.json) · [Loss](loss_design.md)

The new proposed one-attempt ceiling is **1,800 seconds** and **7,200 updates**, including setup, validation and cleanup. Historical charged times were 830.814 s for S768-LN and 946.913 s for LCSR. Applying a 25% margin to the larger observation plus 120 s gives a 1,303.641 s planning figure. The QACS setup uses actual physical free memory, initial/end activity snapshots and measured allocator peaks. Initial planning headroom is 3,486,515,200 bytes, twice the historical LN reservation plus twice the named QACS transient estimate. This is a starting headroom check. The allocator retains its normal settings. Never suspend or terminate unrelated jobs. Preserve partial progress on a real memory, finite-value, provenance or time failure. No retries, resume, disposable updates or downloads. [Frozen launch plan](../../configs/lc008c_launch.json)

After separate owner authorization and review on the exact execution head, use the existing WSL environment and a clean frozen checkout. Run the LF wrapper with a fresh output root outside the checkout.

```bash
bash scripts/run_lc008c.sh /path/to/exact-qacs-owner-authorization.json \
  /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl /path/to/fresh-qacs-result
```

The authorization record binds issue 49, fixed scope and limits, exact executing commit/tree and independently reviewed commit, independent review and owner references, plan/freeze/recipe file digests, canonical recipe digest, manifest, cache and initial state. The launcher rejects previous direct-launch and waiver fields. It verifies the source freeze, checks all untracked files at source verification and immediately before fit, uses a unique `~/.local/state/loopcrowd/lc008c-seed42.attempt.json` marker, and stops at the first failure. The wrapper uses 1,795 s plus a five-second TERM grace and preserves numeric exit status. The shared helper was checked with success, nonzero program exit, timeout and early-failure dummy processes in WSL. [Exact freeze](freeze_manifest.json) · [Shell and environment test evidence](test_results.md)

## Current owner direction

The project owner directed “进入QACS单组GPU正式训练” after the technical CPU acceptance of `9d8ec9a`. The launch accepts that new QACS-specific instruction only when tied to the exact executing commit and the original digests, limits and one-attempt lock. It keeps the independent review fields empty for this direct mode. The same-author technical comment remains technical evidence. The LCSR direct-launch instruction is rejected. No recipe, model, resource or scientific gate change is included. [CPU acceptance](https://github.com/xinnan369/looped-transform/pull/50#pullrequestreview-6108208221)
