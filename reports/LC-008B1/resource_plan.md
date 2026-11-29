# LC-008B1 resource plan

## CPU measurements

The [initialization audit](initialization_audit.json) records five paired, alternated BF16-autocast CPU timings per path after warmup, using two Torch threads and synthetic zero images at 192 px for midpoint/final and 128 px for the other paths. The full-size BF16 CPU timing attempt was stopped because it was slow. Nominal full-size FLOPs combine the accepted baseline profile with exact per-cell added operations, checked against the observed delta from the small synthetic profile. All timings are forward-only with the model in eval mode. These timings do not predict GPU throughput or include a backward pass or optimizer. Dense FLOPs count convolutions, attention arithmetic and linear multiply-adds at two FLOPs per multiply-add. They exclude copies, activation functions and normalization. LCSR adds a classification-only read where stage 3 was previously absent and adds only the MLP to a four-readout pass.

| Path | Full-size dense FLOPs, base → LCSR | Change | CPU proxy, median base → LCSR | Extra named FP32 tensor bytes at full size |
| --- | ---: | ---: | ---: | ---: |
| 768 midpoint + final, batch 2 | 249.381 G → 314.681 G | +26.19% | 192 px, 4.944 → 6.533 s | 324,993,024 |
| 512 four readouts, batch 1 | 84.743815 G → 84.746961 G | +0.0037% | 128 px, 3.623 → 3.648 s | 4,980,736 |
| 512 final only, batch 1 | 41.144 G → 55.655 G | +35.27% | 128 px, 1.252 → 2.066 s | 72,220,672 |

## Prospectively budget one fresh training run

LC-007L used 830.814 charged seconds and peaked at 1,738,539,008 bytes of allocator reservation. This run's train graph gains the extra stage-3 classifier and the adapter. Existing four-readout EMA/live validation reuses stage3 and adds only the adapter. The projection scales historical training and validation by their nominal dense ratios and keeps other historical phases unchanged. This gives 920.278 seconds projected and 1,270.348 seconds with a 25% plus 120-second planning margin. The proposed hard scope is a single run, 1,800 charged seconds including setup, validation and cleanup, 7,200 successful updates, zero retries, zero disposable updates, and zero downloads. The [protocol](protocol.md) defines the recipe and decision rules. It does not grant authorization.

For the execution request use real GPU headroom and snapshots of concurrent activity, with no allocator cap or fraction. Inspect actual free GPU memory and other active jobs before starting. Record allocated/reserved peaks and elapsed phases from the future run. Estimate incremental memory conservatively by adding FP32 named stage-3 decoder/fusion and adapter/retained score tensors. The extra stage-3 score is detached and its transient decode graph is released. The planning headroom estimate is 4,127,064,064 bytes, twice the historical reservation plus twice the incremental named-tensor sum. The named-tensor estimate omits allocator fragmentation, convolution workspaces, framework caches and kernel-specific gradients. It neither measures peak nor sets a cap. Stop on insufficient real headroom, OOM, nonfinite output, mismatched provenance or exhausted time. Protect unrelated jobs and preserve partial evidence.

Future execution uses a dedicated authorization-bound LF wrapper and a recorded inner exit status. Ensure the wrapper propagates exit and timeout codes numerically and passes `bash -n` before use. GPU timing, GPU memory use and scientific outcomes are unmeasured for LCSR. [Historical execution](../LC-007L/training_results/run_evidence.json) · [Handoff](next_steps.md)
