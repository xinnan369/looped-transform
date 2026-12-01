# HQR prospective resource envelope

| Native path | LN and U768 fusion reads | HQR fusion reads | LN and U768 dense GFLOPs | HQR dense GFLOPs |
| --- | ---: | ---: | ---: | ---: |
| Final only, 512 | 1 | 2 | 41.144 | 55.690 |
| Midpoint and final, 768 per crop | 2 | 2 | 124.690 | 124.748 |
| Four-stage and E40 validation, 512 | 4 | 4 | 84.744 | 84.770 |

Estimates count two FLOPs per MAC. The final-only path adds 7,247,757,312 fusion MAC, 12,582,912 native midpoint offset MAC and 12,845,056 updater MAC per tile. Final-only dense arithmetic rises 35.35% relative to both LN and U768. The training path adds 28,901,376 updater MAC per crop with the same fusion count. Stable ranking, normalization, geometry arithmetic, memory traffic and launch overhead are outside the dense estimates. Batch-two spacing and precise GT add 3,538,944 bytes of FP64 targets. The rank path addresses 147,456 slots per batch and requires temporary scores, indices and masks. The retained midpoint coordinate state is four FP32 values per cell. No process peak is inferred from these arrays.

The estimate uses the larger of archived LN, U768 and LCPR charged times with a 25% reserve. U768 is the largest at 1,283.194 s, giving a planning total of 1,604 s against the proposed 1,800 s envelope. This is a conditional forecast. The synthetic CPU timing uses generated data and does not measure GPU throughput. The launcher requires 4 GiB live physical headroom, preserves other jobs, sets no allocator quota, records actual process peaks and uses one attempt. It requires a clean tracked/untracked checkout before launch and pre-fit, and keeps the phase log and exit evidence on error or timeout. [Audit](initialization_audit.json) · [Launcher](../../scripts/run_lc009a.sh)


## Synthetic CPU timing

| BF16-autocast forward, 64 px batch one | LN median ms | U768 median ms | HQR median ms |
| --- | ---: | ---: | ---: |
| final only | 357.420 | 370.265 | 611.886 |
| midpoint final | 583.863 | 552.516 | 604.355 |
| four stage | 1013.084 | 889.049 | 997.499 |

The separate generated FP32 rank-only forward/backward at batch two and 768 px had a 6.904 ms CPU median. It excludes the image model and optimizer.
