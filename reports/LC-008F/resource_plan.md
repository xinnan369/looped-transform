# LCPR prospective resource envelope

The operation counts below count two FLOPs per MAC in the dense Conv/Linear/attention total. Fusion activation, normalization, concatenation, interpolation and synchronization costs are outside that estimate. The synthetic CPU measurements isolate batch-one BF16-autocast paths at 128 px. The midpoint/final timing includes backward with no optimizer step. These measurements have a different size, batch and hardware from the prospective GPU run. [Initialization and resource audit](initialization_audit.json)

| Path | LN to LCPR fusion reads | LN dense GFLOPs | LCPR dense GFLOPs | LCPR shared updater MAC |
| --- | ---: | ---: | ---: | ---: |
| Final only, 512 | 1 → 3 | 41.144 | 70.186 | 25,690,112 |
| Midpoint/final, 768 per crop | 2 → 3 | 124.690 | 157.364 | 57,802,752 |
| Four-stage validation, 512 | 4 → 4 | 84.744 | 84.745 | 25,690,112 |
| E40 same-forward lane, 512 | 4 → 4 | 84.744 | 84.795 | 25,690,112 |

One 768 fusion adds about 16.307 billion MAC per crop; two 512 fusions add about 14.496 billion MAC per tile. The midpoint/final dense estimate grows 26.2%, and final-only grows 70.6%. In routine four-stage validation the two native late offset reads are replaced by the updater. The E40 diagnostic restores the native reads for the paired comparison. Shape hooks verify these deltas. The extra fusion is the dominant arithmetic cost. A single additional BF16 fusion feature map at 768 batch two is about 27 MiB, before backward activations and concatenated inputs. These estimates do not measure process allocation.

The planning gate scales the larger archived LN/DQS GPU elapsed time (888.761 charged seconds) by 1.262 for the training path, then adds a 25% reserve, yielding 1,403 seconds. This provides a conditional fit within the proposed 1,800 seconds. Real-time cost can vary with memory traffic, validation workload and concurrent jobs. The launcher checks live headroom of 4 GiB and retains background jobs, with no allocator quota. It records charged time, process peak and phase logs. It sends TERM at 1,795 seconds within the 1,800-second wall limit and retains partial evidence on failure. The nonblocking lock and persistent single-attempt marker prevent concurrent or repeated LCPR execution. [Launch plan](../../configs/lc008f_launch.json) · [Wrapper](../../scripts/run_lc008f.sh)


## Synthetic CPU measurements

| 128 px batch-one BF16-autocast path | LN median ms | LCPR median ms |
| --- | ---: | ---: |
| final only | 1262.236 | 2962.050 |
| midpoint final | 4056.508 | 5441.702 |
| four stage | 3657.341 | 3661.907 |
| e40 native diagnostic | 3629.160 | 3629.757 |
