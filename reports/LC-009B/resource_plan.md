# HQR-PRS resource plan

The two largest cleaned training images contain 576 and 575 heads. A batch can contain at most **1,151** assigned positives under the frozen crop and slot rules. The HQR archive gives about **194** per batch. The unordered pair upper bound is 661,825. Each block holds at most 147,328 pair positions, and the estimated additional live tensor payload is at most 2,541,408 bytes. This payload estimate excludes allocator workspaces and the existing HQR model and objective. Backward recomputes blocks and saves only scores, tiers and the normalizer.

| Generated CPU case, forward with telemetry plus backward | Positives | Median ms | Maximum observed ms |
| --- | ---: | ---: | ---: |
| Typical | 194 | 0.877 | 0.941 |
| Upper bound | 1151 | 8.899 | 11.461 |

The planning total is **1,669 s** against 1,800 s. It adds the worst-size CPU median across all 7,200 steps to the 1,604 s reserved historical envelope. HQR itself took 1,028.478 charged seconds. Device launch and synchronization costs differ from CPU measurements. The launcher checks 4 GiB of physical headroom before fitting, preserves other jobs and records actual allocations. There is no allocator quota or disposable update.

PRS adds **zero inference work and zero parameters** to the 1,599,706-parameter HQR model. HQR final-only cost remains 55.690 estimated dense GFLOPs versus U768 at 41.144 (+35.35%). The HQR training and four-stage validation costs remain 124.748 per 768 crop and 84.770 per 512 tile before the sorting arithmetic. [Initialization and resource audit](initialization_audit.json)
