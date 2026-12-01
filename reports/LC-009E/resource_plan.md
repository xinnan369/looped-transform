# QP-LCU resource plan

The metadata audit iterated 14,400 native crops in 7,200 batches. It reconciled 1,395,429 assigned anchor exposures, 180 overflow head exposures and 398,631 out-of-crop head exposures. All original full-image heads remain available to the ambiguity query. The maximum observed batch contains **866** anchors and bounds enumeration at **13,856** slots. The frozen data has 0 partially padded crops. Generated tests exercise padding.

The 16-pixel full-image index has 3,072 padded bins and at most 19 original GT IDs in any bin. At most 2,048 decoded candidate rows reach a single FP64 query chunk. Estimated live query tensor payload is bounded by 3,735,552 bytes. Extra fixed metadata transfer is 271,568 bytes per batch. The payload estimate covers query tensors and excludes allocator workspaces and the existing HQR model.

| Generated CPU batch | Anchors | Forward/backward median ms | Observed maximum ms | Batch packing median ms |
| --- | ---: | ---: | ---: | ---: |
| Typical | 171 | 3.432 | 4.438 | 0.578 |
| Maximum observed | 866 | 10.439 | 11.050 | 0.559 |

Planning total **1,366 s** against **1,800 s**. The estimate starts from the exact HQR archived charged time with 25% reserve and adds worst-size median CPU auxiliary and batch packing costs across all 7,200 updates plus the copy term at an assumed 8 GB/s. Device transfer bandwidth, synchronization and achieved throughput remain unmeasured. The auxiliary path has dynamic compact gathers that can synchronize the device. This planning result depends on the historical reserve and the later physical 4 GiB headroom check. The launcher applies the hard time limit and allows one attempt.

Inference uses the original HQR graph and parameter count. HQR retains its prior final-only 55.690 estimated dense GFLOPs versus U768 at 41.144 per 512 px tile. [Audit](initialization_audit.json)
