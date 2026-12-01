# LC-009F QPR resource plan

QPR adds **65.400 GFLOPs** per native 768 batch two from one fusion convolution and its logits/offset heads, about **26.21%** of the previously estimated dense training-forward arithmetic. The new decoder operates without backpropagation. Estimated transient decoder tensor payload is 368,934,912 bytes using a conservative FP32/BF16 workspace estimate. The host index is reused. The two stage queries bound final/teacher geometry to 1,732 anchor rows over both reads and 1,579,584 bytes of additional query payload. Device transfer adds 0 bytes for QPR metadata. These payload estimates cover tensors and exclude allocator workspaces and the existing model.

| Generated native-768 CPU test | Median ms | Maximum observed ms |
| --- | ---: | ---: |
| Detached BF16 stage-3 decoder on batch-two tensors | 76941.435 | 79289.966 |
| QPR loss and backward with retained full-index width and 866 anchors | 2.291 | 4.306 |

Planning total **1,420 s** against the **1,800 s** cap. Start from QP-LCU's 995.961 charged seconds. Estimate extra decoder cost by scaling its full archived training phase of 482.419 s by the dense-forward increment to obtain 126.455 s. Apply a 25% reserve to that combined subtotal and add the measured worst-size CPU median loss/check overhead over 7,200 steps. Generated CPU decoder timing validates the native shape and bounds the CPU budget of preflight. The forecast uses historical GPU phase scaling and CPU query cost as proxies. GPU timing, effective synchronization and peak allocation remain to be measured on the formal run. The launcher requires measured 4 GiB physical free headroom and the 1,800 s hard cap. [Initialization audit](initialization_audit.json)

Inference shares the original HQR and QP-LCU path and parameter count.
