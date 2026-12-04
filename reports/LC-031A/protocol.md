# LC-031A · Frozen SHA→NWPU-Crowd protocol

[Issue #117](https://github.com/xinnan369/looped-transform/issues/117) and [the reviewed base](https://github.com/xinnan369/looped-transform/pull/116) govern this experiment. The target is the official NWPU-Crowd public validation set of 500 images. The local Windows root is E:/date/NWPU-Crowd. The official split rows identify images and scene metadata. Image-level human_num and points come from paired JSON/MAT members. [NWPU documentation](https://gjy3035.github.io/NWPU-Crowd-Sample-Code/).

Original counts define MAE, RMSE, mathematical MSE, bias, NAE and strata. Valid in-frame points alone define GAME. Every excluded point is recorded in local CPU evidence. Exact JPEG-byte overlap against both SHA split manifests defines the sensitivity subset, when needed.

The byte-hashed validation list fixes membership and ordering. In the supplied split, 3098 is a validation image and 3169 is a training image. The official 3265.jpg contains PNG data and 3303.jpg is an MPO. Both files are checked against the original images_part4.zip and decoded at native resolution. For the MPO, the evaluator reads the default first frame.

The four SHA E80/EMA3040 arms run serially on one RTX 3090 with at least 12 GiB free. The bound is 7,200 seconds, 2,000 model-image traversals and zero optimizer updates. Native 512-pixel BF16 tiles with overlap 128 use the reviewed decoder and fractional density ownership. Joint models deploy only the density graph after synthetic parity. Original checkpoints stay local and immutable. A failed gate or inference run stops execution.

Per-image results record the continuous prediction and native geometry. The CPU archive reopens each saved map, verifies its SHA-256 and recomputes the counts and GAME. The image bootstrap shares 2,000 draws seeded with 2000 across all arms. RMSE is computed independently per arm for each draw before forming the contrasts. Positive-count NAE lists its denominator, and zero-person images have a separate error and false-positive mass summary. Exact density bounds are 0, 1–100, 101–500, 501–5000, and over 5000. Group SSE and group SSE divided by total cohort size are reported.
