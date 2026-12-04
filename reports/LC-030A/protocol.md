# LC-030A · Sharing × point auxiliary supervision

The reviewed SHB base is PR #112. SHA BD and BJ come from PR #108 and SHA UD uses the frozen PR #110 archive, which is still pending its separate review. SHA BJ was scored as full dual density output. A CPU synthetic comparison can establish pruning parity only on its synthetic probes. SHB BJ was scored on its single-head deployment. No archived arm is retrained or rescored.

Train SHA UJ, SHB UJ, and SHB UD in that order. The unshared arms port the four-block initialization from LC-027A, with the common seed 42 stream and independent streams 42002, 42003 and 42004. Both unshared modes remove unused later block norms and use the existing step-specific LoopNorm/time gates, backbone and decoder. UJ keeps the B-Aux training objectives. UD uses only the identical Gaussian density loss. No spatial residual is used.

All three arms use E80/B8 with the original dataset-specific schedule and exact exposure hashes. SHA makes 3,040 updates and SHB makes 4,000 per arm. Combined training and evaluation GPU cap is 16,200 seconds. Separate processes start the two datasets to ensure the idle gate sees a fresh CUDA context. No real image is used for synthetic CPU checks.

All three E80 EMA plus live BN seals are required before any official sweep. UJ is strictly mapped into the UD deployment graph and verified on three FP32 and BF16 shapes. The once-only official sweeps total 814 model-images. Four-arm paired bootstrap uses the same image resamples for every factorial contrast and recomputes each RMSE before forming the interaction. Results are reported separately by dataset at one seed. Owner review determines adoption.
