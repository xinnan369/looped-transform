# LC-009G paired training

QPR then Unshared, in separate sequential processes on one RTX 3090. Both use physical batch 8, fresh seed 43, native 768 crops, BF16, 160 epochs, 45 updates per epoch and 7,200 updates per arm. The original internal ShanghaiTech B cohort supplies 57,600 crop exposures per arm. Warmup is 360 steps. LR, AdamW, EMA, thresholds, dataset transforms and validation are inherited.

QPR retains shifted shared blocks, loop normalization, HQR geometry and HQR, QP-LCU and QPR terms. Unshared retains the archived shifted unshared architecture and original midpoint and final objectives. The contrast covers the complete architecture and objective under the matched physical batch and seed.

The owner directive skips standalone CPU preflight, synthetic benchmarks, tests and another technical acceptance. The subsequent direction requests 160 epochs and waives the previous 1,800-second arm cap. Ordinary local-asset integrity and physical free-memory checks apply. Use sequential execution, no retries, downloads, probes or alternate settings. Training progress is queried only on request. [Owner directive](https://github.com/xinnan369/looped-transform/issues/69#issuecomment-7314244118)

Keep E36–40 and E40 as the Issue #69 comparisons. Report E156–160 and E160 separately for the expanded horizon. At each late window record the nine paired metrics and original eight historical gates. Pair E40 and E160 candidate comparisons by image with the existing seed-2000 bootstrap. Both ledgers come from scheduled EMA evaluation. End at STOP after the two planned arms or a runtime blocker.
