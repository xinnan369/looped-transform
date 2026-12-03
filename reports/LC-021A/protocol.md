# LC-021A · Full-train SHB factorial

The derived manifest uses the 400 original official training images in lexical image-ID order and preserves all 316 original test records. It preserves the audited OOB policy. The 400 training images contain 49,151 cleaned and 49,280 original labels. The test images contain 39,121 cleaned and 39,208 original labels.

The five independent seed-42 starts share the 768-pixel crop schedule, batch size 2, 200 updates per epoch, 400 warmup updates and 40 epochs. A–D share continuous-time K4, LoopNorm and QP-LCU. A/B have HQR and C/D drop HQR. A/C retain shifting and B/D remove shifting. U uses the matched full-train recipe with the historical shifted Unshared-4 architecture. A–D are the two-factor comparison. U differs in several architectural mechanisms.

The explicit train-only path records per-update loss and gradient norms and seals a unique-parameter EMA checkpoint with live BN at E40 step 8000. It has zero validation sweeps and uses no best-epoch selection or resume. Frozen GPU budget includes the five serial training arms and subsequent official sweeps.

All five E40 checkpoints must pass archive binding before the test freeze. Each new checkpoint scores the same 316 images once. Count uses owned score > 0.31, transferred prospectively from LC-020A. Local nAP uses the original raw pool above 0.05 and cleaned GT. Density strata use the historical LC-012A training-only SHB boundaries 82.65177408854167 and 180.98619249131943 heads/Mpx. They are shared across arms. The bootstrap uses 2,000 paired images draws with seed 2000 and recomputes pooled AP. This previously exposed SHB benchmark supports screening. SHA remains sealed.

[Issue #97](https://github.com/xinnan369/looped-transform/issues/97) · [Reviewed LC-020A base](https://github.com/xinnan369/looped-transform/pull/96)
