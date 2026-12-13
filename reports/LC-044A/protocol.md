# LC-044A · Scheduled empty-count supervision

Issue #145, accepted parent 3e823a7059840bbcf57579531826740b5872d5d6. One seed-42 BJ-LS development screen on previously observed NWPU public validation. Retain the earlier failed screens, BJ-L, BJ-R, BJ-P and V8.

## Intervention

Start from the exact BJ-L initialization and cached ImageNet backbone. No prior. Keep shared K4, full HQR, QP-LCU and QPC point supervision. For each crop compute FP32 valid mass P and detached target T. At both readouts, positive crops always use log1p(P) minus log1p(T). Check that T equals zero exactly when the annotated crop is empty. On those crops use (1−α) log1p(P) + α P. At α=0 execute BJ-L directly and at α=1 execute BJ-LH directly. Use one SmoothL1 with beta 1 after mixing, count weight 0.1, unchanged spatial error and a single crop mean. Midpoint weight 0.25, final weight 1.

Set α to 0 through E40, then (1−cos(π(e−40)/30))/2 at E41–69, then exactly 1 from E70 through E80. The detached absolute empty count slope before objective weights is min(|r|,1) times ((1−α)/(1+P)+α). It describes the scalar loss and does not establish parameter-gradient causality.

## Execution and checks

Run the full CPU tests, legacy fingerprints, scripts.audit_lc041a on only train and public val, and scripts.run_lc044a freeze. The frozen [schedule](schedule.csv) uses 389 updates per epoch. Each step records its FP32 coefficient. Match all historical manifests, crop/image hashes, sampled GT, padding, overflow and learning rates exactly. Compare E1–40 step losses and final predicted mass with BJ-L, retaining numerical differences. As an operational interpretation of substantive divergence, stop if an epoch's mean loss or batch-size-weighted mean predicted mass differs by more than 1% plus 0.000001 absolute tolerance. This guard is separate from the evaluation gates.

One private worker directory, RTX 3090 with 12 GiB free or more, shared 10800-second cap, no retries or resume. Use 3109 training images, crop 768, batch 8 with last 5, workers 4, BF16, AdamW LR 0.0002 WD 0.01, warmup 1556 and cosine floor 0.00002. Complete 31120 updates and 248720 crops. Seal E80 EMA 0.99 and live BN before evaluating. No intermediate validation or selection. Require six point tensors removed, 1639451 trainable and 1637505 deployed parameters, 40364195840 final FLOPs and strict synthetic FP32/BF16 parity.

## Analysis and stop

One pruned density-only native 512 overlap 128 BF16 K4 batch-one sweep with fractional ownership. Use all 500 images, original GT for counts and cleaned GT for GAME. Include all 35 empty cases including 3348 and descriptive leave-one-out means. Separate >500 and >5000 from the secondary 495-case set excluding only 3146, 3234, 3353, 3408 and 3587. Use 2000 common paired image draws with seed 2000 for differences versus BJ-L, BJ-LH, BJ-R and BJ. Recompute nonlinear metrics on each draw. Intervals are nominal 95% conditional on seed 42.

Retain exact seven primary BJ and four secondary criteria from LC-042A. Report MAE below 80 separately. Compare weighted mass ratios and empty errors at E40/E70/E80. Preserve negative results. Close the NWPU background-loss search on failure. Stop for review regardless of outcome. No extra training, calibration, hidden split, submissions, downloads, model replacement or fusion.
