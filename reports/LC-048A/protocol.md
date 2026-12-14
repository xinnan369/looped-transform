# LC-048A · Backbone depth versus feature width

Issue #153. Parent 62306f3. Retain LC-040A BJ-P, historical failures and NWPU caveats. No new data, dependencies, NWPU execution, paper revision, combinations, retries, extra seeds, calibration or follow-up.

## Capacity and initialization

Compare B and W separately against the historical BJ-P (1,637,505 deployment parameters and 40,364,195,840 nominal final512 FLOPs). Hard caps per deployment are 3 million parameters and 65 billion FLOPs. Apply scripts/profile.py dense_flops. Report measured elapsed sweep time per image separately.

B appends two stride-one BasicBlock(128,128) after pretrained layer2. Kaiming fan-out, standard BN defaults except zero second gamma. A CPU RNG fork seeded 42048 after common initialization isolates the new, untrained blocks. Verify identical common tensors, downstream RNG and an exact initial evaluation identity on nonnegative layer2 features.

W preserves cached R18 through layer2 and uses seed 42 for resized modules. Width 240, FFN 960, six heads of 40, GN24, four coordinate outputs from 244 channels. The existing continuous-time MLP emits three sets of per-channel scales, so W reshapes 720 outputs to 3 × 240. No scalar redesign. Resized tensors differ from the original. The legacy 192 graph and historical fingerprints stay fixed.

## Execution

Run scripts.prepare_lc048a and the CPU regression suite offline. Verify the exact prepared plan digest, four-model initialization, strict six-tensor pruning, FP32/BF16 parity, native tile and GAME geometry. Rehearse the archive with historical data in temporary storage, then run the same frozen preflight as the worker. Both ShanghaiTech source and derived manifests are bound, including SHA train/IMG_121 exclusion and test/IMG_98 retention.

Order SHB-BJ-P-B, SHA-BJ-P-B, SHB-BJ-P-W, SHA-BJ-P-W. One RTX 3090, at least 12 GiB free per arm. Separate 5,400-second caps per architecture including evaluation, 10,800 seconds combined. One attempt. Stop on nonfinite values, OOM, budget, missing data or binding failure. Preserve incomplete evidence.

Keep K4 shared, window 8 unshifted, 768 crops, batch 8 (SHA ends with 3), four workers, BF16, AdamW .0002 with .01 decay, 5% warmup and cosine to .00002, EMA .99 and live BN. E1–40 point weight 1, E41–69 .1 + .45 × (1 + cos(π(e−40)/30)), E70–80 .1. Scale the entire point objective including HQR .05, QP-LCU .02, QPC .05 and midpoint .25. Original relative density term, final plus .25 midpoint. Compare exposure fingerprints without requiring equal losses across capacities. No validation or selection. Seal all four E80 deployments before 996 final density-only predictions at native512 overlap128 BF16 batch one with fractional ownership.

## Decisions

Per arm and dataset require MAE strictly below BJ-P and RMSE and GAME3 no greater. SHA thresholds are 72.77352509310042, 119.47843035759472 and 124.9917318581525. SHB thresholds are 10.533779316303722, 20.426712641102355 and 33.149165347986276. Aspirations SHA below 70 and SHB below 10 are separate.

Original counts for error and positive NAE, cleaned points for GAME0–3 and historical heads/MP bands. Report count bands and subgroup contribution to overall MAE difference. Sorted paired IDs with 2,000 shared draws per subgroup from seed 2000. Recompute nonlinear metrics per draw. Nominal percentile 95% intervals for B minus BJ-P, W minus BJ-P and B minus W. Negative error differences favor the first arm. Signed bias is directional. Previously seen cohorts, one seed, no empty scenes or matched expanded unshared model. No general sharing claim or automatic winner.
