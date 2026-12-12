# Proposed studies · No execution authorized in LC-039B

Keep the deployed B-Aux density graph at 1,637,505 parameters. Preserve native 512, overlap 128, K4, E80, EMA with live BN and the archived cohort, crop, initialization and optimizer bindings. Freeze all decisions before reading new predictions. These are proposed screening rules for observed cohorts. They do not alter the V8 results.

## 1 · LC-040A, progressive auxiliary weight

Prioritize SHB because 107 historical high images account for +2.632 of the +2.565 BJ−BD MAE gap. SHA low images benefited from auxiliary training. Test the hypothesis that strong early point supervision supports feature learning while late competition may hurt density fitting. The archived results do not identify a gradient mechanism.

Propose one schedule on both SHA299 and SHB400. Keep the original point-loss multiplier through E40, then linearly decay the multiplier to zero by E80. Keep the relative point loss terms and all density loss weights fixed. Compare seed 42 against the archived BJ and BD at the same seed. Report paired per-image changes and the full four-arm context, without selecting checkpoints or per-image settings.

Primary screen: reduce SHB full MAE below 12.5116 and historical high MAE below 26.5454, with BD 9.9462 and 18.7731 as reference targets. Require SHB RMSE ≤24.1448, GAME(3) ≤37.0724, and low/mid MAE increases ≤0.5 each relative to 3.1463 and 7.7497. Guard SHA MAE ≤74.2022 (1% above BJ 73.4675), RMSE ≤126.9774 (3% above 123.2790), and GAME(3) ≤130.9606 (3% above 127.1462). Publish any trade-off. Confirmation would require the same schedule at seeds 43 and 44.

## 2 · LC-041A, density prior and log-count supervision

BD-R restored mass yet increased empty-scene counts sharply relative to BJ. Test a separate fixed BJ intervention on NWPU with the same seed-42 split and public validation. Initialize density output weights at zero and the bias at inverse-softplus of the frozen E1 target mass per valid stride-four cell. Use the LC-033A SmoothL1 log1p count difference at both readouts (beta 1, weight 0.1). Keep original BJ point supervision and midpoint weighting fixed. This joint intervention can test transfer, with separate ablations needed to attribute a mechanism.

Primary screen: lower full MAE below BJ 107.8844. Require the 495-case MAE ≤69.9321, >500 MAE ≤429.9122, RMSE ≤552.7411, GAME(3) ≤135.6060, absolute bias <97.9639, and empty mean ≤4.3597 (10% tolerance above 3.9634). Report each extreme, all count bands, E40/E80 mass ratios and the original BD and BD-R comparators. Use full-precision baselines for relative guards. No inference-time calibration.

## Separate scale confirmation

A matched SHB-only BJ/UJ comparison at 512 and 768 across seeds 42–44 is worth proposing. Both sizes have zero SHB padding. Reuse verified 512 predictions and seed-42 BJ 768. Measure the seed-wise interaction (BJ768 − BJ512) − (UJ768 − UJ512) in MAE, plus the paired high-group and spatial-error changes. Report each seed and sample SD. Keep 1024 exploratory. The NWPU deterioration and absent cross-seed scale data preclude a general protocol change.
