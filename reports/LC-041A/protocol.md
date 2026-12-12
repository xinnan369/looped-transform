# LC-041A · NWPU BJ-R

Issue #139, stacked on accepted PR #138 at 1ae02b7783b0d11cfa23d7af08fe623dad3c031d. This is a joint transfer screen on previously observed public validation. It cannot identify the separate effects of initialization and count supervision. No model selection, calibration, test access, submissions, new downloads, paper changes or automatic follow-up.

## Fixed training

Start the original LC-032A BJ seed 42 from the bound ImageNet cache. Retain the original zero density weights. Only the density bias changes. Reproduce LC-033A from 182245 cropped heads and 113909592 valid stride-four cells in E1, with inverse softplus bias −6.437008363206203. Only the training manifest contributes to this statistic. Replay the original shared BD geometry and optimizer schedule for exposure verification against every BJ epoch. During training use BJ point targets with NWPU crop bins.

At each density readout, sum masked predicted and Gaussian target mass separately per crop in FP32. Keep the original spatial term and add 0.1 times SmoothL1 of the log1p mass difference with beta 1, averaged over crops. Midpoint has weight 0.25 and final has weight 1. Preserve the full BJ point objective with HQR, QP-LCU and QPC. No progressive weighting.

One RTX 3090 with at least 12 GiB free, one attempt and a combined 10800 second cap. Train on 3109 records, batch 8 with final 5, crop 768, workers 4, AdamW, BF16, warmup 1556, 389 updates per epoch for 80 epochs. No resume. Seal the final EMA with live BN at step 31120 before validation. Prune six point-only tensors from the 1639451-parameter model. Require exact FP32 and BF16 synthetic parity and 1637505 parameters with 40364195840 nominal final FLOPs.

## Frozen comparisons

One public validation sweep on 500 images, K4 native 512 overlap 128 BF16 batch 1 and fractional ownership. Use original counts for count errors, cleaned coordinates for GAME, positive counts for NAE. Pair in official ID order with BJ, BD and BD-R. Bootstrap differences are BJ-R minus control, 2000 paired resamples with seed 2000, nominal percentile 95% intervals conditional on seed 42.

Require strict improvement on BJ MAE and absolute bias. Require no increase in RMSE, GAME3, MAE above 500 and MAE after excluding IDs 3146, 3234, 3353, 3408 and 3587. Empty mean may reach 1.10 times BJ. Use the exact frozen limits. Report the five original bands separately and each extreme. Report E40/E80 final mass ratios from batch-size-weighted predictions and targets.

## Execution

With local cache and PYTHONPATH=src:.:tests, run the suite for LC-026A, 028A, 032A, 033A, 040A and 041A and python -m scripts.audit_lc041a on CPU. Record both in tests.txt. Commit implementation, then run python -m scripts.run_lc041a freeze and commit the freeze. Run the train and eval phases of that module with the same fresh local run directory in separate processes under the common deadline. Archive with python -m scripts.archive_lc041a RUN. Publish compact evidence only and stop for review.
