# LC-054A · Paired adaptive tiling (Issue 165)

Parent: codex/lc053a-ujp-three-seeds at 6b8f94771fa288bdf336499836875acdfba66766, the technically accepted #164. Only this stacked branch; no changes to historical reports, 512 main protocol or manuscript. LC-053A joint-accuracy failure and LC-049A STOP stand. No training, tuning, network acquisition, rescaling, test-set submission, hidden NWPU split, threshold search or successor issue.

## Cohorts, architecture and representations

SHA official test 182 (keep test/IMG_98; its training duplicate was removed), SHB official test 316; each BJ-P and UJ-P seed 42,43,44. NWPU public val 500: both models, seed 42 only. Exactly 14 original E80 checkpoints: LC-040A/046A Shanghai seed42; LC-052A/053A Shanghai seed43/44; LC-047A NWPU seed42. Restore optimizer-independent FP32 parameter EMA with live BN buffers, verify byte hashes, source/config digests, epoch, EMA step, all deployment keys and state. Remove exactly six point-head-only keys; no old BJ substitutions. BJ-P = 1,637,505 parameters, one shared core ×4; UJ-P = 2,969,793, four distinct cores. Equally four calls and final density only, frozen eval/inference_mode; batch one, CUDA BF16 autocast with FP32 density. Synthetic CPU 1024 check for each deployed architecture.

Do not inspect public labels to choose the size: validate geometry from all actual image headers first, then verify every allowlisted input's published archive digest, raw GT / cleaned points, dimensions and ID. NWPU reads only val.txt, allowlisted val JPEGs and the corresponding 500 named members of jsons.zip. LC054A_NWPU_VAL_ROOT optionally rebinds the **same bytes** when WSL's old E mount is stale; filenames alone do not prove equivalence. No hidden test images/labels or download.

## Tiling, pairing and failure gates

Use LC-039A normalization and zero padding, no resize; tile_axis nominal overlap 128 and terminal end alignment, half-open ownership and stride-four clipped-area mass integration. Compare native 512 for every image against exactly one native 1024 padded tile if max(width,height) ≤1024, otherwise the **same-run** native 512 record. Same rule for every model, seed and domain. Expected trigger counts: 182/182, 316/316, 6/500. T1 first replays all 3,988 native-512 model/images (IDs, GT, dimensions, tile counts, absolute historical prediction error ≤0.0001). 512 Shanghai archive three-seed means BJ/UJ = 73.13476/72.72632 and 11.01399/11.51860; NWPU = 100.03553/85.85895. If any replay disagrees, record ID and both values; no adaptive gains from an irreproducible baseline. Only after all replay rows pass: run 3,000 triggered 1024 cases, exact-copy 988 non-triggered 512 rows (explicit source and no new latency). No result peeking or fallback fitting.

## Timing, uncertainty, technical/scientific status

One idle local RTX3090 (no other compute work, free ≥12 GiB; external scheduler plus process checks before CUDA). At most 5,400 **cumulative wall seconds** across this serial GPU experiment, including 5 warmup forwards per cell/size, synchronized E2E input-to-GAME time, one framework process. Record logical and physical tiles/pixels, padding, reuse, warmups, peak allocated/reserved bytes and median/P95 wall latency. No termination of other jobs. Binding failure, nonfinite output, OOM or deadline => preserve partial work, BLOCKED; technical and scientific statuses are independent.

Paired differences: adaptive minus 512 within seed/model, BJ-P minus UJ-P under each identical protocol, and change in the BJ–UJ difference. Raw GT for MAE/RMSE/bias/NAE (positive counts only), cleaned points for GAME0–3. Fraction of images with strictly lower absolute error, ties not improvements. Dataset-level point estimates are arithmetic means of per-seed metrics, not pooled-image RMSE; sample SD (ddof 1) only over the Shanghai three seeds. Per dataset PCG64(2000), 2,000 synchronous draws of sorted image IDs with replacement across arms/protocols/seeds, recompute nonlinear metrics per draw then average fixed seeds; quantile interval [2.5%,97.5%]. NWPU remains one-seed descriptive. Prespecified count strata 0/1–100/101–500/501–5000/>5000, additive contribution Σ(Δ|err|)/N; trigger/nontrigger and NWPU empty 35 and exclude GT>5000 five, consistent with LC-039A. Test whether any triggered NWPU cases are occupied.

Unrounded **BJ-P** domain mean MAE relative improvement ≥2% on at least two domains, remaining MAE relative worsening ≤1%, all RMSE relative worsening ≤3%. Separate SHA <70/SHB <10 MAE targets and adaptive BJ−UJ relative comparisons. No comparison between adaptive BJ and fixed UJ. Old BJ outcomes informed this rule and all cohorts are seen; context and padding vary together. Do not select another threshold or promote a negative result.

## Entry points (WSL, audited local environment)

Set PYTHONPATH=src:. and OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2; use the existing sigma-r1-cu121 Python 3.11. If necessary export LC054A_NWPU_VAL_ROOT to a read-only alias of the identical E: public dataset. From this worktree:

1. CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_lc039a.py tests/test_lc054a.py
2. CUDA_VISIBLE_DEVICES='' python -m scripts.run_lc054a freeze (no GPU). Commit implementation, unit tests and the resultant CPU freeze before inference.
3. Only on the verified idle interval: CUDA_VISIBLE_DEVICES=0 python -m scripts.run_lc054a run --run-dir /home/xinnan/loopcrowd-lc054a-run. The directory must be new; no automatic retries or concurrent launches.
4. CUDA_VISIBLE_DEVICES='' python -m scripts.run_lc054a archive --run-dir /home/xinnan/loopcrowd-lc054a-run. Publish deidentified tabular results/evidence only in draft PR, never data, checkpoints or raw spatial annotations.
