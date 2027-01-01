# LC-059A · Local NWPU-Crowd Counting export

**Original export scope (2026-12-27):** [Issue #174](https://github.com/xinnan369/looped-transform/issues/174), stacked on the accepted LC-057A commit [5f905c3](https://github.com/xinnan369/looped-transform/commit/5f905c31de1c0ec1647a2e1855b19a0ea6cd9e9a). No training, tuning, ensembling, scoring server access, submission, CI launch, or manuscript change. #173 stays paused.

## Fixed mapping

| Arm | Fixed checkpoint SHA-256 | Pruned state SHA-256 | Parameters | Local filename |
|---|---|---|---:|---|
| BJ-PLG-D (four shared loops) | a2fc63cd36c9e4c90d474865b96b68984cc062434a33439a92fae42c9a99e308 | c03b8c9ffb901b9209dc00863c8647cc2900c9000c989518148b47463d1895ec | 1,637,505 | LoopCrowd_NWPU_Test.txt |
| UJ-PLG-D (four unshared loops) | 7969410dea7d1d9a3a717888eef352ab8777192fd5557600459425dd8fc2c8ed | b3145b921cd5c3daa81f218e126d7f86b0ec66d34bf5f068c7d8f33edae9f49e | 2,969,793 | Unshared_NWPU_Test.txt |

Use only the two NWPU [predesignated](../LC-057A/results/nwpu_checklist.md) seed-42, E80, update-31,120 checkpoints. Compare the raw checkpoint digest before loading; reconstruct with the original loaders (EMA parameters, live BN), drop exactly the six point-only tensors, verify deployment hashes and parameter counts before GPU admission, and verify deployment state again after inference.

## Unlabelled count

Use the first token of each line of the official test list, SHA-256 7ebac15f3a8232aed7d35d6b16e9619c4b405ef0d804e1c3904db73797a5bbd4. Check unique IDs and match all 1,500 entries, bytes and digests to the source-controlled LC-032A image ledger before GPU admission. Metadata following the first token is not used. Read only the designated JPEGs and verify their digest on each pass. Never read label/point/GT files. No nearest-match ordering, substitute model, skipped image, silent correction or synthetic stand-in.

The input is the native-resolution RGB conversion used by LC-057A; original tile layout, tile normalization, BF16 forward, final-only FP32 density and float64 fractional ownership integral are reused. Tile size 512, overlap 128, batch size 1, eval/torch.inference_mode. Scalar count is the one-cell integral; four grid partitions independently conserve that mass. No annotation-dependent metric is computed. Five synthetic warm-up forwards per model are separate from test images. Models run serially on one idle device.

## Counting file format

The [official Counting guide](https://www.crowdbenchmark.com/nwpucrowd.html) specifies a 1,500-line, two-field TXT file. The [authors' reference exporter](https://github.com/gjy3035/NWPU-Crowd-Sample-Code/blob/master/test.py) writes the first token of the official list, a single space, and a value with four decimal places. Match that convention: ASCII, no header, LF and final newline. Counts are continuous up to that one serialization step; no integer conversion, offset, clamping, rank selection, or post-hoc calibration. This is counting, not the integer-only localization task.

A private raw log stores the binary64 count as hexadecimal, with image ID, arm and deployment hash. A distinct read-back verifies the two filenames, 1,500 lines per file, fixed-format values, order, uniqueness, identical full ID sets, finite nonnegative counts, and absolute error from raw at most 0.00005 (including tie behavior). Re-execute verify from a fresh process as the last gate. Only aggregate evidence belongs in Git. The test TXT and raw records stay in the operator's private, persistent home-relative Documents/LoopCrowd/LC-059A directory. These files alone do not establish a leaderboard result; no official MAE/RMSE is available from local validation. The subsequent owner-reported benchmark scores are recorded separately below.

## Reproduce

Use the compatible LC-057A local installation and original sealed file layout at the repo root. Set the variables to the authorized dataset and a **new private directory outside the repository**. No download or network is required.

    PYTHONPATH=src:. python -m pytest -q -p no:cacheprovider tests/test_lc059a.py
    PYTHONPATH=src:. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m scripts.run_lc059a run --dataset-root "$NWPU_ROOT" --output "$PRIVATE_OUTPUT"
    PYTHONPATH=src:. python -m scripts.run_lc059a verify --dataset-root "$NWPU_ROOT" --output "$PRIVATE_OUTPUT"

The output contains private status.json, binding.json, verification.json and independent-verification.json. An error preserves partial evidence without claiming success; the run refuses to overwrite an existing output directory. The independent replay simply rereads previously produced files. Never add the outputs, per-image predictions, private absolute paths, images, credentials or checkpoints to version control.


## Verified result

**READY_FOR_REVIEW**: both private TXT files passed independent verification. See the [aggregate integrity and timing record](verification.json). At the original export checkpoint neither file had been uploaded to the benchmark; no official score was claimed at that time.


## Owner-reported official NWPU-Crowd Counting results (2027-01-01)

The project owner submitted the two exported prediction files on the [official Counting benchmark](https://www.crowdbenchmark.com/nwpucrowd.html) and provided a screenshot of the submission-history results dated 2027-01-01. The owner subsequently confirmed the exact submission-ID mapping: **3631 = LoopCrowd**, **3632 = LoopShared** (owner's display name for the comparison arm; the fixed LC-059A export protocol identifies the comparison arm as UJ-PLG-D, four unshared loops, file `Unshared_NWPU_Test.txt`). No benchmark login, server-side submission or per-image predictions were accessed by the reporting assistant. The record therefore transcribes the official server result shown by the owner and their mapping, not an independently authenticated server receipt or a new public leaderboard entry.

Both arms used the predesignated NWPU seed-42/E80 checkpoints, same 1,500 hidden-test images and matched inference protocol documented above. The server column names and aggregate values are retained exactly as shown; the site labels the second error column `O_MSE`. Lower is better for all five displayed error metrics.

| Submission ID | Owner model name | O_MAE | O_MSE | O_NAE | Avg. MAE[S] | Avg. MAE[L] |
|---|---|---:|---:|---:|---:|---:|
| 3631 | LoopCrowd | 104.835 | 447.536 | 0.229108 | 727.459 | 113.711 |
| 3632 | LoopShared | 107.002 | 476.907 | 0.220524 | 792.546 | 116.545 |
| Difference (3631 − 3632) | | −2.167 | −29.371 | +0.008584 | −65.087 | −2.834 |
| Relative change vs 3632 | | −2.03% | −6.16% | +3.89% | −8.21% | −2.43% |

**Conclusion.** On this one predesignated matched checkpoint pair evaluated on the official hidden-test set, LoopCrowd gives lower overall MAE and O_MSE, lower average scene-level and luminance-level MAE, but higher normalized absolute error than LoopShared. The saved deployment parameter counts are 1,637,505 versus 2,969,793 (44.86% fewer parameters for BJ-PLG-D); this result supports the observed accuracy/parameter trade-off in this pair, not a universal accuracy gain, a statistically significant multi-seed gain, or superiority on all metrics. There is no per-image ground truth or paired error distribution available to recompute confidence intervals. No leaderboard rank, training rerun, checkpoint change, or post-hoc model selection is claimed.

Source: owner-provided official submission-history screenshot and explicit corrected ID mapping on 2027-01-01 (UTC+8); only authorized aggregate values are copied, no screenshot, credentials, raw predictions, weights or private identifiers published. Existing export verification and file hashes remain unchanged.
