# LC-040A · Progressive point supervision

[Issue 137](https://github.com/xinnan369/looped-transform/issues/137) follows accepted PR #136 at 3f577869da6054a2a7de38c7b44d313d841dd708, review 6312385076. The hypothesis is that a strong early point objective supports spatial learning and that tapering it may reduce late density underfitting. SHB high contributed +2.632 to the historical BJ−BD MAE gap of +2.565. Gradient conflict remains a hypothesis.

## Training and deployment

Only BJ-P opts into lc040a_progressive_aux_v1 on the archived seed-42 joint recipe. Each epoch uses a single coefficient. Epochs 1–40 use one. Epochs 41–69 use 0.1 + 0.45 × (1 + cos(π × (epoch − 40) / 30)). Epochs 70–80 use exactly 0.1. The original final point loss plus 0.05 HQR, 0.02 QP-LCU, 0.05 QPC and 0.25 midpoint point loss is assembled in the archived order. Its weighted contribution is added to final density loss plus 0.25 midpoint density loss. The unit coefficient preserves the original addition. The schedule affects only training loss.

Use fresh E80 BF16 K4, shared unshifted blocks, LoopNorm and continuous time, pretrained truncated R18, width 192, six heads, window 8, random crop 768, batch eight, four workers, AdamW 0.0002 and decay 0.01. Use original 5% warmup, cosine floor 0.00002, EMA 0.99 and live BN. SHB400 runs first with 4,000 updates, followed by SHA299 with 3,040. SHA excludes train/IMG_121 and retains test/IMG_98. No validation or selection. One serial RTX 3090 attempt with 12 GiB free and a 5,400-second combined budget. Stop on failure and archive partial evidence. No retries.

Seal both checkpoints before scoring. Strictly remove six point-only tensors, reducing 1,639,451 training parameters to 1,637,505 deployed. Use only final density readout, native tiles 512 with overlap 128, batch one, BF16 and fractional ownership. One pass over SHB316 and SHA182. Reuse LC-030A BJ, BD, UJ and UD. Original counts define MAE, RMSE, bias and positive NAE. Cleaned points define GAME. Historical low/mid/high use cleaned heads per megapixel. Fixed count bands use original counts 0, 1–100, 101–500, 501–5000, >5000.

## Decision

Freeze exact numeric gates from the matched controls in freeze.json. Require strict improvements in SHB overall and high MAE, no SHB RMSE or GAME(3) increase, and low/mid MAE increases at most 0.5. Allow SHA MAE up to 101% and RMSE and GAME(3) up to 103% of BJ. Report aspirational targets separately. All deltas use BJ-P minus the stated control. Resample sorted paired image IDs 2,000 times with seed 2000, using nominal percentile intervals conditional on one seed. The observed official cohorts are development evidence. Preserve V8 and stop after these two arms.

## Commands

Run tests and freeze with CUDA disabled. The local worker writes UTC times, worker.exit and worker.log, followed by a CPU-only archive. The shared run directory is unique to this attempt.

```sh
python -m pytest -q tests
python -m scripts.run_lc040a freeze "$tests"
python -m scripts.run_lc040a execute "$run"
python -m scripts.run_lc040a archive "$run"
```
