# LC-037A · Submission evidence phase I

[Issue #129](https://github.com/xinnan369/looped-transform/issues/129) binds the reviewed PR #128 base and the original seed-42 E80 archives. Only the registered B-Aux recipe is considered. This experiment has zero training updates, no hidden-test inference, and no model or inference-operator changes. Prior raw datasets, annotations, checkpoints and qualitative source images stay local.

SHA uses one pruned staged and one full-dual ordinary pass on each of 182 images. SHB uses one pruned staged pass on each of 316 official images. NWPU uses one on each of 500 public validation images. The two readouts share the fixed K4 pass and the archived image_tile preparation, tile size 512, overlap 128, BF16, and fractional ownership. Original label counts define count errors. Clean in-frame points define GAME. The maximum allowed SHA map and count errors are 1e-6 and 1e-4. Bitwise equality and drift against archived scores are reported separately.

Three profiles use SHA BJ pruned, SHA UJ pruned and SHA BJ full. Both BF16 and FP32 use the same deterministic B1 512×512 input, with CUDA events, synchronization, 20 warmups and 100 timed forwards per run. Each precision has three cyclic order repeats shifted by its precision index. The combined scope is 1,180 real model-image traversals and 2,160 timed-profile plus warmup forwards within 5,400 charged seconds on the RTX 3090 with 12 GiB free. Separate CPU synthetic parity and operator-cost forwards are counted in the freeze. The same pass stores deterministic qualitative figures locally. Their selection uses original positive-count thirds and the first empty ID where available.

On the frozen checkout with the existing WSL environment and CUDA_VISIBLE_DEVICES=0, PYTHONPATH=src:., OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2, execute:

```sh
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.eval_lc037a --run "$run"
```

The publisher runs the CPU archive after the process exits. A failure keeps partial evidence and makes the draft BLOCKED. The protocol permits one attempt.
