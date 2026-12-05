# LC-034A · BD-RB empty-crop count repair

[Issue #123](https://github.com/xinnan369/looped-transform/issues/123) authorizes one fresh attempt based on reviewed LC-033A. BD-RB preserves the original prior and initialized tensors, same source crops, same spatial objective and same positive-crop log-count loss. At exact zero target mass, both readouts use the SmoothL1 residual 2P/(sqrt(1+P)+1) with the existing .1 count weight. Inference is the same density-only architecture and native evaluator.

One RTX 3090, BF16, physical batch 8 (last batch 5), crop 768, seed 42 and E80 source the same 31,120 updates and 248,720 crop exposures as BD-R. The attempt needs 12 GiB free and is capped at 12,000 charged seconds for training and inference. All E80 weights are sealed before one forward sweep on the original 500-image public development cohort. There are zero hidden-test evaluations or submissions, extra seeds or automatic retries.

Success requires E40/E80 mass ratios of at least .60/.80, empty mean at most 10 on 35 images, overall MAE at most 114.65843876603287, RMSE at most 545.8713497857701, and positive-only MAE at most 105% of the frozen BD-R result. All criteria are reported even if some fail. The same source indices are used within each paired bootstrap resample. This is one run on a previously observed development cohort.

The WSL worker sets CUDA_VISIBLE_DEVICES=0, PYTHONPATH=src:., TORCH_HOME=/home/xinnan/loopcrowd-lc002/torch and OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2. It runs the following commands from the frozen checkout:

```sh
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.run_lc034a train --run "$run"
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.eval_lc034a infer --run "$run"
```
