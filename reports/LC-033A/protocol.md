# LC-033A · Single-arm density recovery

[Issue #121](https://github.com/xinnan369/looped-transform/issues/121) binds this run to the corrected LC-032A archive and its original BD train-only recipe. The frozen E1 crop order supplies cleaned target counts and valid stride-four cells, including empty crops and partial boundary cells. The initial zero-weight density head uses the inverse-softplus of their ratio. At the midpoint and final readout, the count component compares log1p of predicted and true mass using SmoothL1 with beta 1 and weight .1. Spatial supervision, the .25 midpoint weight, network, feature normalization, and inference remain the reviewed BD design. Only the density bias changes at initialization.

One fresh seed-42 BD-R run uses the exact 3,109-image NWPU train split, E80, batch8 with a five-image last batch, crop768 and 31,120 optimizer updates. It seals the E80 EMA weights with live BN. A single local RTX 3090 attempt is bounded by 12,000 seconds for training and inference. The sole post-seal sweep uses the previously observed public validation cohort of 500 images at native resolution, tile512 overlap128 BF16. Archived BD and BJ predictions supply the comparisons. This run has no hidden-test phase.

The practical recovery criteria are mass ratios of at least .60 at E40 and .80 at E80, lower validation MAE and RMSE than BD, and a smaller absolute bias. The archived report shows stratified and zero-count results and paired BD-R minus BD intervals. One source seed and the combined intervention limit causal and generalization claims.

The WSL worker uses the existing /home/xinnan/.venvs/sigma-r1-cu121/bin/python. It sets CUDA_VISIBLE_DEVICES=0, PYTHONPATH=src:., TORCH_HOME=/home/xinnan/loopcrowd-lc002/torch, and OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2. From the frozen checkout it runs:

```sh
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.run_lc033a train --run "$run"
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.eval_lc033a infer --run "$run"
```

The second command requires a completed first command and a verified seal. Training records p05/p50/p95 of detached logits sampled every 16 cells on the output grid, the valid-cell fraction below 1e-6, and head bias and weight gradients from the same forward and backward pass. Crop totals are accumulated for empty, 1–58, 59–500 and over-500 targets.
