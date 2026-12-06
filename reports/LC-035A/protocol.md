# LC-035A · BD-R with MDC-64

[Issue #125](https://github.com/xinnan369/looped-transform/issues/125) and the review of PR #124 define one fresh NWPU BD-RC64 run. [CCTrans v1, Figure 1 and regression head](https://arxiv.org/pdf/2109.14483v1) give the three parallel columns with first kernels 1, 3 and 5, dilation rates 1, 2 and 3, concatenation, shortcut addition and the terminal regression. Both stages use 64 channels in each branch and the second kernels are 3×3 in this adaptation. It retains BD-R's stride-four P2/P3 fusion.

All branches consume the full 192-channel input. Each convolution is stride one, dense and bias-free, followed by affine BN and ReLU. The shortcut uses 192→192 pointwise convolution, BN and ReLU. Concatenation plus shortcut feeds the existing 192→1 projection and FP32 softplus. The two readouts share the head without loop feedback. Forked RNG preserves the prior model tensors and main RNG. New convolutions use Kaiming normal, and the terminal projection starts at zero weights with the exact BD-R bias. The Gaussian spatial and log1p count loss stay unchanged.

The train-only trajectory is 3,109 original train images, 80 epochs, 389 updates per epoch, batch8 with last batch5, crop768, BF16, seed42 and the original BD-R optimizer and EMA/live BN. One RTX 3090 with at least 12 GiB free, one attempt, one 18,000-second combined budget. There is one post-seal sweep of the same 500 public development images with the existing tile512/overlap128 ownership evaluator. BD-R, BD, BD-RB, BJ and UJ are read from archived outputs. The frozen thresholds distinguish practical and stretch criteria. One seed and an already observed cohort limit generality. The experiment lacks an equal-parameter single-scale control. Hidden-test evaluation and submission are outside the scope.

The worker sets CUDA_VISIBLE_DEVICES=0, PYTHONPATH=src:., TORCH_HOME=/home/xinnan/loopcrowd-lc002/torch and OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2. It executes from the frozen checkout:

```sh
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.run_lc035a train --run "$run"
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.eval_lc035a infer --run "$run"
```

The second phase requires a verified completed seal. The training run records actual resources, branch output L2 norms at both readouts, parameter gradient L2 norms, and the seven BN running-mean L2 norms, mean running variances and batch counters.
