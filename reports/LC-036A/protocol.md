# LC-036A · MDC64 GroupNorm-only comparison

[Issue #127](https://github.com/xinnan369/looped-transform/issues/127) and reviewed PR #126 govern one fresh BD-RC64-GN run. All seven MDC BN stages are replaced with affine GroupNorm (8 groups at 64 channels and 24 groups at 192 channels, epsilon 1e-5). The other normalizations, convolution topology, initial weights, terminal density prior, loss and evaluator remain the registered MDC64 variants. GN includes padded feature cells in its spatial moments. Targets and loss retain the existing valid mask.

The frozen 3,109-image training split uses E80, physical batch8 with final5, crop768, BF16, seed42, EMA .99 and the reviewed crop and LR hashes. One RTX 3090 attempt with at least 12 GiB free has an 18,000-second combined cap. After the completed E80 seal, one sweep of the same public 500-image development cohort uses native tile512 and overlap128. It has no hidden-test phase. Historical control per-image results come from archived files.

The high-count cohort is the 90 images with GT above 500 people. It is a count stratum, irrespective of image area. All practical gates, replacement and stretch goals are frozen separately. Bootstrap uses 2,000 paired draws from shared indices per cohort with seed 2000, recomputing RMSE per draw. The small extreme-count stratum, reused development data, single seed and multiple outcomes limit interpretation.

Training records the original recovery quantities, errors and masses for fixed crop bins, MDC activation and gradient norms, and summary GN pre/post moments from spatial locations sampled every 16 cells. These moments are diagnostic only. Quantile, mask and ownership definitions are unchanged.

The WSL worker sets CUDA_VISIBLE_DEVICES=0, PYTHONPATH=src:., TORCH_HOME=/home/xinnan/loopcrowd-lc002/torch and OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2. It runs from its frozen checkout:

```sh
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.run_lc036a train --run "$run"
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.eval_lc036a infer --run "$run"
```
