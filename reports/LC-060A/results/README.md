# LC-060A: completed matched-budget SHB ablation (Issue #176)

**Disposition: READY_FOR_REVIEW, execution completeness only.** Independent scientific acceptance is pending. The frozen parent is `5f905c31de1c0ec1647a2e1855b19a0ea6cd9e9a` (#172); the training implementation/freeze commit is `e8a63adf552d8fa7bab81ee22f65469563a83265`. Freeze SHA-256: `1dc06ab838a354d76f31b136dd9cc8b0416f898a5673752a61e25ab00bdb6a19`.

## Completeness and provenance

- 9/9 new E80 groups, 720/720 epochs, 36,000 optimizer updates and 36,000 EMA updates in the registered serial order. All 720 epoch sampling/exposure, actual-seed, LR and K=4 trajectories match the corresponding parent records. Zero skipped AMP updates, validation sweeps or official forwards during training. The fixed E80 checkpoint, not a selected checkpoint, was used in each cell.
- 2,844 new native512 measurements (9 x 316), 1,896 immutable historical B/U measurements (6 x 316), all 4,740 paired rows with identical 316 test IDs. B/U only use BJ-PLG-D and UJ-PLG-D from #172 for seeds 42/43/44; 0 new B/U inference calls. Original counts define whole-image MAE/RMSE/bias, cleaned coordinates define GAME. No adaptive results are mixed.
- All nine new runs used the owner's replacement RTX 5070 Ti 16 GB, driver 621.47, PyTorch 2.8.0+cu128 (CUDA 12.8), BF16 in Ubuntu 22.04 WSL2; historical B/U used the RTX 3090 and its older software environment. This is not a same-device speed test or a perfectly hardware-controlled architecture comparison. Formal admission followed CPU and real synthetic BF16 gradient checks; no setting changes were made.
- Total training-only time 6,980.306 s (1 h 56 min 20 s); evaluation worker 238.240 s. 591 health samples, max 65.8 C/216 W/8,543 MiB; zero observed PEG10 WHEA17, serious hardware events, display resets and GPU driver events in the monitored run. E80 training peak reserved E1 6,413,090,816 B, E2/E3 6,679,429,120 B. No failures or additional experimental groups.

## Five-arm comparison

See [English paper table](paper_table.md) for all metrics as mean +/- sample SD; [per-seed metrics](seed_metrics.csv), [unrounded summary](summary.csv), [parameter/FLOP accounting](complexity.csv), and [paired contrasts](paired.csv) for reproducibility.

| Arm | MAE | RMSE | Deployment parameters | GFLOPs/512 tile |
|---|---:|---:|---:|---:|
| E1 Narrow Untied (new) | 10.809 +/- 0.405 | 20.675 +/- 0.744 | 1,638,033 | 25.974 |
| E2 Basic Sharing (new) | 10.996 +/- 0.772 | 21.111 +/- 1.655 | 1,595,649 | 40.364 |
| E3 Sharing + LN (new) | 10.929 +/- 0.537 | 20.906 +/- 1.216 | 1,597,953 | 40.364 |
| B BJ-PLG-D (reused) | 10.956 +/- 0.826 | 20.902 +/- 1.886 | 1,637,505 | 40.364 |
| U UJ-PLG-D (reused) | 10.962 +/- 0.619 | 21.065 +/- 1.460 | 2,969,793 | 40.364 |

## Prespecified MAE contrasts

Negative differences favor the first arm. Seed means and 95% paired image bootstrap intervals (sorted shared image IDs, PCG64 seed 2000, 2,000 draws):

| Contrast | Role | Seed 42 | Seed 43 | Seed 44 | Mean difference | 95% interval |
|---|---|---:|---:|---:|---:|---:|
| B-E1 | primary budget | +0.058 | +0.855 | -0.471 | +0.147 | [-0.151, +0.433] |
| E3-E2 | primary LN | +0.136 | -0.324 | -0.012 | -0.067 | [-0.139, +0.011] |
| B-E3 | primary gates | -0.037 | +0.403 | -0.286 | +0.027 | [-0.051, +0.106] |
| B-E2 | descriptive joint | +0.099 | +0.079 | -0.297 | -0.040 | [-0.130, +0.051] |
| B-U | descriptive sharing | -0.272 | +0.232 | +0.023 | -0.006 | [-0.278, +0.252] |

All five seed-averaged intervals cross zero; no primary contrast supports a robust directional improvement, and the intervals are not proof of equivalence or noninferiority. They describe paired test-image uncertainty conditional on these fitted models, not uncertainty across training seeds. E1 has the lowest mean MAE, but changes width and weight sharing jointly and is a similar-parameter-budget comparison, not isolation of the sharing effect or matched computation: +528 (+0.03224%) deployed parameters versus B but 35.651% fewer dense graph FLOPs per tile. Shared versus independent LN without gates (E3-E2) shows only a small inconsistent MAE difference. Gate effect with independent LN retained (B-E3) is mixed by seed. These results do not establish that sharing, independent LN or time gating improves MAE. All signed biases are negative, indicating undercounting; the signed bias difference is not a ranking metric. Results are restricted to SHB, four fixed loops, three predetermined seeds and the specified protocol. No change to the paper, final model, or other tasks is proposed on this evidence.

## Audit artifacts

- [run_receipt.json](run_receipt.json): group-level final epoch/step, config, initial/joint/deployment/checkpoint/history digests, exit status, score digests, timing and aggregated health; no private filesystem locations or weights.
- [training_epochs.csv](training_epochs.csv): 720 epoch-level derived records, train losses, update counters, timing, aggregate exposure and trajectory hashes. No image content or crop coordinates.
- [complete.json](complete.json): output SHA-256 map, historical source hashes, training barrier and row counts, exact bytes preserved from the scoring exporter.
- Independent CPU-only readback of existing files: frozen files 16/16, historical source 4/4, public scoring outputs 7/7 SHA-256; nine checkpoint/history and evaluation seals; all 720 matched epoch trajectories. Score verifier independently checked all 4,740 ID/provenance/error rows, 105 seed-level metrics, 35 cross-seed means/SDs, 140 paired contrasts, 20 bootstrap intervals, 42 historical seed metrics and four historical intervals, parameter/FLOP data, and all 35 paper-table metric cells. No inference, training, new downloads or extra evaluations were run by this readback.
- Scoring code: [scripts/eval_lc060a.py](../../../scripts/eval_lc060a.py); [protocol](../protocol.md), [freeze](../freeze.json), [CPU tests](../tests.txt), [graph/parameter checks](../model-preflight.json), [dataset/sampler preflight](../data-preflight.json).

Only permitted source and derived records are included. All raw images, ground-truth labels/coordinates, private predictions, training/deployment weights, private file paths and credentials remain local. This stacked draft PR remains unmerged; no managed CI requested. [skip ci]
