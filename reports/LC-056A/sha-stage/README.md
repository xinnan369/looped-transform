# LC-056A R2: SHA results at the owner checkpoint

**Status: HELD_AFTER_SHA, not a final three-domain result.** All four SHA arms finished E80 and both evaluations once on seed 42. The best registered native512 MAE was **71.1880 (BJ-PLG-S)**, down 0.8395 from prior best 72.0275. No arm reached the strict <70 checkpoint; SHB and NWPU (eight groups) remain unstarted pending the owner’s decision, not cancelled. No other arm, seed, epoch or protocol was chosen for reporting.

| SHA method | Native512 MAE ↓ | Change vs prior best (paired 95% CI) | Adaptive MAE ↓ |
|---|---:|---:|---:|
| BJ-P (historical) | 72.7735 | common baseline | 71.0332 |
| BJ-PLG (historical) | 72.0275 | reference | 71.1590 |
| BJ-PLG-S | 71.1880 | -0.8395 [-5.2452, +3.1849] | 72.2791 |
| BJ-PLG-D | 71.7630 | -0.2645 [-1.4761, +0.8762] | 70.0315 |
| BJ-PLG-A | 72.7284 | +0.7008 [-0.1933, +1.6730] | 71.9220 |
| BJ-PG-S | 72.9570 | +0.9295 [-4.1075, +5.8443] | 70.4666 |

Negative differences favor the new arm. All four paired intervals vs the historical best contain zero. Intervals resample the same sorted 182 test image IDs 2,000 times (bootstrap seed 2000); they do not represent variation across training seeds. Adaptive is a separately reported secondary protocol; no protocol mixing. No three-domain ranking, replication nomination, or cross-domain claim is possible from this stage.

## Coverage and evidence

- Four independent E80 fits from the frozen initializations: 320 epochs, 12,160 updates, zero AMP skips. Eight completed train/eval phase receipts; 2712.59 charged seconds including evaluation. All four E80 endpoints were sealed before any evaluation.
- 182 SHA test images per method per protocol: 728 measured native512 rows and 728 measured adaptive1024 rows; all 182 SHA images qualify for 1024. No reused SHA rows. Exact source rows and SHA-256 receipts are retained per group. No raw image, annotation, model weight or private staging path is published.
- [Full status matrix](groups.csv), [per-image results](per_image.csv), [performance and resource metrics](matrix.csv), [complete paired contrasts and intervals](paired.csv), [stratification](strata.csv), [SHA rankings](rank_domain.csv), [protocol deltas](protocol_delta.csv), [crop intervention rates](interventions.csv), [GPU telemetry](gpu_telemetry_summary.csv), [durations and raw log digests](raw_log_receipts.csv).
- [Sealed checkpoint comparison](sha-checkpoint.json), [owner hold](awaiting-owner.json), [all SHA model fingerprints](sha_training_sealed.json), [content manifest](evidence.json), [registered design](../protocol.md). Original implementation/freeze stays pinned; this is a read-only export of existing results, not a training/evaluation rerun, terminal closeout or authorization to resume.
- Method controls and row-by-row definitions are in the frozen protocol. The four groups receive equal training budgets, not four seeds. Programmatic rebuild: from the original frozen checkout, run this exporter in a fresh snapshot directory with the project interpreter, PYTHONPATH=src:. and CUDA_VISIBLE_DEVICES=-1. It reads the already sealed local results only.
