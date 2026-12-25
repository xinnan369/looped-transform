# LC-055A | Nine-run result (seed 42)

**Ready for unified technical review. No cross-domain accuracy candidate.** Frozen training and evaluation both completed for all nine groups (18 successful exits). The result does not change the paper or the historical STOP.

## What changed in the counts?

The table gives MAE on the registered primary protocol (native 512). P is the archived **same-domain, seed-42** BJ-P control. L denotes the log-count residual; G denotes the training-only regional count loss. Lower is better.

| Domain | Evaluation images | P | PL | PG | PLG | Registered domain screen |
|---|---:|---:|---:|---:|---:|---|
| ShanghaiTech A | 182 | 72.7735 | 73.1625 | 72.1051 | 72.0275 | None. The largest reduction is 1.03%, below the 2% cutoff. |
| ShanghaiTech B | 316 | 10.5338 | 10.8463 | 10.1311 | 10.6627 | PG only: MAE −3.82%, RMSE −6.11%, GAME3 −3.41%. |
| NWPU public validation | 500 | 100.0355 | 76.1766 | 95.3175 | 75.2960 | None. All three improve dense-scene MAE but increase predicted counts in empty scenes. |

- **Log-count loss reduces undercount on NWPU, at a cost.** The mean signed error moves from −85.90 (P) to −42.99 (PL). Among the 90 images with >500 people, MAE moves from 403.59 (P) to 303.00 (PL), 377.56 (PG) and 293.84 (PLG). Across 35 empty images, mean predicted count rises from 8.48 (P) to 16.14, 9.74 and 17.28. None meets the historical empty-scene target of 4.359698. Excluding only the five images above 5,000 as a sensitivity check, MAE on 495 images is 64.82, 48.42, 61.34 and 49.54 (P, PL, PG, PLG); all 500 remain in the primary comparison.
- **Regional supervision helps SHB.** For PG−P, native MAE changes by −0.4027, paired image-bootstrap 95% interval [−0.6189, −0.1989]. On SHA the estimate is −0.6684 [−1.6548, 0.2994]. This is not a two-domain pass.
- **Fusion is not uniformly better than either single loss.** Native PLG has lower MAE than both single modifications on SHA and NWPU but not on SHB. On NWPU it changes MAE by −24.7396 [−37.2077, −14.8972] versus P and by only −0.8806 [−7.8289, 4.0751] versus PL. The NWPU factorial MAE interaction is +3.8374 [−4.9225, 10.7575]; this does not establish synergy.
- **Absolute targets are separate from the gate.** None of the new arms reaches SHA <70 on either protocol. All three reach SHB <10 only with adaptive tiling. PL and PLG reach NWPU <80 on both protocols. A secondary-protocol pass cannot replace a native512 gate failure. The archived UJ-P rows are contextual, not a sharing ablation; BJ-L has fixed point weight and BJ-R changes the density prior as well.

## Evidence

1. [All nine groups](groups.csv), [sealed E80 deployments](all_training_sealed.json), [18 exit receipts](raw_log_receipts.csv), [terminal disposition](terminal.json), [charged time](charged.json), [GPU telemetry](gpu_telemetry_summary.csv). All nine groups reached E80, with 720 epochs and 114,480 successful updates overall. No intermediate scoring or replacement runs. All checkpoints and input images/annotations stay local.
2. [Per-image rows](per_image.csv), [physical evaluation resources](resources.csv), [full precision four-cell and UJ-P table](matrix.csv), [paper-format table](paper_tables.md). Both protocols have 2,994 new-arm rows; physically, there were 2,994 native512 and 1,512 adaptive1024 predictions, plus 1,482 exact 512 reuses. NWPU has only six adaptive triggers, all empty. Reuses do not add independent observations.
3. [Paired estimates and intervals](paired.csv), [adaptive minus native](adaptive_delta.csv), [original-count strata](strata.csv), [NWPU sensitivity/empties](nwpu.csv), [historical BJ-L and BJ-R](historical_L_R.csv), [fusion comparisons](fusion.csv), [per-domain gates](gates.csv), [cross-domain decisions](cross_domain.csv). All intervals are conditional on the single trained seed: 2,000 matched image bootstrap samples, seed 2000, with RMSE recalculated inside each draw.
4. [Frozen protocol](protocol.md), [bindings](freeze.json), [CPU preflight](tests.txt), [artifact checksums](evidence.json), [independent closeout and publication receipt](publication.json). The closeout verified 18 original stage receipts, all E80 seals, all 720 historical crop/LR trajectories and 998 evaluation IDs. A separate CPU calculation reproduced all 30 matrix cells (including contextual UJ-P), 288 contrast estimates and 108 95% intervals. The measured charge was 29,611.59 / 48,600 seconds with all four sub-budgets respected. It did not run training or regenerate predictions.

## Recalculate the result tables without a GPU or the private checkpoint files

From the checkout root, using the frozen Python environment with the repository's `src` and root on `PYTHONPATH`, run the following. It recomputes and compares the nine quantitative tables in a temporary directory, without changing the archive:

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts.prepare_lc054a import csvrows
from scripts.stats_lc055a import stats

report = Path("reports/LC-055A")
old = [r for r in csvrows("reports/LC-054A/resources.csv") if r["seed"] == "42"]
with TemporaryDirectory() as tmp:
    outputs = stats(csvrows(report / "per_image.csv"),
                    old + csvrows(report / "resources.csv"), Path(tmp))
    for name in outputs:
        file = name + ".csv"
        assert (Path(tmp) / file).read_bytes() == (report / file).read_bytes(), file
```

No fresh checkpoints, inputs, hidden tests, multi-seed claims or external benchmark results are included.
