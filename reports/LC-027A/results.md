# LC-027A · Matched B-Density and U-Density

**COMPLETE / READY_FOR_REVIEW**.

One U-Density E80 model scored 182 official SHA images once. B-Density uses its reviewed archival predictions.
Both models use the same cleaned density targets, training schedule, step-specific LoopNorms, time gates and
ownership evaluator. U adds three independently parameterized attention/FFN sets.

| Arm | Original MAE | RMSE | MSE | Bias | Pred. total | GT total | GAME0 | GAME1 | GAME2 | GAME3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 79.595249 | 127.670866 | 16299.849953 | 2.698935 | 79461.206218 | 78970.000000 | 79.634443 | 90.390585 | 106.795442 | 135.530211 |
| U | 78.874776 | 128.259837 | 16450.585662 | -6.375823 | 77809.600190 | 78970.000000 | 78.907743 | 89.635906 | 105.861433 | 134.487993 |

| U minus B | Difference | Nominal 95% CI |
|---|---:|---:|
| mae | -0.720473 | [-4.072784, +2.366363] |
| rmse | +0.588971 | [-6.266235, +5.688064] |
| bias | -9.074758 | [-12.112350, -6.455803] |
| game0 | -0.726700 | [-4.091391, +2.360134] |
| game1 | -0.754679 | [-3.916665, +2.173308] |
| game2 | -0.934009 | [-3.814922, +1.679018] |
| game3 | -1.042218 | [-3.574970, +1.236893] |

| Arm | Parameters | Final FLOPs/tile | Median ms/image | P95 ms/image | Peak eval reserved bytes |
|---|---:|---:|---:|---:|---:|
| B | 1,637,505 | 40,364,195,840 | 60.31 | 78.54 | 226,492,416 |
| U | 2,969,793 | 40,364,195,840 | 62.90 | 73.99 | 230,686,720 |

U minus B changes MAE by -0.72 and RMSE by +0.59. The paired count intervals do not establish a joint advantage. Retain the current B-Density primary pending owner review.
Nominal dense FLOPs describe equal 512-tile operator scopes. Timing includes loading and native inference but
excludes archive writing. The two sweeps happened in separate runs. Confidence intervals resample paired
images 2,000 times at seed 2000 and are conditional on one seed and a previously observed benchmark.

[Metrics by density](results/metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · [Per-image predictions](results/per_image.csv) · [Mass conservation](results/mass_conservation.csv) · [Training](training.md) · [Evidence inventory](results/evidence.json)
