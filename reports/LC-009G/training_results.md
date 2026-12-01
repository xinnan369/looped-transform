# LC-009G paired training result

**COMPLETE / READY_FOR_REVIEW / PAIRED_JOINT_GATE_FAIL / STOP**

## E36–40 paired scorecard

| Metric | QPR | Unshared | QPR minus Unshared | QPR passes |
| --- | ---: | ---: | ---: | --- |
| mae | 19.300000000 | 23.610000000 | -4.310000000 | Yes |
| rmse | 24.600611470 | 29.679846196 | -5.079234726 | Yes |
| local_nap | 0.316375148 | 0.320127492 | -0.003752344 | No |
| fp | 1907.200000000 | 2085.000000000 | -177.800000000 | Yes |
| fn | 1417.200000000 | 1249.400000000 | +167.800000000 | No |
| cv | 0.169827496 | 0.181473410 | -0.011645914 | Yes |
| absolute_drift | 0.054404567 | 0.060402272 | -0.005997705 | Yes |
| high_fn | 773.800000000 | 738.400000000 | +35.400000000 | No |
| high_nap | 0.307710047 | 0.315098246 | -0.007388199 | No |

QPR passed 0 of eight frozen historical thresholds.

Unshared passed 0 of eight frozen historical thresholds.

## E156–160 paired scorecard

| Metric | QPR | Unshared | QPR minus Unshared | QPR passes |
| --- | ---: | ---: | ---: | --- |
| mae | 11.550000000 | 12.815000000 | -1.265000000 | Yes |
| rmse | 16.944419549 | 19.590611835 | -2.646192285 | Yes |
| local_nap | 0.345569579 | 0.346814501 | -0.001244922 | No |
| fp | 1273.600000000 | 1119.600000000 | +154.000000000 | No |
| fn | 1376.400000000 | 1439.800000000 | -63.400000000 | Yes |
| cv | 0.018931662 | 0.032893480 | -0.013961818 | Yes |
| absolute_drift | 0.006960669 | 0.000176674 | +0.006783996 | No |
| high_fn | 820.200000000 | 862.800000000 | -42.600000000 | Yes |
| high_nap | 0.321516531 | 0.316039770 | +0.005476761 | Yes |

QPR passed 5 of eight frozen historical thresholds.

Unshared passed 5 of eight frozen historical thresholds.

See the same-window historical comparisons and the separate E40 and E160 endpoints. [Decision](training_results/decision.json) · [Endpoints](training_results/endpoints.csv)

Both scheduled candidate captures were paired by image with 2,000 seed-2000 bootstrap draws. The intervals describe the observed cohort and one seed. [E40 bootstrap](training_results/e40_paired_bootstrap.csv) · [E160 bootstrap](training_results/e160_paired_bootstrap.csv)

## Runtime

| Arm | Wall seconds | Updates | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| QPR | 3371 | 7200 | 5334 | 6092 |
| Unshared | 2982 | 7200 | 5119 | 6008 |

The paired protocol changes both physical batch and seed relative to the historical seed-42 runs. Its 160-epoch horizon keeps the original per-update optimizer settings. QPR and Unshared retain their respective original model and loss. Native arrays, checkpoints and images remain local in WSL. [Archive index](training_results/index.json)
