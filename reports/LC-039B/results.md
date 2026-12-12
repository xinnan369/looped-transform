# LC-039B · Where count errors change

**READY_FOR_REVIEW** · [Issue 135](https://github.com/xinnan369/looped-transform/issues/135) · [Frozen methods](protocol.md) · [Source hashes](freeze.json)

The 768 gain on SHB came entirely from its historical high-density group. On NWPU, larger tiles increased MAE in all three nonempty count bands below the five extremes. At fixed 512, many of the same images remained undercounted across three seeds. The final two shared iterations lowered average absolute error on all three cohorts, with substantial image-level exceptions. Keep the 512 primary protocol and the V8 paper results.

![Contributions to MAE and paired diagnostic rates](paired_diagnosis.png)

[Editable figure](paired_diagnosis.svg). Bars in a–b show the group contribution to the change in overall MAE versus 512. The 107 SHB high images and 90 NWPU images above 500 people use different definitions. Panel c compares two readouts of one four-iteration network. Panel d uses the original historical high groups and all three archived seeds.

## Where the scale effect comes from

| Cohort | n | MAE 512 | 768 | 1024 | Contribution to ΔMAE at 768 | At 1024 |
|---|---:|---:|---:|---:|---:|---:|
| SHB low | 110 | 3.146 | 3.180 | 3.279 | +0.012 | +0.046 |
| SHB mid | 99 | 7.750 | 8.047 | 9.042 | +0.093 | +0.405 |
| SHB high | 107 | 26.545 | 18.840 | 16.196 | −2.609 | −3.505 |
| SHB full | 316 | 12.512 | 10.007 | 9.458 | −2.504 | −3.054 |
| NWPU empty | 35 | 3.963 | 3.504 | 3.212 | −0.032 | −0.053 |
| NWPU 1–100 | 146 | 11.676 | 12.411 | 13.420 | +0.214 | +0.509 |
| NWPU 101–500 | 229 | 58.544 | 62.205 | 65.391 | +1.677 | +3.136 |
| NWPU 501–5000 | 85 | 227.838 | 231.929 | 239.603 | +0.695 | +2.000 |
| NWPU >5000 | 5 | 3865.165 | 3852.266 | 3839.450 | −0.129 | −0.257 |
| NWPU full | 500 | 107.884 | 110.310 | 113.220 | +2.426 | +5.335 |

SHB high ΔMAE was −7.706 at 768 (95% paired interval −10.304 to −5.286) and −10.350 at 1024 (−15.733 to −5.335). Its bias moved from −23.447 to −12.911 and then +4.410. GAME(3) improved by 3.618 and 6.105 in high, while worsening in both lower groups. Among the 197 images initially undercounted at 512, 768 raised counts by 5.222 on average. Among the other 119 it added 0.976 and increased MAE by 1.035. The baseline residual is a retrospective grouping variable.

SHA showed a smaller parallel pattern. High contributed −2.512 at 768, offset by +0.491 low and +0.477 mid, leaving −1.544 overall. The 768 bias improved from −18.977 to −8.567, while overall GAME(3) fell by just 0.915. The original full-cohort MAE interval includes zero.

NWPU bias moved from −97.964 to −99.831 and −102.796. GAME(3) rose by 3.386 and 5.709. The 90 images above 500 people had MAE 429.912, 433.059 and 439.595. Even after excluding the five extremes, MAE rose from 69.932 to 72.512 and 75.581. The corresponding 495-image changes were +2.580 (1.255 to 4.046) and +5.649 (3.949 to 7.510). The 101–500 band contributed most to the full-cohort increase. The five extremes slightly offset that increase. Their individual absolute errors are below.

| Public ID | GT | 512 | 768 | 1024 |
|---|---:|---:|---:|---:|
| 3146 | 5951 | 311.8 | 306.0 | 57.0 |
| 3234 | 12924 | 10842.1 | 10975.4 | 11021.8 |
| 3353 | 7122 | 2343.0 | 2255.1 | 2393.6 |
| 3408 | 9728 | 3615.1 | 3524.9 | 3504.6 |
| 3587 | 6799 | 2213.8 | 2199.9 | 2220.3 |

## Geometry and spacing

![Within-domain scatterplots of scale and iteration changes](scale_scatter.png)

[Editable scatterplots](scale_scatter.svg). Blue circles show 768 and orange triangles 1024, each relative to 512. Top axes use a symmetric logarithmic horizontal scale, linear within one person/MP, to include empty scenes. Bottom panels compare signed count corrections. Reference lines denote zero. Each point represents one image per contrast. Axis ranges vary by domain.

SHB images all measured 1024 × 768. Its six, two and one tiles per image produce no padding at 512 or 768 and 25% padding at 1024. The 768 change occurs without padding. At 1024 scale and padding vary together. Fixed geometry has no within-SHB rank coefficient. Among SHB images, the signed 768 correction correlated with heads/MP (ρ = 0.753) and median point spacing (−0.753). Absolute-error change had weaker correlations (−0.412 and 0.380). Counts and heads/MP have identical ranks here.

For SHA and NWPU, area correlated weakly with 768 absolute-error change (ρ = 0.125 and −0.012). Spacing correlated at 0.145 and −0.284. All 498 ShanghaiTech images and 465 NWPU images had valid spacing. The 35 empty images remain in count analyses. Context, repeated overlap, padding, and normalization can interact. These comparisons cannot identify a GroupNorm effect or infer head size.

## What the last two iterations change

| Domain | K2 → K4 MAE | Paired ΔMAE and 95% interval | Improved / worse | ΔRMSE | ΔGAME(3) |
|---|---|---|---|---:|---:|
| SHA | 75.439 → 73.468 | −1.971 [−3.617, −0.292] | 61.5% / 38.5% | +0.157 | −1.364 |
| SHB | 13.785 → 12.512 | −1.274 [−1.628, −0.938] | 67.7% / 32.3% | −2.517 | −1.419 |
| NWPU | 110.677 → 107.884 | −2.792 [−4.855, −1.084] | 59.0% / 41.0% | −9.971 | −2.440 |

No absolute errors tied. Of 101, 210 and 380 initial undercounts respectively, 75, 150 and 213 moved closer without crossing GT, 4, 20 and 4 overshot, and 22, 40 and 163 moved further away. Among initial overcounts, 45 of 81, 48 of 106 and 34 of 120 moved further away without crossing. Overshooting can still reduce absolute error. SHA’s RMSE increase shows that the average gain leaves some large failures.

Spearman correlations between K4−K2 count correction and 768−512 correction were −0.113, 0.380 and −0.200 for SHA, SHB and NWPU. At 1024 the values were −0.220, 0.499 and −0.210. Larger-tile midpoint data are unavailable. These interventions have distinct effects.

## Repeated seeds and matched controls

At 512, BJ undercounted the same 86/182 SHA and 179/316 SHB images in all three seeds. UJ did so on 86/182 and 184/316. BJ residual rank correlations ranged from 0.952–0.967 on SHA and 0.905–0.919 on SHB. All-seed sign agreement was 87.9% and 79.1%. In the historical high groups, BJ consistently undercounted 30/53 and 85/107 versus UJ 32/53 and 91/107. Using the fixed >500 threshold gives BJ 28/46 and 3/3, and UJ 29/46 and 3/3. Only three SHB images exceeded 500.

| Seed 42 MAE at 512 | BD | UD | BJ | UJ | BJ−BD and 95% interval |
|---|---:|---:|---:|---:|---|
| SHA | 79.595 | 78.875 | 73.468 | 74.449 | −6.128 [−12.419, +0.259] |
| SHB | 9.946 | 10.028 | 12.512 | 14.400 | +2.565 [+1.536, +3.653] |
| NWPU | 249.511 | 332.478 | 107.884 | 98.383 | −141.627 [−182.774, −107.744] |

The SHB BJ−BD high-group gap was +7.772 [5.022, 10.641], contributing +2.632 overall. Low and mid contributed −0.032 and −0.034. SHA’s largest BJ benefit came from low (−3.763 contribution). The same auxiliary design can have different associations across domains. The archives cannot establish gradient conflict.

BD-R recovered NWPU training mass ratios from BD’s 0.006 at E40 and 0.303 at E80 to 0.722 and 0.864. Its validation bias was −47.36 versus BJ −97.96, yet MAE was 114.66 versus 107.88, GAME(3) 184.53 versus 135.61 and empty mean 35.46 versus 3.96. Better aggregate mass can coexist with poor spatial precision and false counts. The prior and loss changed jointly. The unverified 95.51 calibration claim is excluded.

## Evidence and interpretation

The 2,000 paired image resamples use seed 2000. Intervals are nominal and conditional on fixed checkpoints. The five extremes give unstable estimates. Repeated cohorts and many contrasts make the evidence exploratory. Seed SDs describe three trainings. Larger tiles were evaluated only at seed 42. No hidden evaluation or new model execution was used.

[Per image](diagnostic_per_image.csv) · [Contributions and corrections](error_contributions.csv) · [Geometry](geometry_associations.csv) · [Iteration transitions](iteration_diagnostics.csv) · [Seed comparisons](seed_bias.csv) · [Intervals](paired_bootstrap.csv) · [Proposed next studies](next_stage_plan.md) · [Inventory](evidence.json)
