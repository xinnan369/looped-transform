# LC-039B · Offline diagnosis

Use the accepted LC-039A revision ae94b14d9dcd63dbb4dc1045fa0268369c7b16b9 (review 6312157093). Check the six source revisions, local Git blob identities and SHA-256 digests before analysis. Match unique IDs within each dataset. Require identical original and cleaned GT, dimensions and native tile counts where applicable, plus exact seed-42 BJ replay. Use all 182 SHA and 316 SHB official test records and 500 NWPU public validation records. The same cohorts informed prior development. Keep the 512 primary protocol and V8 results fixed.

## Definitions

Signed error is prediction minus original GT. Changes are later minus earlier, so negative absolute-error change improves accuracy. Positive-only NAE and mass ratio omit empty images. GAME uses archived cleaned points. Contributions sum over a complete partition. MAE uses the sum of absolute-error changes divided by N. RMSE uses each group's change in squared-error sum divided by N times the sum of the two overall RMSEs. Fractions use the stratum denominator. Conditioning on the initial residual describes direction and overshoot only.

Use original counts 0, 1–100, 101–500, 501–5000 and >5000. Also show >500 as a combined subgroup. Preserve LC-030A low/mid/high assignments based on cleaned heads per megapixel and historical training cutoffs. Report each NWPU extreme and the remaining 495 images separately. Quantile cuts use linear interpolation at 1/3 and 2/3 of each domain's image area distribution, with ties assigned to the lower bin. Constant area occupies one bin. Empty groups have blank estimates.

Valid pixels include repeated overlap. Redundancy equals valid pixels divided by original pixels minus one. Padding equals one minus valid divided by processed pixels. Nominal overlap is always 128 pixels. Use original GT per megapixel as an image-average proxy. Point spacing is the median Euclidean distance to the nearest other cleaned annotation in native pixels. Fewer than two points give missing values. Use only the bound ShanghaiTech manifests and the public validation members of the local NWPU archive. No image decoding. Neither proxy measures true head size.

## Analysis

Use within-domain Spearman correlations with average ranks, pairwise complete observations and blank coefficients for constant variables or fewer than two observations. Compare 768 and 1024 with 512 and compare K4 with the midpoint of the same fixed-depth model. Compare all four seed-42 factorial arms and contextual BD-R. Seed 42 BJ−UJ is named BJ-UJ. Seeds 43 and 44 have explicit suffixes. Compute per-seed descriptive summaries and sample SD with denominator two. No cross-seed pooling.

For each paired contrast and group of at least two images use 2,000 paired resamples of the same sorted image indices, NumPy default_rng(2000), and percentile limits 2.5% and 97.5% for changes in MAE, RMSE, bias and undercount fraction. Intervals describe conditional image variation. Small groups, repeated cohorts and multiplicity limit interpretation. Individual extreme cases have no intervals. No fitting, calibration, residual extrapolation, new model selection or training.

Run with CUDA_VISIBLE_DEVICES=-1, PYTHONPATH=src:., one CPU thread per numerical library, and an 1,800-second CPU ceiling. Use the existing offline Python environment.

```sh
python -m pytest -q tests/test_lc039b.py
python -m scripts.run_lc039b
python -m scripts.plot_lc039b
```
