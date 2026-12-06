# LC-036A · High-count diagnosis

On the 90 public development images with GT >500, MDC64 MAE was 693.6532, RMSE 1676.4207, and predicted-to-true mass ratio 0.5569. These images contributed 99.407% of overall SSE. The 410 remaining images had MAE 34.3029.

Seven shared MDC BN stages each accumulated 62,240 batch updates across the two readouts. Batch composition, depth and deployment statistics are plausible factors. GroupNorm also removes some amplitude information and uses padded features in its spatial statistics. The run tests the normalization package with a fixed loss and topology. >500 describes image count, independently of image area. Training crop groups and validation image groups are evaluated separately.

[Verified archived controls](control_metrics.json) · [LC-035A metadata correction](lc035a_archival_correction.md)
