# HQR-PRS design

PRS adds one train-only comparison to the HQR objective. The final head still emits binary presence logits and HQR-refined coordinates. Original focal and SmoothL1 supervision, the 0.25 midpoint term, the 0.05 HQR background ranking term and the bounded ±0.5 logit coordinate residual retain their existing values.

HQR computes detached quality using the DQS target function, the assigned GT and full cleaned training-image spacing. The parent HQR code supplies the final refined offsets in this calculation, decoded in native image pixels. PRS consumes that same tensor. It gathers only valid assigned positives, including comparisons between crops, in batch, slot, row and column order. Invalid slots, padding, overflow and background cannot contribute. The ten strict distance tests define 11 exact quality tiers. The integer tier difference is proportional to the requested weight, with the factor of ten cancelling in the normalized loss.

`S = sum[q_i > q_j] ((q_i - q_j) * softplus(z_j - z_i)) / sum[q_i > q_j] (q_i - q_j)`

The new term is `0.02 S`. Scores use FP32 arithmetic and masked equal tiers contribute zero. The denominator is the exact sum of active pair weights. A batch without an active pair returns a graph-connected zero. The first derivative applies opposite signed contributions to the two logits. Quality, selection, early logits and offsets receive no direct gradient from this term. Backbone parameters still receive gradients through final presence logits.

The implementation processes 128 positive rows per block and recomputes blocks in backward. It retains the one-dimensional logits and integer tiers, plus the scalar normalizer. It visits all pairs without sampling or dense slot-pair allocations. Model construction, inference, readouts, parameters, candidate scores and crop identity code use the parent paths. Both directions of resume across the objective change are rejected.

Oksuz et al. use error-driven Identity Update for ranking and sorting. This experiment adapts the positive-quality ordering idea to a smooth point-pair loss with a prospectively fixed weight. The parent mean training quality of 0.9291 may leave few distinct pairs, and demotion of lower-quality positives can reduce cutoff retention. Ordered, inverted and tied fractions, the tier distribution and per-density AP and FN track these risks. [ICCV 2021 paper](https://openaccess.thecvf.com/content/ICCV2021/html/Oksuz_Rank__Sort_Loss_for_Object_Detection_and_Instance_Segmentation_ICCV_2021_paper.html)
