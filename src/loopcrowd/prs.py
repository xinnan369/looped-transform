"""Training-only point-quality sorting over assigned positives."""

import torch
from torch.nn import functional as F

from .metrics import NAP_THRESHOLDS


SORT_WEIGHT = .02
TIERS = len(NAP_THRESHOLDS) + 1
PAIR_ROWS = 128
PRS_LOSS_FIELDS = (
    "prs_sort_loss", "prs_total_final_loss", "prs_positive_slots", "prs_eligible_pairs",
    "prs_pair_weight", "prs_ordered_fraction", "prs_inverted_fraction", "prs_tied_fraction",
    "prs_high_quality_logit", "prs_low_quality_logit",
    *(f"prs_tier_{tier}" for tier in range(TIERS)),
)


def _blocks(logits, tiers):
    for start in range(0, len(logits), PAIR_ROWS):
        rows = slice(start, start + PAIR_ROWS)
        gap = (tiers[rows, None] - tiers).clamp_min_(0)
        margin = logits - logits[rows, None]
        yield rows, gap, margin


class _PairSort(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, tiers, audit):
        loss = logits.new_zeros(())
        gap_sum = torch.zeros((), dtype=torch.int64, device=logits.device)
        counts = torch.zeros(3, dtype=torch.int64, device=logits.device)
        for _, gap, margin in _blocks(logits, tiers):
            eligible = gap > 0
            # Mask excluded pairs before evaluating softplus.
            margin.masked_fill_(~eligible, 0.)
            loss += (F.softplus(margin) * gap).sum()
            gap_sum += gap.sum()
            if audit:
                counts += torch.stack(((margin < 0).sum(), (margin > 0).sum(),
                                       ((margin == 0) & eligible).sum()))
        # Common factor 1/10 cancels from numerator and denominator.
        divisor = gap_sum.clamp_min(1)
        ctx.save_for_backward(logits, tiers, divisor)
        ctx.mark_non_differentiable(gap_sum, counts)
        return loss / divisor, gap_sum, counts

    @staticmethod
    def backward(ctx, upstream, _gap_grad, _count_grad):
        logits, tiers, divisor = ctx.saved_tensors
        gradient = torch.zeros_like(logits)
        # Recompute each block instead of retaining all pair activations.
        for rows, gap, margin in _blocks(logits, tiers):
            slope = margin.masked_fill_(gap == 0, 0.).sigmoid_().mul_(gap)
            gradient += slope.sum(0)
            gradient[rows] -= slope.sum(1)
        return gradient * (upstream / divisor), None, None


def sort_loss(logits, quality, diagnostics=None):
    """Inputs contain only valid positives in batch, slot, row, column order."""
    logits = logits.float()
    tiers = (quality.detach() * (TIERS - 1)).round().to(torch.int8)
    loss, gap_sum, counts = _PairSort.apply(logits, tiers, diagnostics is not None)
    if diagnostics is not None:
        with torch.no_grad():
            histogram = (tiers[:, None] == torch.arange(TIERS, device=tiers.device)).sum(0)
            low = tiers == torch.cat((tiers, tiers.new_tensor([TIERS]))).min()
            high = tiers == torch.cat((tiers, tiers.new_tensor([-1]))).max()
            pairs = counts.sum()
            ordered, inverted, tied = (counts / pairs.clamp_min(1)).unbind()
            diagnostics.update(
                prs_sort_loss=loss.detach(), prs_positive_slots=histogram.sum().float(),
                prs_eligible_pairs=pairs.float(), prs_pair_weight=gap_sum.float() / (TIERS - 1),
                prs_ordered_fraction=ordered, prs_inverted_fraction=inverted, prs_tied_fraction=tied,
                prs_high_quality_logit=torch.where(high, logits, 0.).sum() / high.sum().clamp_min(1),
                prs_low_quality_logit=torch.where(low, logits, 0.).sum() / low.sum().clamp_min(1),
            )
            diagnostics.update({f"prs_tier_{tier}": count.float() for tier, count in enumerate(histogram.unbind())})
    return loss
