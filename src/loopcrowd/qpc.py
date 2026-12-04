"""Training-only, absolute confidence supervision for assigned final positives."""

import torch
from torch.nn import functional as F

from .targets import dqs_targets


WEIGHT = .05
TIERS = 11
FIELDS = ("qpc_loss", "qpc_numerator", "qpc_positive_slots", "qpc_crops", "qpc_logit_grad_l1",
          *(f"qpc_count_q{i}" for i in range(TIERS)), *(f"qpc_score_sum_q{i}" for i in range(TIERS)))


def qpc_loss(final, target, diagnostics=None):
    positive = target["labels"].bool() & target["valid"]
    quality = dqs_targets(final["offsets"], target, positive).flatten(1)
    positive = positive.flatten(1)
    logits = torch.where(positive, final["logits"].float().flatten(1), 0.)
    counts = positive.sum(1)
    numerator = (quality * F.softplus(-logits)).sum(1)
    denominator = counts.clamp_min(1)
    loss = (numerator / denominator).mean()
    if diagnostics is not None:
        with torch.no_grad():
            tiers = (quality * (TIERS - 1)).round().long().flatten()
            presence = positive.flatten()
            confidence = logits.sigmoid()
            histogram = counts.new_zeros(TIERS).scatter_add_(0, tiers, presence.long())
            score_sum = logits.new_zeros(TIERS).scatter_add_(0, tiers, (confidence.flatten() * presence))
            grad = ((quality * (-logits).sigmoid()).sum(1) / denominator).mean()
            diagnostics.update(qpc_loss=loss.detach(), qpc_numerator=numerator.sum(), qpc_positive_slots=counts.sum().float(),
                               qpc_crops=logits.new_tensor(len(logits)), qpc_logit_grad_l1=WEIGHT * grad,
                               qpc_crop_numerator=numerator.detach(), qpc_crop_denominator=denominator.float())
            diagnostics.update({f"qpc_count_q{i}": v.float() for i, v in enumerate(histogram.unbind())})
            diagnostics.update({f"qpc_score_sum_q{i}": v for i, v in enumerate(score_sum.unbind())})
    return loss
