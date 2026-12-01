"""Train-only binary-presence ranking for the fixed HQR candidate."""

import torch
from torch.nn import functional as F

from .prs import sort_loss
from .targets import dqs_targets


RANK_WEIGHT = .05
HQR_LOSS_FIELDS = ("hqr_rank_loss", "hqr_total_final_loss", "hqr_positive_slots", "hqr_eligible_background",
                   "hqr_selected_background", "hqr_empty_crops", "hqr_positive_quality", "hqr_positive_weight",
                   "hqr_weighted_positive_logit", "hqr_background_logit", "hqr_residual_abs_mean")


@torch.no_grad()
def ranking_masks(early, final, target):
    valid = target["valid"]
    labels = target["labels"].bool()
    occupied = F.max_pool2d((target["density"] > 0).float(), 3, stride=1, padding=1).bool()
    positive = (valid & labels).flatten(1)
    eligible = (valid & ~labels & ~occupied).flatten(1)
    k = torch.minimum(positive.sum(1), eligible.sum(1))
    priority = torch.maximum(early.float(), final.float()).flatten(1).masked_fill(~eligible, -torch.inf)
    order = torch.argsort(priority, dim=1, descending=True, stable=True)
    positions = torch.arange(order.shape[1], device=order.device)
    selected = torch.zeros_like(eligible).scatter_(1, order, positions < k[:, None])
    return positive, eligible, selected, k


def rank_loss(early, final, target, diagnostics=None, *, prs=False):
    z = final["logits"].float().flatten(1)
    positive, eligible, selected, k = ranking_masks(early["logits"], final["logits"], target)
    q = dqs_targets(final["offsets"], target, positive.reshape_as(target["labels"])).flatten(1)
    w = (.5 + .5*q) * positive
    norm = w.sum(1).clamp_min(.5)
    active_positive = positive & (k > 0)[:, None]
    center = (torch.where(selected, z, 0.) / k.clamp_min(1)[:, None]).sum(1)
    margin = torch.where(active_positive, center[:, None] - z, 0.)
    # Keep both empty cases connected with a zero gradient and average all crops.
    loss = ((F.softplus(margin) * w * active_positive).sum(1) / norm).mean()
    if diagnostics is not None:
        with torch.no_grad():
            diagnostics.update(hqr_rank_loss=loss.detach(), hqr_positive_slots=positive.sum().float(),
                               hqr_eligible_background=eligible.sum().float(), hqr_selected_background=k.sum().float(),
                               hqr_empty_crops=(k == 0).sum().float(),
                               hqr_positive_quality=q.sum() / positive.sum().clamp_min(1),
                               hqr_positive_weight=w.sum() / positive.sum().clamp_min(1),
                               hqr_weighted_positive_logit=((torch.where(positive, z, 0.) * w).sum(1) / norm).mean(),
                               hqr_background_logit=center.mean(),
                               hqr_residual_abs_mean=final["hqr_residual"].abs().mean())
    if prs:
        positive_indices = positive.flatten().nonzero().flatten()
        return loss, sort_loss(z.flatten().index_select(0, positive_indices),
                               q.flatten().index_select(0, positive_indices), diagnostics)
    return loss
