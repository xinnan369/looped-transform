"""Confidence refinements for fixed-loop point models."""

import torch
from torch import nn
from torch.nn import functional as F

REFINEMENT_MODES = ("guided", "placebo")


class FinalScoreRefiner(nn.Module):
    """Shared per-candidate logit residual with detached stage-3 context."""

    def __init__(self):
        super().__init__()
        self.input = nn.Linear(2, 16)
        self.output = nn.Linear(16, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, previous, current):
        with torch.autocast(device_type=current.device.type, enabled=False):
            current = current.float()
            scores = torch.stack((previous.detach().float(), current), dim=-1)
            return current + self.output(F.silu(self.input(scores))).squeeze(-1)


def midpoint_uncertainty(logits, valid=None):
    probability = logits.detach().float().sigmoid()
    score = (4 * probability * (1 - probability)).amax(dim=1, keepdim=True)
    if valid is None:
        valid = torch.ones_like(score, dtype=torch.bool)
    if valid.shape != score.shape:
        raise ValueError("point-grid validity must match the midpoint logits")
    score = F.max_pool2d(score.masked_fill(~valid, 0), 2, 2, ceil_mode=True)
    valid = F.max_pool2d(valid.float(), 2, 2, ceil_mode=True).bool()
    return score[:, 0], valid[:, 0]


def refinement_gain(logits, valid=None, *, mode="guided"):
    score, support = midpoint_uncertainty(logits, valid)
    return gain_from_uncertainty(score, support, mode=mode)


def gain_from_uncertainty(score, support, *, mode):
    """Construct or permute the gains from an aligned midpoint map."""
    # Subtracting an anchor first preserves exact centering for constant maps.
    relative = (score - score.amax(dim=(-2, -1), keepdim=True)).masked_fill(~support, 0)
    mean = relative.sum(dim=(-2, -1), keepdim=True) / support.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    gain = torch.where(support, 1 + .25 * (relative - mean), 1.)
    if mode == "placebo":
        values = []
        for sample, mask in zip(gain, support, strict=True):
            shifted = torch.ones_like(sample)
            active = sample[mask]
            shifted[mask] = active.roll(active.numel() // 2)
            values.append(shifted)
        return torch.stack(values)
    return gain


def refine_update(before, after, gain):
    if gain.shape != before.shape[:-1]:
        raise ValueError("midpoint confidence grid must match the P3 tokens")
    scale = gain.unsqueeze(-1)
    updated = before.float() + scale * (after.float() - before.float())
    return torch.where(scale == 1, after, updated.to(after.dtype))
