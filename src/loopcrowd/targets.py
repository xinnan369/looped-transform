"""Deterministic slot assignment and losses shared by all model variants."""

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import NAP_THRESHOLDS


def point_targets(points, width, height, slots=2, stride=4, valid_width=None, valid_height=None, *,
                  spacings=None, original_ids=None, anchor_capacity=None):
    columns, rows = (width + stride - 1) // stride, (height + stride - 1) // stride
    labels = np.zeros((slots, rows, columns), dtype=np.float32)
    offsets = np.zeros((slots, 2, rows, columns), dtype=np.float32)
    counts = np.zeros((rows, columns), dtype=np.int64)
    valid_width = width if valid_width is None else valid_width
    valid_height = height if valid_height is None else valid_height
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not (((points >= 0) & (points < [valid_width, valid_height])).all()):
        raise ValueError("target points must be finite and within the valid image region")
    quality = {}
    anchors = []
    if original_ids is not None and (len(original_ids) != len(points) or len(np.unique(original_ids)) != len(points)
                                    or np.any(np.asarray(original_ids) < 0) or anchor_capacity < len(points)):
        raise ValueError("QP-LCU crop identities must be unique with sufficient capacity")
    if spacings is not None:
        if len(spacings) != len(points) or not np.isfinite(spacings).all() or np.any(np.asarray(spacings) <= 0):
            raise ValueError("each DQS point requires positive finite full-image spacing")
        spacing_slots = np.ones_like(labels, dtype=np.float64)
        gt_slots = np.zeros_like(offsets, dtype=np.float64)
        quality = {"dqs_spacing": torch.from_numpy(spacing_slots), "dqs_gt_xy": torch.from_numpy(gt_slots)}
    for index, (x, y) in sorted(enumerate(points), key=lambda item: tuple(item[1])):
        column, row = int(x // stride), int(y // stride)
        slot = counts[row, column]
        counts[row, column] += 1
        if slot < slots:
            labels[slot, row, column] = 1
            offsets[slot, :, row, column] = x / stride - column, y / stride - row
            if spacings is not None:
                spacing_slots[slot, row, column] = spacings[index]
                gt_slots[slot, :, row, column] = x, y
            if original_ids is not None:
                anchors.append(((slot*rows+row)*columns+column,original_ids[index]))

    if original_ids is not None:
        pairs = np.full((anchor_capacity,2),-1,dtype=np.int32)
        pairs[:len(anchors)] = np.asarray(sorted(anchors),dtype=np.int32).reshape(-1,2)
        quality.update(qp_anchor_slots=torch.from_numpy(pairs[:,0].copy()),qp_anchor_ids=torch.from_numpy(pairs[:,1].copy()))
    valid = ((np.arange(rows)[:, None] * stride < valid_height)
             & (np.arange(columns)[None, :] * stride < valid_width))
    return {
        "labels": torch.from_numpy(labels),
        "offsets": torch.from_numpy(offsets),
        "valid": torch.from_numpy(valid[None]),
        "density": torch.from_numpy(counts[None].astype(np.float32)),
        "heads": torch.tensor(len(points)),
        "overflow": torch.tensor(np.maximum(counts - slots, 0).sum()),
    } | quality


DQS_AUXILIARY_WEIGHT = .10
DQS_NEGATIVE_WEIGHT = .10
DQS_LOSS_FIELDS = ("dqs_quality_loss", "dqs_positive_loss", "dqs_negative_loss", "dqs_total_final_loss")


@torch.no_grad()
def dqs_targets(offsets, target, positive, stride=4):
    # Same local FP32 decode as inference, then exact cleaned GT and evaluator's FP64 geometry.
    decoded = offsets.detach().float()
    x = (decoded[:, :, 0] + torch.arange(decoded.shape[-1], device=decoded.device)) * stride
    y = (decoded[:, :, 1] + torch.arange(decoded.shape[-2], device=decoded.device)[:, None]) * stride
    gt = target["dqs_gt_xy"]
    distance = ((x.double() - gt[:, :, 0]).square() + (y.double() - gt[:, :, 1]).square()).sqrt()
    ratio = distance / target["dqs_spacing"]
    deltas = ratio.new_tensor(NAP_THRESHOLDS)
    hits = (len(NAP_THRESHOLDS) - torch.bucketize(ratio, deltas, right=True)).float()
    return torch.where(positive, hits / len(NAP_THRESHOLDS), 0.)


def dqs_quality_loss(prediction, target, components=None):
    valid = target["valid"]
    positive = target["labels"].bool() & valid
    negative = ~target["labels"].bool() & valid
    labels = dqs_targets(prediction["offsets"], target, positive)
    logits = torch.where(valid, prediction["quality_logits"].float(), 0.)
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    pos = (losses * positive).sum() / positive.sum().clamp_min(1)
    neg = (losses * negative).sum() / negative.sum().clamp_min(1)
    loss = pos + DQS_NEGATIVE_WEIGHT * neg
    if components is not None:
        components.update(dqs_quality_loss=loss.detach(), dqs_positive_loss=pos.detach(), dqs_negative_loss=neg.detach())
    return loss


@torch.no_grad()
def point_quality(offsets, target_offsets, positive):
    """Detached quality from the existing assigned slot, in stride-4 cell units."""
    error_squared = (offsets.detach().float() - target_offsets.float()).square().sum(dim=2)
    return torch.where(positive, .5 + .5 * torch.exp(-2 * error_squared), 0.)


def point_loss(prediction, target, density_weight=0, components=None, *, quality_aware=False):
    logits, labels = prediction["logits"].float(), target["labels"]
    valid, positive = target["valid"], labels.bool()
    scores = logits.sigmoid()
    if quality_aware:
        quality = point_quality(prediction["offsets"], target["offsets"], positive)
        focal = torch.where(positive, .25, .75) * (quality - scores).square()
    else:
        quality = labels
        focal = torch.where(positive, 0.25 * (1 - scores).square(), 0.75 * scores.square())
    normalizer = labels.sum().clamp_min(1)
    classification = (F.binary_cross_entropy_with_logits(logits, quality, reduction="none")
                      * focal * valid).sum() / normalizer
    offset_error = F.smooth_l1_loss(prediction["offsets"].float(), target["offsets"], reduction="none")
    regression = (offset_error * positive.unsqueeze(2)).sum() / normalizer
    if components is not None:
        components.update(classification_loss=classification.detach(), offset_loss=regression.detach())
    loss = classification + regression
    if density_weight:
        density_error = F.smooth_l1_loss(prediction["density"].float(), target["density"], reduction="none")
        loss = loss + density_weight * (density_error * valid).sum() / valid.sum().clamp_min(1)
    return loss
