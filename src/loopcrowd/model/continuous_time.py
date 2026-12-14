"""Continuous-time conditioning for the opt-in shared-counting depth screen."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


DEPTHS = (2, 3, 4)
BRANCHES = ("attention", "ffn", "state")


def interval_encoding(index, depth):
    t0, t1 = index / depth, (index + 1) / depth
    terms = []
    for j in range(8):
        frequency = math.tau * 2**j
        terms.extend((math.sin(frequency * t0), math.cos(frequency * t0),
                      math.sin(frequency * t1), math.cos(frequency * t1)))
    return terms


class TimeGates(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, len(BRANCHES)*width))
            nn.init.normal_(self.mlp[0].weight, std=.02)
            nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("encodings", torch.tensor(
            [interval_encoding(i, k) for k in DEPTHS for i in range(k)], dtype=torch.float32))

    def forward(self, depth):
        start = sum(range(DEPTHS[0], depth))
        with torch.autocast(device_type=self.encodings.device.type, enabled=False):
            delta = self.mlp(self.encodings[start:start + depth])
        return 1 + delta.reshape(depth, len(BRANCHES), -1)


def anchor_weights(index, depth):
    # Position expressed in quarter-time units. Integer arithmetic keeps anchors exact.
    lower, numerator = divmod(4 * (index + 1), depth)
    if lower < 1:
        return (0,), 0.
    if numerator == 0:
        return (lower - 1,), 0.
    return (lower - 1, lower), numerator / depth


def active_anchors(depth):
    return tuple(sorted({anchor for i in range(depth) for anchor in anchor_weights(i, depth)[0]}))


def time_norms(anchors, index, depth):
    selected, weight = anchor_weights(index, depth)
    if len(selected) == 1:
        return anchors[selected[0]]
    left, right = (anchors[i] for i in selected)
    return tuple(partial(F.layer_norm, normalized_shape=a.normalized_shape,
                         weight=torch.lerp(a.weight, b.weight, weight),
                         bias=torch.lerp(a.bias, b.bias, weight), eps=a.eps)
                 for a, b in zip(left, right, strict=True))
