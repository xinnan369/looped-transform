"""Full-channel three-column MDC adaptation for the LC-035A density head."""

import torch
from torch import nn


MDC64 = "lc035a_mdc64_v1"
MDC64_GN = "lc036a_mdc64_gn_v1"
PATHS = ("branch1", "branch2", "branch3", "shortcut")
PATH_FIELDS = tuple(
    f"mdc_{stage}_{path}_activation_l2" for stage in ("early", "final") for path in PATHS
) + tuple(
    f"mdc_{path}_gradient_l2" for path in PATHS
)
TELEMETRY_FIELDS = PATH_FIELDS + tuple(
    f"mdc_bn{index}_{stat}" for index in range(1, 8) for stat in ("mean_l2", "variance_mean", "batches")
)
GN_FIELDS = PATH_FIELDS + tuple(
    f"mdc_gn{index}_{stage}_{side}_{stat}" for index in range(1, 8)
    for stage in ("early", "final") for side in ("pre", "post") for stat in ("abs_mean", "variance")
)


def _stage(inputs, outputs, kernel, dilation=1, *, group_norm=False):
    norm = nn.GroupNorm(outputs // 8, outputs) if group_norm else nn.BatchNorm2d(outputs)
    return (
        nn.Conv2d(inputs, outputs, kernel, padding=(kernel // 2) * dilation, dilation=dilation, bias=False),
        norm,
        nn.ReLU(),
    )


class MDC64Features(nn.Module):
    """Map stride-four fused features to three stacked branches plus a shortcut."""

    def __init__(self, *, group_norm=False):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(*_stage(192, 64, kernel, group_norm=group_norm),
                          *_stage(64, 64, 3, dilation, group_norm=group_norm))
            for kernel, dilation in ((1, 1), (3, 2), (5, 3))
        )
        self.shortcut = nn.Sequential(*_stage(192, 192, 1, group_norm=group_norm))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")

    def forward(self, features):
        return torch.cat([branch(features) for branch in self.branches], dim=1) + self.shortcut(features)


def sampled_group_moments(tensor, groups):
    """Summarize detached FP32 group moments on a fixed stride-16 spatial sample."""
    sample = tensor.detach()[:, :, ::16, ::16].float().reshape(tensor.shape[0], groups, -1)
    var, mean = torch.var_mean(sample, dim=-1, correction=0)
    return mean.abs().mean(), var.mean()
