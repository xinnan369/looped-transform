"""Full-channel three-column MDC adaptation for the LC-035A density head."""

import torch
from torch import nn


MDC64 = "lc035a_mdc64_v1"
PATHS = ("branch1", "branch2", "branch3", "shortcut")
TELEMETRY_FIELDS = tuple(
    f"mdc_{stage}_{path}_activation_l2" for stage in ("early", "final") for path in PATHS
) + tuple(
    f"mdc_{path}_gradient_l2" for path in PATHS
) + tuple(
    f"mdc_bn{index}_{stat}" for index in range(1, 8) for stat in ("mean_l2", "variance_mean", "batches")
)


def _stage(inputs, outputs, kernel, dilation=1):
    return (
        nn.Conv2d(inputs, outputs, kernel, padding=(kernel // 2) * dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class MDC64Features(nn.Module):
    """Map stride-four fused features to three stacked branches plus a shortcut."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(*_stage(192, 64, kernel), *_stage(64, 64, 3, dilation))
            for kernel, dilation in ((1, 1), (3, 2), (5, 3))
        )
        self.shortcut = nn.Sequential(*_stage(192, 192, 1))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")

    def forward(self, features):
        return torch.cat([branch(features) for branch in self.branches], dim=1) + self.shortcut(features)
