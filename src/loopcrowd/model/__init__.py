"""Fixed-depth head-point models with a common CNN and point head."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import ResNet18_Weights, resnet18

from .continuous_time import BRANCHES, DEPTHS, TimeGates, time_norms
from .refinement import REFINEMENT_MODES, FinalScoreRefiner, refine_update, refinement_gain


@contextmanager
def uncached_autocast():
    # A no-grad weight cast must not populate the surrounding AMP cache.
    enabled = torch.is_autocast_cache_enabled()
    torch.set_autocast_cache_enabled(False)
    try:
        yield
    finally:
        torch.set_autocast_cache_enabled(enabled)

CHANNEL_GATES = {
    "shared_2_channel_residual": ("attention", "ffn"),
    "shared_2_channel_residual_state": ("attention", "ffn", "state"),
    "unshared_2_channel_residual_state": ("attention", "ffn", "state"),
    "shared_4_channel_residual_state": ("attention", "ffn", "state"),
    "unshared_4_channel_residual_state": ("attention", "ffn", "state"),
    "shared_8_channel_residual_state": ("attention", "ffn", "state"),
    "unshared_8_channel_residual_state": ("attention", "ffn", "state"),
}
DEPTH4_VARIANTS = ("shared_4", "unshared_4", "shared_4_channel_residual_state", "unshared_4_channel_residual_state")
SHIFTED_DEPTH4_VARIANTS = ("shifted_shared_4", "shifted_unshared_4")
DEPTH8_VARIANTS = ("shared_8", "unshared_8", "shared_8_channel_residual_state", "unshared_8_channel_residual_state")
DEPTH_VARIANTS = (*DEPTH4_VARIANTS, *DEPTH8_VARIANTS)
UNSHARED_DENSITY_SEEDS = (42002, 42003, 42004)
VARIANTS = {
    "cnn_only": (0, False),
    "shared_1": (1, True),
    "shared_2": (2, True),
    "shared_2_tied_gain": (2, True),
    "shared_2_stage_gain": (2, True),
    "unshared_2": (2, False),
    "shared_2_channel_residual": (2, True),
    "shared_2_channel_residual_state": (2, True),
    "unshared_2_channel_residual_state": (2, False),
    "shared_4": (4, True),
    "unshared_4": (4, False),
    "shared_4_channel_residual_state": (4, True),
    "unshared_4_channel_residual_state": (4, False),
    "shared_8": (8, True),
    "unshared_8": (8, False),
    "shared_8_channel_residual_state": (8, True),
    "unshared_8_channel_residual_state": (8, False),
    "shifted_shared_2": (2, True),
    "shifted_unshared_2": (2, False),
    "shifted_shared_4": (4, True),
    "shifted_unshared_4": (4, False),
}
WEIGHTS = "IMAGENET1K_V1"
GAIN_STAGES = {"shared_2_tied_gain": 1, "shared_2_stage_gain": 2}


def pretrained_path():
    filename = ResNet18_Weights[WEIGHTS].url.rsplit("/", 1)[-1]
    return Path(torch.hub.get_dir()) / "checkpoints" / filename


def window_partition(tokens, size, shift=0):
    """Partition NHWC tokens into non-overlapping windows with a key padding mask."""
    batch, height, width, channels = tokens.shape
    padded_h = ((height + shift + size - 1) // size) * size
    padded_w = ((width + shift + size - 1) // size) * size
    # Shift the grid origin by padding, so opposite image edges never wrap into
    # the same window. The key mask excludes both the shifted and size padding.
    padded = F.pad(tokens, (0, 0, shift, padded_w - width - shift, shift, padded_h - height - shift))

    def partition(value):
        return (value.reshape(batch, padded_h // size, size, padded_w // size, size, -1)
                .permute(0, 1, 3, 2, 4, 5).reshape(-1, size * size, value.shape[-1]))

    row = torch.arange(padded_h, device=tokens.device)[:, None]
    col = torch.arange(padded_w, device=tokens.device)[None, :]
    rows = (row < shift) | (row >= height + shift)
    cols = (col < shift) | (col >= width + shift)
    padding = (rows | cols)[None, :, :, None].expand(batch, -1, -1, -1)
    return partition(padded), partition(padding).squeeze(-1)


def window_reverse(windows, shape, size, shift=0):
    batch, height, width, channels = shape
    rows = (height + shift + size - 1) // size
    cols = (width + shift + size - 1) // size
    padded = (windows.reshape(batch, rows, cols, size, size, channels)
              .permute(0, 1, 3, 2, 4, 5).reshape(batch, rows * size, cols * size, channels))
    return padded[:, shift:shift + height, shift:shift + width]


class WindowBlock(nn.Module):
    def __init__(self, width=192, heads=6, window_size=8):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, tokens, shift=0, *, gains=None, trace=None, channel_scales=None, norms=None):
        norm1, norm2 = (self.norm1, self.norm2) if norms is None else norms
        before = tokens
        windows, padding = window_partition(norm1(tokens), self.window_size, shift)
        attended, _ = self.attn(windows, windows, windows, key_padding_mask=padding, need_weights=False)
        attention = window_reverse(attended, tokens.shape, self.window_size, shift)
        if gains is not None:
            attention = gains[0] * attention
        if channel_scales is not None:
            attention = attention * channel_scales[0].to(dtype=attention.dtype)
        tokens = tokens + attention
        feedforward = self.ffn(norm2(tokens))
        if gains is not None:
            feedforward = gains[1] * feedforward
        if channel_scales is not None:
            feedforward = feedforward * channel_scales[1].to(dtype=feedforward.dtype)
        tokens = tokens + feedforward
        if trace is not None:
            trace(before, tokens, attention, feedforward)
        return tokens


class LoopCrowd(nn.Module):
    stride = 4

    def __init__(
        self, variant, slots=2, pretrained=False, density=False,
        loop_embedding=False, gradient_checkpointing=False, freeze_backbone_bn=False, depth_screen=False,
        refinement=None, loop_norm=False, lcsr=False, dqs=False, lcpr=False, hqr=False, qp_lcu=False,
        continuous_time=False, independent_final_block=False, full_shb_train_only=False, density_mode=None,
        unshared_density_seeds=UNSHARED_DENSITY_SEEDS, capacity=None,
    ):
        super().__init__()
        self.loops, self.shared = VARIANTS[variant]
        self.depth_screen = variant in DEPTH_VARIANTS or (depth_screen and variant in SHIFTED_DEPTH4_VARIANTS)
        density_only = density_mode == "density"
        density_unshared = density_mode in ("density", "dual") and variant == "unshared_4"
        if density_mode is not None and (
            density_mode not in ("density", "dual") or (variant != "shared_4" and not density_unshared) or slots != 2
            or not all((depth_screen, loop_norm, continuous_time, full_shb_train_only))
            or any((density, refinement, loop_embedding, gradient_checkpointing, freeze_backbone_bn,
                    lcsr, dqs, lcpr, independent_final_block))
            or (hqr, qp_lcu) != ((False, False) if density_only else (True, True))
        ):
            raise ValueError("invalid registered density or dual F4-B architecture")
        self.density_mode = density_mode
        if refinement is not None and (refinement not in REFINEMENT_MODES or variant not in SHIFTED_DEPTH4_VARIANTS
                                       or not depth_screen or density or loop_embedding or gradient_checkpointing):
            raise ValueError("confidence refinement requires an ungated shifted K=4 depth screen")
        self.refinement = refinement
        qp_compatible = ((variant in ("shared_4", "shifted_shared_4") or (density_unshared and density_mode == "dual"))
                         and depth_screen and loop_norm
                         and slots == 2 and not (lcsr or dqs or lcpr))
        if type(qp_lcu) is not bool or (qp_lcu and not qp_compatible):
            raise ValueError("QP-LCU requires a two-slot, shared K=4 depth screen with LoopNorm")
        if type(loop_norm) is not bool or (loop_norm and (
            not (variant == "shifted_shared_4" or qp_lcu or density_only) or not depth_screen or refinement is not None
            or density or loop_embedding or gradient_checkpointing
        )):
            raise ValueError("loop_norm requires an ungated shifted shared K=4 depth screen")
        if type(lcsr) is not bool or (lcsr and (not loop_norm or slots != 2)):
            raise ValueError("LCSR requires the two-slot loop-normalized depth screen")
        if type(dqs) is not bool or (dqs and (not loop_norm or lcsr or slots != 2)):
            raise ValueError("DQS requires the two-slot loop-normalized depth screen without LCSR")
        if type(lcpr) is not bool or (lcpr and (not loop_norm or lcsr or dqs or slots != 2)):
            raise ValueError("LCPR requires the original two-slot loop-normalized depth screen")
        if type(hqr) is not bool or (hqr and (not loop_norm or lcsr or dqs or lcpr or slots != 2)):
            raise ValueError("HQR requires the original two-slot loop-normalized depth screen")
        if type(full_shb_train_only) is not bool or (full_shb_train_only and (
            independent_final_block or not ((continuous_time and (qp_lcu or density_only))
            or (variant == "shifted_unshared_4" and not any((loop_norm, hqr, qp_lcu, continuous_time, lcsr, dqs, lcpr, refinement))))
        )):
            raise ValueError("invalid LC-021A model")
        if type(continuous_time) is not bool or (continuous_time and not (
            density_only or (qp_lcu and (full_shb_train_only or (variant == "shifted_shared_4" and hqr)))
        )):
            raise ValueError("continuous time requires the original shifted HQR + QP-LCU architecture")
        if type(independent_final_block) is not bool or (independent_final_block and not continuous_time):
            raise ValueError("S3+U1 requires the original shifted continuous-time HQR + QP-LCU architecture")
        self.shifted = variant.startswith("shifted_")
        self.slots = slots
        if type(slots) is not int or slots < 1:
            raise ValueError("slots must be a positive integer")
        self.gradient_checkpointing = gradient_checkpointing
        self.freeze_backbone_bn = freeze_backbone_bn

        # Initialize the common modules first so each control starts identically at the same seed.
        cnn = resnet18(weights=None)
        if pretrained:
            path = pretrained_path()
            if not path.is_file():
                raise FileNotFoundError(f"pretrained ResNet18 checkpoint must exist locally: {path}")
            cnn.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.p2 = nn.Sequential(cnn.conv1, cnn.bn1, cnn.relu, cnn.maxpool, cnn.layer1)
        self.p3 = cnn.layer2
        if capacity is not None and not (capacity in ("B", "W", "BW", "L3", "L3S") and variant == "shared_4"
                and full_shb_train_only and continuous_time and loop_norm and slots == 2
                and density_mode in ("dual", "density") and not independent_final_block):
            raise ValueError("invalid LC-048A capacity")
        width = 240 if capacity in ("W", "BW") else 192
        self.project = nn.Conv2d(128, width, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(64 + width, width, 3, padding=1, bias=False),
            nn.GroupNorm(24, width), nn.ReLU(),
        )
        self.point_logits = nn.Conv2d(width, slots, 1)
        nn.init.constant_(self.point_logits.bias, -4.59511985)
        self.point_offsets = nn.Conv2d(width, slots * 2, 1)
        self.density = nn.Conv2d(192, 1, 1) if density else None
        self.embedding = nn.Parameter(torch.zeros(192)) if loop_embedding else None
        self.blocks = nn.ModuleList(WindowBlock(width) for _ in range(1 if self.shared or density_unshared else self.loops))
        self.loop_norms = (nn.ModuleList(nn.ModuleList(deepcopy(norm) for norm in
                            (self.blocks[0].norm1, self.blocks[0].norm2)) for _ in range(self.loops - 1))
                           if loop_norm else None)
        stages = GAIN_STAGES.get(variant)
        self.gain_logits = nn.Parameter(torch.zeros(stages, 2)) if stages else None
        self.channel_gate_names = CHANNEL_GATES.get(variant, ())
        self.channel_gate_deltas = (
            nn.Parameter(torch.zeros(self.loops, len(self.channel_gate_names), 192, dtype=torch.float32))
            if self.channel_gate_names else None
        )
        self.score_refiner = None
        if lcsr:
            with torch.random.fork_rng(devices=[]):
                self.score_refiner = FinalScoreRefiner()
        self.quality_head = None
        if dqs:
            channels = self.fuse[0].out_channels
            if channels != 192 or self.point_logits.in_channels != channels:
                raise ValueError("DQS requires 192 channels in the existing final decoder")
            with torch.random.fork_rng(devices=[]):
                self.quality_head = nn.Conv2d(channels, slots, 1)
            nn.init.zeros_(self.quality_head.weight)
            nn.init.zeros_(self.quality_head.bias)
        self.coordinate_update = None
        self.hqr = hqr
        if lcpr or hqr:
            if self.fuse[0].out_channels != width or self.point_offsets.out_channels != 4 or self.stride != 4:
                raise ValueError("coordinate refinement requires a matching stride-4 decoder with four coordinate channels")
            with torch.random.fork_rng(devices=[]):
                self.coordinate_update = nn.Conv2d(width + 4, 4, 1)
            nn.init.zeros_(self.coordinate_update.weight)
            nn.init.zeros_(self.coordinate_update.bias)
        self.time_gates = TimeGates(width) if continuous_time else None
        self.full_shb_train_only = full_shb_train_only
        self.final_block = deepcopy(self.blocks[0]) if independent_final_block else None
        if self.final_block is not None:
            # Call four uses its existing external LoopNorm anchor.
            del self.final_block.norm1, self.final_block.norm2
        if density_mode is not None:
            with torch.random.fork_rng(devices=[]):
                self.density = nn.Conv2d(width, 1, 1)
            nn.init.zeros_(self.density.weight)
            nn.init.constant_(self.density.bias, -4.59511985)
            if density_only:
                del self.point_logits, self.point_offsets
        if density_unshared:
            for seed in unshared_density_seeds:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    block = WindowBlock()
                # Step-specific external LoopNorms replace these unused affinities.
                del block.norm1, block.norm2
                self.blocks.append(block)
        if capacity in ("L3", "L3S"):
            self.layer3 = cnn.layer3
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                self.project = nn.Conv2d(256, width, 1)
        if capacity == "L3S":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42051)
                self.lateral8 = nn.Conv2d(128, 192, 1, bias=False)
                nn.init.zeros_(self.lateral8.weight)
        if capacity in ("B", "BW"):
            from torchvision.models.resnet import BasicBlock
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42048)
                for _ in range(2):
                    block = BasicBlock(128, 128)
                    for conv in (block.conv1, block.conv2):
                        nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
                    nn.init.zeros_(block.bn2.weight)
                    self.p3.append(block)
        if self.freeze_backbone_bn:
            self.train()

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_backbone_bn:
            for layer in (*self.p2.modules(), *self.p3.modules()):
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        return self

    def loop_gains(self):
        if self.gain_logits is None:
            return None
        return (2 * self.gain_logits.sigmoid()).expand(self.loops, 2)

    def loop_norm_layers(self):
        """Read the two affine layers for each call in execution order."""
        if self.loop_norms is None:
            return ()
        return ((self.blocks[0].norm1, self.blocks[0].norm2), *self.loop_norms)

    @torch.no_grad()
    def loop_norm_statistics(self):
        layers = self.loop_norm_layers()
        return [[torch.stack((
            (norm.weight.float() - 1).norm(), norm.bias.float().norm(),
            (norm.weight.float() - layers[0][branch].weight.float()).norm(),
            (norm.bias.float() - layers[0][branch].bias.float()).norm(),
        )).tolist() for branch, norm in enumerate(pair)] for pair in layers]

    def forward_stages(self, images):
        """Decode the first and second fixed-window calls with the same point head."""
        return self(images, return_stages=True)

    def depth_readout_stages(self, diagnostic=False, *, loop_count=None):
        calls = self.loops if loop_count is None else loop_count
        supported = DEPTHS if self.time_gates is not None and self.final_block is None and not self.full_shb_train_only else (self.loops,)
        if type(calls) is not int or calls not in supported:
            raise ValueError("unsupported depth readout count")
        midpoint, final = calls // 2 - 1, calls - 1
        if not diagnostic:
            return {midpoint: "early", final: "final"}
        names = {midpoint: "early", final: "final"}
        return {index: names.get(index, f"stage{index + 1}") for index in range(calls)}

    def forward_depth_stages(self, images, *, diagnostic=False, state_trace=None, channel_trace=None, point_valid=None,
                             refinement_trace=None, score_trace=None, quality=False, native_geometry=False, hqr_stats=False,
                             qpr_teacher=False, loop_count=None, block_trace=None, ordinary_final=False):
        """Read the midpoint and final state, or every state in one diagnostic forward."""
        stages = self.depth_readout_stages(diagnostic, loop_count=loop_count)
        return self(images, depth_stages=stages, state_trace=state_trace, channel_trace=channel_trace,
                    point_valid=point_valid, refinement_trace=refinement_trace, score_trace=score_trace,
                    **({"loop_count": loop_count} if loop_count is not None else {}),
                    **({"trace": block_trace} if block_trace is not None else {}),
                    **({"ordinary_final": True} if ordinary_final else {}),
                    **({"quality": True} if quality else {}),
                    **({"native_geometry": True} if native_geometry else {}), **({"hqr_stats": True} if hqr_stats else {}),
                    **({"qpr_teacher": True} if qpr_teacher else {}))

    @torch.no_grad()
    def channel_gate_statistics(self):
        if self.channel_gate_deltas is None:
            return []
        scales = 1 + self.channel_gate_deltas
        stats = torch.stack((scales.amin(-1), scales.amax(-1), scales.mean(-1),
                             scales.norm(dim=-1), self.channel_gate_deltas.norm(dim=-1)), dim=-1).tolist()
        return [
            {"stage": stage, "branch": branch, "min": low, "max": high, "mean": mean,
             "l2": norm, "delta_l2": delta_norm}
            for stage, stage_stats in enumerate(stats, 1)
            for branch, (low, high, mean, norm, delta_norm) in zip(self.channel_gate_names, stage_stats, strict=True)
        ]

    def forward(self, images, *, loop_count=None, trace=None, return_stages=False, channel_trace=None,
                depth_stages=None, state_trace=None, point_valid=None, refinement_trace=None, score_trace=None,
                quality=False, native_geometry=False, hqr_stats=False, qpr_teacher=False, ordinary_final=False):
        calls = self.loops if loop_count is None else loop_count
        timed = self.time_gates is not None
        if type(calls) is not int or not 0 <= calls <= self.loops:
            raise ValueError("loop_count must be an integer inside the model's fixed depth")
        if self.loops == 8 and calls != 8:
            raise ValueError("K=8 variants require all eight fixed loop calls")
        if self.channel_gate_deltas is not None and calls != self.loops:
            raise ValueError("channel-gated variants require both fixed loop calls")
        if return_stages and (self.loops != 2 or calls != 2 or (not self.shared and self.shifted)):
            raise ValueError("stage predictions require both calls of a supported two-call model")
        if depth_stages is not None and (not self.depth_screen or (not timed and calls != self.loops) or return_stages):
            raise ValueError("depth readouts require all calls of a supported fixed-window model")
        if self.refinement is not None and calls != 4:
            raise ValueError("confidence refinement requires all four calls")
        if timed and calls not in DEPTHS:
            raise ValueError("continuous time supports K=2, 3 or 4")
        if self.final_block is not None and calls != 4:
            raise ValueError("S3+U1 requires all four calls")
        if self.full_shb_train_only and calls != 4:
            raise ValueError("LC-021A requires all four calls")
        if self.loop_norms is not None and calls != 4 and not timed:
            raise ValueError("loop_norm requires all four calls")
        refine_final = self.score_refiner is not None and (depth_stages is None or 3 in depth_stages)
        if score_trace is not None and not refine_final:
            raise ValueError("score_trace requires an LCSR final readout")
        if quality and (self.quality_head is None or (depth_stages is not None and self.loops - 1 not in depth_stages)):
            raise ValueError("quality requires a DQS final readout")
        if native_geometry and (self.coordinate_update is None or depth_stages != self.depth_readout_stages(
            True, loop_count=calls if timed else None
        )):
            raise ValueError("native geometry requires a four-stage coordinate diagnostic")
        if hqr_stats and not self.hqr:
            raise ValueError("HQR residual statistics require the HQR head")
        if ordinary_final and (not self.hqr or depth_stages is None or depth_stages.get(calls - 1) != "final"):
            raise ValueError("ordinary final coordinates require the staged HQR final readout")
        if qpr_teacher and (timed or not self.training or not self.hqr or depth_stages != self.depth_readout_stages()):
            raise ValueError("QPR teacher requires the HQR midpoint/final training path")
        readouts = {}
        coordinate_state = None
        p2 = self.p2(images)
        features = self.p3(p2)
        lateral = {}
        if hasattr(self, "lateral8"):
            lateral["skip8"] = F.interpolate(self.lateral8(features), size=p2.shape[-2:], mode="nearest")
        if hasattr(self, "layer3"):
            features = self.layer3(features)
        tokens = self.project(features).permute(0, 2, 3, 1)
        gains = self.loop_gains()
        timed_scales = self.time_gates(calls) if timed else None
        anchors = self.loop_norm_layers() if timed else None
        midpoint, final_call = calls // 2 - 1, calls - 1
        for index in range(calls):
            block = self.final_block if self.final_block is not None and index == 3 else self.blocks[0 if self.shared else index]
            if self.embedding is not None:
                tokens = tokens + self.embedding
            shift = block.window_size // 2 if self.shifted and index % 2 else 0
            block_args = {}
            if timed:
                block_args["norms"] = time_norms(anchors, index, calls)
                scales = timed_scales[index]
                block_args["channel_scales"] = scales[:2]
            elif self.loop_norms is not None and index:
                block_args["norms"] = self.loop_norms[index - 1]
            if gains is not None:
                block_args["gains"] = gains[index]
            if trace is not None:
                block_args["trace"] = partial(trace, index)
            if timed or self.channel_gate_deltas is not None or state_trace is not None or self.refinement is not None:
                before = tokens
            if self.channel_gate_deltas is not None:
                scales = 1 + self.channel_gate_deltas[index]
                block_args["channel_scales"] = scales[:2]
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, shift, use_reentrant=False, **block_args)
            else:
                tokens = block(tokens, shift, **block_args)
            if timed:
                tokens = tokens * scales[2].to(dtype=tokens.dtype)
                if channel_trace is not None:
                    channel_trace(index, before, tokens, dict(zip(BRANCHES, scales, strict=True)))
            elif self.channel_gate_deltas is not None:
                if len(self.channel_gate_names) == 3:
                    tokens = tokens * scales[2].to(dtype=tokens.dtype)
                if channel_trace is not None:
                    channel_trace(index, before, tokens, dict(zip(self.channel_gate_names, scales, strict=True)))
            if self.refinement is not None and index > 1:
                tokens = refine_update(before, tokens, spatial_gain)
            if return_stages and index == 0:
                early = self._decode(p2, tokens, **lateral)
            if state_trace is not None:
                state_trace(index, before, tokens)
            selected = depth_stages is not None and index in depth_stages
            if qpr_teacher and index == 2:
                readouts["qpr_teacher"] = self._detached_points(p2, tokens)
            if self.hqr and index in (midpoint, final_call):
                features = self._decode_features(p2, tokens, **lateral)
                native = self.point_offsets(features)
                if index == midpoint:
                    coordinate_state = native.float().sigmoid()
                    if selected:
                        readouts[depth_stages[index]] = dict(logits=self.point_logits(features),
                                                           offsets=native.sigmoid().unflatten(1, (self.slots, 2)))
                        if self.density_mode == "dual":
                            readouts[depth_stages[index]]["density"] = F.softplus(self.density(features).float())
                elif selected or depth_stages is None:
                    native_fp32, residual, offsets = self._hqr_offsets(features, coordinate_state, native)
                    prediction = dict(logits=self.point_logits(features), offsets=offsets)
                    if self.density_mode == "dual":
                        prediction["density"] = F.softplus(self.density(features).float())
                    if ordinary_final:
                        prediction["ordinary_offsets"] = native.sigmoid().unflatten(1, (self.slots, 2))
                    if native_geometry:
                        prediction["native_offsets"] = native_fp32.sigmoid().unflatten(1, (self.slots, 2))
                        prediction["hqr_native_logits"] = native_fp32.unflatten(1, (self.slots, 2))
                        prediction["hqr_residual_logits"] = residual.unflatten(1, (self.slots, 2))
                    if hqr_stats:
                        prediction["hqr_residual"] = residual.detach()
                    if selected:
                        readouts[depth_stages[index]] = prediction
                    else:
                        return prediction
                continue
            if self.coordinate_update is not None and not self.hqr and index >= 1:
                features = self._decode_features(p2, tokens)
                coordinate_state, offsets = self._coordinate_step(features, coordinate_state)
                if selected or (depth_stages is None and index == 3):
                    prediction = {"logits": self.point_logits(features), "offsets": offsets}
                    if native_geometry and index >= 2:
                        prediction["native_offsets"] = self._native_offsets(features)
                    if selected:
                        readouts[depth_stages[index]] = prediction
                    else:
                        return prediction
                continue
            if selected or (self.refinement is not None and index == 1):
                options = {"quality": True} if quality and index == self.loops - 1 else {}
                prediction = self._decode(p2, tokens, **options, **lateral)
                if refine_final and index == 3:
                    prediction = self._refine_final_score(previous_score, prediction, score_trace)
                if selected:
                    readouts[depth_stages[index]] = prediction
                if self.refinement is not None and index == 1:
                    spatial_gain = refinement_gain(prediction["logits"], point_valid, mode=self.refinement)
                    if refinement_trace is not None:
                        refinement_trace(spatial_gain)
            if refine_final and index == 2:
                previous_score = (prediction["logits"].detach() if selected
                                  else self._detached_score(p2, tokens))
        if depth_stages is not None:
            return readouts
        final = self._decode(p2, tokens, **({"quality": True} if quality else {}), **lateral)
        if refine_final:
            final = self._refine_final_score(previous_score, final, score_trace)
        return {"early": early, "final": final} if return_stages else final

    def _refine_final_score(self, previous, prediction, trace):
        native = prediction["logits"]
        refined = self.score_refiner(previous, native)
        if trace is not None:
            trace(native, refined, prediction["offsets"])
        return prediction | {"logits": refined}

    @torch.no_grad()
    def _detached_score(self, p2, tokens):
        with uncached_autocast():
            return self.point_logits(self._decode_features(p2, tokens))

    @torch.no_grad()
    def _detached_points(self, p2, tokens):
        with uncached_autocast():
            return self._decode(p2, tokens)

    def _decode_features(self, p2, tokens, *, skip8=None):
        p3 = F.interpolate(tokens.permute(0, 3, 1, 2), size=p2.shape[-2:], mode="nearest")
        if skip8 is not None:
            p3 = p3 + skip8
        return self.fuse(torch.cat((p2, p3), dim=1))

    def _coordinate_step(self, features, previous):
        if previous is None:
            state = self.point_offsets(features).float()
        else:
            inputs = torch.cat((features, previous.sigmoid().to(features.dtype)), dim=1)
            state = previous + self.coordinate_update(inputs).float()
        if not torch.isfinite(state).all():
            raise ValueError("nonfinite LCPR coordinate state")
        return state, state.sigmoid().unflatten(1, (self.slots, 2))

    def _native_offsets(self, features):
        logits = self.point_offsets(features).unflatten(1, (self.slots, 2))
        return torch.where(torch.isfinite(logits), logits.sigmoid(), float("nan"))

    def _hqr_offsets(self, features, midpoint, native):
        logits = self.coordinate_update(torch.cat((features, midpoint.to(features.dtype)), dim=1)).float()
        native = native.float()
        if not (torch.isfinite(logits).all() & torch.isfinite(native).all() & torch.isfinite(midpoint).all()):
            raise ValueError("nonfinite HQR coordinate state")
        residual = .5 * logits.tanh()
        return native, residual, (native + residual).sigmoid().unflatten(1, (self.slots, 2))

    def _decode(self, p2, tokens, *, quality=False, **lateral):
        features = self._decode_features(p2, tokens, **lateral)
        if self.density_mode == "density":
            mdc = getattr(self, "density_mdc", None)
            if mdc is not None:
                features = mdc(features)
            return {"density": F.softplus(self.density(features).float())}
        batch, _, height, width = features.shape
        result = {
            "logits": self.point_logits(features),
            "offsets": self.point_offsets(features).reshape(batch, self.slots, 2, height, width).sigmoid(),
        }
        if self.density is not None:
            result["density"] = F.softplus(self.density(features))
        if quality:
            result["quality_logits"] = self.quality_head(features)
        return result
