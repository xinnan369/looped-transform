"""Detached tile-local state reductions and ordinary-head native candidates."""

import numpy as np
import torch

from loopcrowd.inference import decode


EPS = 1e-12
STRIDE = 8
STAGES = ("k1", "k2", "k3", "k4", "actual")
MASKS = ("owned", "valid")


def token_masks(tile, shape, device):
    """Use stride-8 receptive-field centers at pixel coordinates 0.5 + 8j."""
    left, top, right, bottom = tile["image_xyxy"]
    x0, y0, x1, y1 = tile["ownership_xyxy"]
    x = left + .5 + STRIDE * torch.arange(shape[1], device=device)
    y = top + .5 + STRIDE * torch.arange(shape[0], device=device)
    valid = (y[:, None] < bottom) & (x[None, :] < right)
    owned = valid & (y[:, None] >= y0) & (y[:, None] < y1) & (x[None, :] >= x0) & (x[None, :] < x1)
    return {"owned": owned, "valid": valid}


def gram_matrix(states, mask):
    values = torch.stack([state[0][mask].flatten().double() for state in states])
    increments = values[1:] - values[:-1]
    values = torch.cat((values, increments, values[:4] - values[4]))
    return values @ values.T


def measures(gram, elements):
    """Derive metrics after summing unnormalized dot products over source tiles."""
    norm = np.sqrt(np.maximum(np.diag(gram), 0.))
    denominator = max(elements, 1)

    def cosine(i, j):
        if elements == 0 or min(norm[i], norm[j]) <= EPS:
            return None
        return float(np.clip(gram[i, j] / (norm[i] * norm[j]), -1., 1.))

    return [{"step": k, "state_rms": float(norm[k] / np.sqrt(denominator)),
             "cos_final": cosine(k, 4), "residual_to_final": float(norm[9 + k] / max(norm[4], EPS)) if k < 4 else 0.,
             "update_rms": float(norm[4 + k] / np.sqrt(denominator)) if k else None,
             "rel_previous": float(norm[4 + k] / max(norm[k - 1], EPS)) if k else None,
             "rel_current": float(norm[4 + k] / max(norm[k], EPS)) if k else None,
             "cos_consecutive": cosine(k - 1, k) if k else None,
             "cos_updates": cosine(3 + k, 4 + k) if k >= 2 else None,
             "zero_state_norm": int(norm[k] <= EPS), "zero_update_norm": int(norm[4 + k] <= EPS) if k else 0}
            for k in range(5)]


def native_pool(output, tile, floor, stride):
    values, cells = decode(output, floor, stride, with_ids=True)
    ids = np.column_stack((np.full(len(cells), tile["tile_id"]), cells)).astype(np.int32)
    row, col, slot = cells.T
    raw = torch.cat((output["logits"][0, slot, row, col].float().unsqueeze(1),
                     output["offsets"][0, slot, :, row, col].float()), dim=1).cpu().numpy()
    left, top, right, bottom = tile["image_xyxy"]
    xy = values[:, :2].astype(float) + [left, top]
    valid = ((xy >= [left, top]) & (xy < [right, bottom])).all(axis=1)
    x0, y0, x1, y1 = tile["ownership_xyxy"]
    owned = valid & ((xy >= [x0, y0]) & (xy < [x1, y1])).all(axis=1)
    return np.column_stack((xy, values[:, 2], raw)), ids, valid, owned


class TileTrajectory:
    def __init__(self, capture, tile):
        self.capture, self.tile = capture, tile
        self.states, self.residuals, self.gates = [], [], []
        self.pre_gate = None

    def block(self, index, before, after, attention, ffn):
        if len(self.states) != (0 if index == 0 else index + 1):
            raise ValueError("unexpected block trace order")
        if index == 0:
            if before.ndim != 4 or before.shape[0] != 1 or before.shape[-1] != 192:
                raise ValueError("unexpected token tensor geometry")
            self.masks = token_masks(self.tile, before.shape[1:3], before.device)
            self.states.append(before.detach())
        self.pre_gate = after.detach()
        self.residuals.append({name: self.energy(v) for name, v in (("attention_sq", attention), ("ffn_sq", ffn))})

    def channel(self, index, before, after, scales):
        if index != len(self.gates) or tuple(scales) != ("attention", "ffn", "state"):
            raise ValueError("unexpected time-gate trace")
        values = torch.stack([v.detach().float() for v in scales.values()])
        self.gates.append(torch.stack((values.mean(1), values.square().mean(1).sqrt(), values.amin(1),
                                       values.amax(1), (values < 0).float().mean(1)), dim=1))

    def energy(self, value):
        v = value.detach().float()[0]
        return {name: v[mask].square().sum(dtype=torch.float64) for name, mask in self.masks.items()}

    def state(self, index, before, after):
        if index + 1 != len(self.states) or before.data_ptr() != self.states[-1].data_ptr() or self.pre_gate is None:
            raise ValueError("state trace does not form one four-call trajectory")
        self.residuals[-1]["state_gate_sq"] = self.energy(after.detach().float() - self.pre_gate.float())
        self.pre_gate = None
        self.states.append(after.detach())

    def finish(self, outputs, floor, stride):
        if len(self.states) != 5 or tuple(outputs) != ("stage1", "early", "stage3", "final"):
            raise ValueError("unexpected staged inference")
        if len(self.gates) != (4 if self.capture.timed else 0):
            raise ValueError("missing or unexpected F time-gate statistics")
        if not torch.stack([state.isfinite().all() for state in self.states]).all():
            raise ValueError("nonfinite trajectory state")
        tile = self.tile | {"features_per_token": self.states[0].shape[-1],
                            "lattice_tokens": int(np.prod(self.states[0].shape[1:3]))}
        for name, mask in self.masks.items():
            gram = gram_matrix(self.states, mask).cpu().numpy()
            residuals = [{key: float(pair[name]) for key, pair in step.items()} for step in self.residuals]
            if not np.isfinite(gram).all() or not all(np.isfinite(v) for step in residuals for v in step.values()):
                raise ValueError("nonfinite tile reductions")
            tile[name] = {"tokens": int(mask.sum()), "gram": gram.tolist(), "residual_energies": residuals}
        self.states.clear()
        if self.gates:
            tile["gate_scales"] = torch.stack(self.gates).cpu().numpy().tolist()
        self.capture.tiles.append(tile)
        stages = list(outputs.values())
        endpoint = stages[-1]
        ordinary = {"logits": endpoint["logits"], "offsets": endpoint.get("ordinary_offsets", endpoint["offsets"])}
        for name, output in zip(STAGES, (*stages[:3], ordinary, endpoint), strict=True):
            self.capture.pools[name].append(native_pool(output, tile, floor, stride))


class ImageTrajectory:
    def __init__(self, *, timed):
        self.timed = timed
        self.tiles = []
        self.pools = {stage: [] for stage in STAGES}

    def tile(self, metadata):
        return TileTrajectory(self, metadata)

    def arrays(self):
        return {f"{stage}_{key}": np.concatenate(values) for stage, pools in self.pools.items()
                for key, values in zip(("native", "ids", "valid", "owned"), zip(*pools), strict=True)}
