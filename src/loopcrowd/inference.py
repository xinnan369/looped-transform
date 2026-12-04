"""Full-frame tiled inference with source-aware, distinct count and AP views."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

from .data import image_tile
from .model.refinement import midpoint_uncertainty


def autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[precision])


def tile_axis(length, size, overlap):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("tile size must be positive and overlap must be in [0, size)")
    last = max(0, length - size)
    origins = list(range(0, last + 1, size - overlap))
    if origins[-1] != last:
        origins.append(last)
    boundaries = [0] + [(left + size + right) / 2 for left, right in zip(origins, origins[1:])] + [length]
    return list(zip(origins, boundaries, boundaries[1:]))


def decode(prediction, cutoff, stride=4, *, with_ids=False, with_quality=False):
    scores = prediction["logits"][0].float().sigmoid()
    slots, rows, cols = torch.where(scores > cutoff)
    offsets = prediction["offsets"][0, slots, :, rows, cols].float()
    x = (cols + offsets[:, 0]) * stride
    y = (rows + offsets[:, 1]) * stride
    values = torch.stack((x, y, scores[slots, rows, cols]), dim=1).cpu().numpy()
    if with_quality:
        quality = prediction["quality_logits"][0, slots, rows, cols].float().sigmoid().cpu().numpy()
        return values, torch.stack((rows, cols, slots), dim=1).cpu().numpy(), quality
    if with_ids:
        return values, torch.stack((rows, cols, slots), dim=1).cpu().numpy()
    return values


def score_union(native, refined, tile, floor, stride):
    """Keep both probabilities and original order for every slot in either raw view."""
    logits = torch.maximum(native["logits"].float(), refined["logits"].float())
    values, ids = decode({"logits": logits, "offsets": refined["offsets"]}, floor, stride, with_ids=True)
    row, col, slot = ids.T
    scores = [view["logits"][0].float().sigmoid()[slot, row, col].cpu().numpy()
              for view in (native, refined)]
    left, top, right, bottom = tile["image_xyxy"]
    xy = values[:, :2].astype(float)
    valid = ((xy >= 0) & (xy < [right - left, bottom - top])).all(axis=1)
    xy += [left, top]
    x0, y0, x1, y1 = tile["ownership_xyxy"]
    owned = valid & ((xy >= [x0, y0]) & (xy < [x1, y1])).all(axis=1)
    return np.column_stack((xy, *scores)), np.column_stack((np.full(len(ids), tile["tile_id"]), ids)), valid, owned


@dataclass(frozen=True)
class TilePredictions:
    """Every in-frame AP candidate with its source tile and ownership flag."""

    candidates: np.ndarray
    tile_ids: np.ndarray
    owned: np.ndarray
    tiles: list[dict]
    candidate_ids: np.ndarray | None = None
    quality_scores: np.ndarray | None = None

    def count_candidates(self):
        return self.candidates[self.owned]

    def fused_candidates(self):
        if self.quality_scores is None or self.quality_scores.shape != (len(self.candidates),):
            raise ValueError("fused ranking requires an aligned DQS readout")
        return fused_dqs_candidates(self.candidates, self.quality_scores)

    def diagnostics(self, count_threshold):
        high_score = self.candidates[:, 2] > count_threshold
        counted = self.owned & high_score
        points = self.candidates[counted, :2]
        ids = self.tile_ids[counted]
        pairs = cKDTree(points).query_pairs(2.0, output_type="ndarray")
        first, second = ids[pairs[:, 0]], ids[pairs[:, 1]]
        # A possibly ambiguous pair must originate from different tiles whose
        # valid image regions overlap. It is recorded and both points are kept.
        boxes = np.asarray([tile["image_xyxy"] for tile in self.tiles])
        overlap = (np.minimum(boxes[first, 2:], boxes[second, 2:])
                   > np.maximum(boxes[first, :2], boxes[second, :2])).all(axis=1)
        return {
            "ap_candidates": len(self.candidates),
            "count_excluded_by_ownership": int((high_score & ~self.owned).sum()),
            "ambiguous_owned_pairs_within_2px": int(((first != second) & overlap).sum()),
            "reconciled_pairs": 0,
        }

    def export(self):
        result = {
            "tiles": self.tiles,
            "columns": ["x", "y", "score", "tile_id", "owned"],
            "candidates": [row + [tile_id, owned] for row, tile_id, owned in
                           zip(self.candidates.tolist(), self.tile_ids.tolist(), self.owned.tolist())],
        }
        if self.candidate_ids is not None:
            result.update(candidate_id_columns=["tile", "row", "col", "slot"],
                          candidate_ids=self.candidate_ids.tolist())
        return result


def fused_dqs_candidates(candidates, quality):
    result = candidates.copy()
    result[:, 2] = np.multiply(candidates[:, 2], quality, dtype=np.float32)
    return result


def coordinate_pair(decoded, cells, output, tile, floor, stride):
    native, native_cells = decode({"logits": output["logits"], "offsets": output["native_offsets"]},
                                  floor, stride, with_ids=True)
    if not np.array_equal(cells, native_cells) or not np.array_equal(decoded[:, 2], native[:, 2]):
        raise ValueError("LCPR geometry views differ in native IDs or presence scores")
    left, top, right, bottom = tile["image_xyxy"]
    x0, y0, x1, y1 = tile["ownership_xyxy"]
    xy = np.stack((decoded[:, :2], native[:, :2])).astype(float)
    visible = ((xy >= 0) & (xy < [right-left, bottom-top])).all(axis=2)
    xy += [left, top]
    owned = visible & ((xy >= [x0, y0]) & (xy < [x1, y1])).all(axis=2)
    ids = np.column_stack((np.full(len(cells), tile["tile_id"], dtype=int), cells))
    pair = xy.transpose(1, 0, 2), decoded[:, 2], ids, visible.T, owned.T
    if "hqr_native_logits" in output:
        rows, cols, slots = torch.as_tensor(cells, device=output["logits"].device).T
        pair += tuple(output[key][0, slots, :, rows, cols].float().cpu().numpy()
                      for key in ("hqr_native_logits", "hqr_residual_logits", "offsets"))
    return pair


@torch.inference_mode()
def predict_image(model, image, config, device, *, loop_count=None, trace=None, require_finite=False,
                  export_identity=False, density_observer=None):
    return _predict_tiles(model, image, config, device, loop_count=loop_count, trace=trace,
                          require_finite=require_finite, export_identity=export_identity,
                          density_observer=density_observer)["final"]


@torch.inference_mode()
def predict_image_stages(model, image, config, device, *, require_finite=False):
    return _predict_tiles(model, image, config, device, staged=True, require_finite=require_finite)


@torch.inference_mode()
def predict_image_depth(model, image, config, device, *, diagnostic=True, export_identity=False,
                        midpoint_maps=None, refinement_gains=None, out_of_frame=None, native_final=None,
                        paired_final=None, quality=False, coordinate_pairs=None, loop_count=None, tile_observer=None):
    norms = []
    predictions = _predict_tiles(model, image, config, device, depth_norms=norms, require_finite=True, loop_count=loop_count,
                                 depth_diagnostic=diagnostic, export_identity=export_identity, midpoint_maps=midpoint_maps,
                                 refinement_gains=refinement_gains, out_of_frame=out_of_frame,
                                 native_final=native_final, paired_final=paired_final, quality=quality,
                                 coordinate_pairs=coordinate_pairs, tile_observer=tile_observer)
    return predictions, np.stack(norms)


def _predict_tiles(model, image, config, device, *, loop_count=None, trace=None, staged=False, require_finite=False,
                   depth_norms=None, depth_diagnostic=True, export_identity=False, midpoint_maps=None,
                   refinement_gains=None, out_of_frame=None, native_final=None, paired_final=None, quality=False,
                   coordinate_pairs=None, tile_observer=None, density_observer=None):
    if out_of_frame is not None and not export_identity:
        raise ValueError("out-of-frame identities require export_identity")
    if paired_final is not None and (native_final is None or not export_identity):
        raise ValueError("paired_final requires native_final and identities")
    if coordinate_pairs is not None and (depth_norms is None or not depth_diagnostic or not export_identity):
        raise ValueError("paired coordinates require four-stage diagnostic identities")
    if tile_observer is not None and (depth_norms is None or not depth_diagnostic or not export_identity):
        raise ValueError("tile observer requires diagnostic readouts and candidate identities")
    size, overlap = config["tile_size"], config["tile_overlap"]
    density_only = config.get("density_regression") == "density"
    if density_only and density_observer is None:
        raise ValueError("density-only inference requires a tile sink")
    stages = ("early", "final") if staged else ("final",)
    if depth_norms is not None:
        selected = model.depth_readout_stages(depth_diagnostic, **({"loop_count": loop_count} if loop_count is not None else {}))
        stages = tuple(selected.values())
    if native_final is not None:
        if depth_norms is None or getattr(model, "score_refiner", None) is None:
            raise ValueError("native_final requires an LCSR depth readout")
        stages += ("native_final",)
    by_stage = {stage: ([], [], []) for stage in stages}
    candidate_keys = {stage: [] for stage in stages} if export_identity else {}
    quality_scores = []
    tiles = []
    model_args = {}
    if loop_count is not None:
        model_args["loop_count"] = loop_count
    if trace is not None:
        model_args["trace"] = trace
    for top, y_min, y_max in tile_axis(image.height, size, overlap):
        for left, x_min, x_max in tile_axis(image.width, size, overlap):
            tile, width, height = image_tile(image, left, top, size)
            tile_id = len(tiles)
            tiles.append({
                "tile_id": tile_id, "image_xyxy": [left, top, left + width, top + height],
                "ownership_xyxy": [x_min, y_min, x_max, y_max],
            })
            observer = tile_observer(tiles[-1]) if tile_observer is not None else None
            with autocast(device, config["precision"]):
                batch = tile[None].to(device)
                refined = getattr(model, "refinement", None) is not None
                point_valid = None
                if refined or midpoint_maps is not None:
                    axes = torch.arange((size + model.stride - 1) // model.stride, device=device) * model.stride
                    point_valid = ((axes[:, None] < height) & (axes[None, :] < width))[None, None]
                refinement_args = {"point_valid": point_valid} if refined else {}
                if quality:
                    refinement_args["quality"] = True
                if coordinate_pairs is not None:
                    refinement_args["native_geometry"] = True
                if refined and refinement_gains is not None:
                    refinement_args["refinement_trace"] = lambda gain: refinement_gains.append(gain[0].cpu().numpy())
                if depth_norms is not None:
                    sums = []
                    native = {}

                    def trace_state(index, before, after):
                        if observer is not None:
                            observer.state(index, before, after)
                        if index in selected:
                            previous, current = before.float(), after.float()
                            sums.append(torch.stack((previous.square().mean(), (current - previous).square().mean())))

                    if native_final is not None:
                        def trace_score(logits, refined_logits, offsets):
                            if native:
                                raise ValueError("duplicate native-final trace for a tile")
                            native.update(logits=logits, offsets=offsets)

                        refinement_args["score_trace"] = trace_score
                    outputs = model.forward_depth_stages(batch, diagnostic=depth_diagnostic, state_trace=trace_state,
                                                         **({"loop_count": loop_count} if loop_count is not None else {}),
                                                         **({"block_trace": observer.block, "channel_trace": observer.channel,
                                                             "ordinary_final": getattr(model, "hqr", False)}
                                                            if observer is not None else {}),
                                                         **refinement_args)
                    if native_final is not None:
                        if not native or native["offsets"] is not outputs["final"]["offsets"]:
                            raise ValueError("missing native-final trace or different offsets")
                        outputs["native_final"] = native
                    depth_norms.append(torch.stack(sums).cpu().numpy())
                    if not np.isfinite(depth_norms[-1]).all():
                        raise ValueError("nonfinite depth state update")
                else:
                    outputs = (model.forward_stages(batch) if staged else
                               {"final": model(batch, **model_args, **refinement_args)})
                if midpoint_maps is not None:
                    scores, valid = midpoint_uncertainty(outputs["early"]["logits"], point_valid)
                    midpoint_maps.append((scores[0].cpu().numpy(), valid[0].cpu().numpy()))
            if require_finite:
                keys = ("density",) if density_only else ("logits", "offsets")
                finite = [torch.isfinite(output[key]).all() for output in outputs.values() for key in keys]
                if quality:
                    finite.append(torch.isfinite(outputs["final"]["quality_logits"]).all())
                if not torch.stack(finite).all():
                    raise ValueError("nonfinite tiled logits or offsets")
            if density_observer is not None:
                mass = outputs["final"]["density"][0, 0]
                if mass.dtype != torch.float32 or not (torch.isfinite(mass) & (mass >= 0)).all():
                    raise ValueError("invalid native density tile")
                density_observer(tiles[-1], mass.cpu().numpy())
            if density_only:
                continue
            if observer is not None:
                observer.finish(outputs, config["localization_min_score"], model.stride)
            if paired_final is not None:
                paired_final.append(score_union(native, outputs["final"], tiles[-1],
                                                config["localization_min_score"], model.stride))
            for stage, output in outputs.items():
                predictions, ids, ownership = by_stage[stage]
                with_quality = quality and stage == "final"
                decoded = decode(output, config["localization_min_score"], model.stride,
                                 with_ids=export_identity, with_quality=with_quality)
                if with_quality:
                    decoded, cells, q = decoded
                elif export_identity:
                    decoded, cells = decoded
                if coordinate_pairs is not None and "native_offsets" in output:
                    paired = coordinate_pair(decoded, cells, output, tiles[-1], config["localization_min_score"], model.stride)
                    coordinate_pairs.setdefault(stage, []).append(paired)
                decoded = decoded.astype(float)
                valid = ((decoded[:, :2] >= 0) & (decoded[:, :2] < [width, height])).all(axis=1)
                if out_of_frame is not None:
                    invalid_cells = cells[~valid]
                    out_of_frame.setdefault(stage, []).append(
                        np.column_stack((np.full(len(invalid_cells), tile_id, dtype=int), invalid_cells)))
                points = decoded[valid]
                points[:, :2] += [left, top]
                owned = ((points[:, :2] >= [x_min, y_min]) & (points[:, :2] < [x_max, y_max])).all(axis=1)
                predictions.append(points)
                source = np.full(len(points), tile_id, dtype=int)
                ids.append(source)
                ownership.append(owned)
                if export_identity:
                    candidate_keys[stage].append(np.column_stack((source, cells[valid])))
                if with_quality:
                    quality_scores.append(q[valid])
    if density_only:
        return {"final": None}
    results = {stage: TilePredictions(*(np.concatenate(values) for values in arrays), tiles,
                                      np.concatenate(candidate_keys[stage]) if export_identity else None,
                                      np.concatenate(quality_scores) if quality and stage == "final" else None)
               for stage, arrays in by_stage.items()}
    if native_final is not None:
        native_final.append(results.pop("native_final"))
    return results
