"""Train, validate and resume fixed-loop comparisons."""

import hashlib
import math
import json
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .accuracy_diagnosis import density
from .calibration import count_match_metrics, json_digest, summarize_counts
from .data import TrainingCrops, collate_crop_bins, load_rgb, photometric_enabled, training_spacings
from .density_regression import BACKGROUND, BACKGROUND_FIELDS, FIELDS as DENSITY_FIELDS, HYBRID_FIELDS, RECOVERY, RECOVERY_FIELDS, density_loss
from .diagnostics import LoopStatistics
from .ema import ParameterEMA, preserve_training_context
from .experiment import (
    DEFAULT_CONFIG, checkpoint, continuous_time_mode, density_regression_mode, file_sha, full_shb_mode, independent_final_mode, load_checkpoint, make_model,
    MATRIX, matrix_arm, CAPACITY, CAPACITY_DATA, capacity_arm, FUSION, L3, L3S, BJ_REPLICA, bjp_dataset,
    ABLATION, LOG_TRANSFER, UJ_PROGRESSIVE, UJ_REPLICA, uj_dataset, ablation_arm, transfer_dataset, progressive_aux, provenance, seed_all,
    state_sha, weight_provenance, write_json,
)
from .hqr import HQR_LOSS_FIELDS, RANK_WEIGHT, rank_loss
from .inference import autocast, predict_image, predict_image_stages
from .grouped_validation import grouped_validation
from .lcsr_diagnostic import (
    EPOCH as LEDGER_EPOCH, DQSLedger, HQRLedger, LCPRLedger, LCSRLedger, PairedHQRLedger,
    PairedNativeLedger, QACSLedger, SHADevelopmentLedger, SHBAblationLedger, SHBFactorialLedger, capture_due,
)
from .manifest import read_manifest
from .metrics import SCORE_THRESHOLDS, count_metrics, point_nap, score_threshold_sweep
from .model.continuous_time import DEPTHS, active_anchors
from .model.mdc import GN_FIELDS, MDC64, MDC64_GN, PATHS as MDC_PATHS, TELEMETRY_FIELDS as MDC_FIELDS, sampled_group_moments
from .prs import PRS_LOSS_FIELDS, SORT_WEIGHT
from .qp_lcu import QP_FIELDS, WEIGHT as QP_WEIGHT, build_scenes, qp_loss
from .qpr import QPR_FIELDS, WEIGHT as QPR_WEIGHT, qpr_loss
from .qpc import FIELDS as QPC_FIELDS, WEIGHT as QPC_WEIGHT, qpc_loss
from .scheduling import UpdateSchedule
from .targets import DQS_AUXILIARY_WEIGHT, DQS_LOSS_FIELDS, dqs_quality_loss, point_loss


FINAL_UPDATE_FIELDS = ("loss", "gradient_l2", "independent_final_gradient_l2", "qp_selected", "hqr_rank_loss")
FULL_SHB_UPDATE_FIELDS = ("loss", "gradient_l2", "early_loss", "final_loss")
UNSHARED_POINT_FIELDS = ("early_classification_loss", "early_offset_loss", "classification_loss", "offset_loss",
                         "hqr_rank_loss", "qp_loss", "qpc_loss")


def _unshared_density(config):
    return config.get("variant") == "unshared_4" and config.get("density_regression") in ("density", "dual")


def gpu_scaler(device, precision):
    return torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and precision == "fp16")


def optimizer_for(model, config):
    return torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])


def empty_alpha(epoch):
    if type(epoch) is not int or not 1 <= epoch <= 80:
        raise ValueError("BJ-LS requires an explicit epoch in 1..80")
    if epoch <= 40:
        return 0.
    if epoch >= 70:
        return 1.
    return .5 * (1 - math.cos(math.pi * (epoch - 40) / 30))


def progressive_recipe(config):
    if BJ_REPLICA in config:
        return bjp_dataset(config) is not None
    if L3S in config:
        return capacity_arm(config) == "L3S" and config[L3S] != "deploy"
    if L3 in config:
        return capacity_arm(config) == "L3" and config[L3] != "deploy"
    if FUSION in config:
        return capacity_arm(config) == "BW" and config[FUSION] != "deploy"
    if capacity_arm(config):
        return CAPACITY_DATA in config
    return progressive_aux(config) or uj_dataset(config) or matrix_arm(config) in ("BJ-P", "UJ-P")


def auxiliary_weight(epoch):
    if type(epoch) is not int or not 1 <= epoch <= 80:
        raise ValueError("LC-040A requires one-based epochs 1 through 80")
    if epoch <= 40:
        return 1.0
    if epoch >= 70:
        return .1
    return .1 + .45 * (1 + math.cos(math.pi * (epoch - 40) / 30))


def supervised_point_loss(model, images, target, config, diagnostics=None, *, loop_count=None, epoch=None):
    multiplier = auxiliary_weight(epoch) if progressive_recipe(config) else None
    weight = config.get("early_loss_weight")
    if weight is None:
        return point_loss(model(images), target, config["density_weight"], diagnostics)
    options = {"point_valid": target["valid"]} if config.get("refinement") else {}
    if loop_count is not None:
        if not config.get("continuous_time"):
            raise ValueError("explicit training depth requires continuous time")
        options["loop_count"] = loop_count
    if config.get("continuous_time") and diagnostics is not None:
        gate_stats, state_stats = [], []

        @torch.no_grad()
        def record_time_step(index, before, after, scales):
            gate_stats.append(torch.stack([(scale - 1).square().mean().sqrt() for scale in scales.values()]))
            previous, delta = before.float(), after.float() - before.float()
            state_stats.append(torch.stack((previous.square().mean().sqrt(), delta.square().mean().sqrt())))

        options["channel_trace"] = record_time_step
    if config.get("dqs"):
        options["quality"] = True
    if config.get("hqr") and diagnostics is not None:
        options["hqr_stats"] = True
    if config.get("qpr"):
        options["qpr_teacher"] = True
    factor = ablation_arm(config)
    if matrix_arm(config):
        factor = "BJ-L" if matrix_arm(config) == "BJ-R" else "relative"
    if transfer_dataset(config):
        factor = "BJ-L"
    recovery = config.get("density_recovery") == RECOVERY or factor in ("BJ-L", "BJ-LH", "BJ-LS")
    alpha = empty_alpha(epoch) if factor == "BJ-LS" else None
    if alpha is not None and diagnostics is not None:
        diagnostics["empty_alpha"] = images.new_tensor(alpha, dtype=torch.float32)
    empty_sqrt = config.get("density_background") == BACKGROUND
    logits = []
    hook = (model.density.register_forward_hook(lambda _module, _args, out: logits.append(out.detach()))
            if (recovery or factor) and diagnostics is not None else None)
    activation = {}
    moments = {}
    mdc_hooks = []
    mdc_mode = config.get("density_mdc")
    if mdc_mode in (MDC64, MDC64_GN) and diagnostics is not None:
        def collect_activation(name):
            activation[name] = []
            def record(_module, _arguments, output):
                activation[name].append(torch.linalg.vector_norm(output.detach(), dtype=torch.float32))
            return record

        for name, module in zip(MDC_PATHS, (*model.density_mdc.branches, model.density_mdc.shortcut), strict=True):
            mdc_hooks.append(module.register_forward_hook(collect_activation(name)))
        if mdc_mode == MDC64_GN:
            def collect_moments(index):
                moments[index] = []
                def record(module, arguments, output):
                    moments[index].append((sampled_group_moments(arguments[0], module.num_groups),
                                           sampled_group_moments(output, module.num_groups)))
                return record

            layers = (m for m in model.density_mdc.modules() if isinstance(m, torch.nn.GroupNorm))
            for i, layer in enumerate(layers, 1):
                mdc_hooks.append(layer.register_forward_hook(collect_moments(i)))
    try:
        predictions = (model.forward_depth_stages(images, **options) if config.get("depth_screen") else model.forward_stages(images))
    finally:
        if hook is not None:
            hook.remove()
        for handle in mdc_hooks:
            handle.remove()
    for name, values in activation.items():
        for stage, value in zip(("early", "final"), values, strict=True):
            diagnostics[f"mdc_{stage}_{name}_activation_l2"] = value
    for i, values in moments.items():
        for stage, pair in zip(("early", "final"), values, strict=True):
            for side, (mean, variance) in zip(("pre", "post"), pair, strict=True):
                diagnostics[f"mdc_gn{i}_{stage}_{side}_abs_mean"] = mean
                diagnostics[f"mdc_gn{i}_{stage}_{side}_variance"] = variance
    if config.get("continuous_time") and diagnostics is not None:
        diagnostics.update(time_gate_delta_rms=torch.stack(gate_stats), time_state_rms=torch.stack(state_stats))
    mode = config.get("density_regression")
    if mode:
        early_logits, final_logits = logits if hook is not None else (None, None)
        density_early = density_loss(predictions["early"]["density"], target, "early", diagnostics,
                                     log_count=recovery, logits=early_logits, empty_sqrt=empty_sqrt,
                                     crop_errors=mdc_mode == MDC64_GN or factor is not None,
                                     empty_linear=factor == "BJ-LH", empty_alpha=alpha)
        density_final = density_loss(predictions["final"]["density"], target, "final", diagnostics,
                                     log_count=recovery, logits=final_logits, empty_sqrt=empty_sqrt,
                                     crop_errors=mdc_mode == MDC64_GN or factor is not None,
                                     empty_linear=factor == "BJ-LH", empty_alpha=alpha)
        density_total = density_final + .25 * density_early
        if mode == "density":
            if diagnostics is not None:
                zero = density_total.new_zeros(())
                diagnostics.update(early_loss=density_early.detach(), final_loss=density_final.detach(),
                                   classification_loss=zero, offset_loss=zero,
                                   early_classification_loss=zero, early_offset_loss=zero)
            return density_total
    early_parts = {} if diagnostics is not None else None
    early = point_loss(predictions["early"], target, config["density_weight"], early_parts)
    final = point_loss(predictions["final"], target, config["density_weight"], diagnostics,
                       quality_aware=config.get("qacs", False))
    if diagnostics is not None:
        diagnostics.update({f"early_{key}": value for key, value in early_parts.items()})
        diagnostics.update(early_loss=early.detach(), final_loss=final.detach())
    if config.get("dqs"):
        final = final + DQS_AUXILIARY_WEIGHT * dqs_quality_loss(predictions["final"], target, diagnostics)
        if diagnostics is not None:
            diagnostics["dqs_total_final_loss"] = final.detach()
    if config.get("hqr"):
        prs = config.get("prs", False)
        rank = rank_loss(predictions["early"], predictions["final"], target, diagnostics, prs=prs)
        if prs:
            rank, sorting = rank
        final = final + RANK_WEIGHT * rank
        if diagnostics is not None:
            diagnostics["hqr_total_final_loss"] = final.detach()
        if prs:
            final = final + SORT_WEIGHT * sorting
            if diagnostics is not None:
                diagnostics["prs_total_final_loss"] = final.detach()
    if config.get("qp_lcu"):
        final = final + QP_WEIGHT * qp_loss(predictions["final"], target, diagnostics)
        if diagnostics is not None:
            diagnostics["qp_total_final_loss"] = final.detach()
    if config.get("qpr"):
        final = final + QPR_WEIGHT * qpr_loss(predictions["qpr_teacher"], predictions["final"], target, diagnostics)
        if diagnostics is not None:
            diagnostics["qpr_total_final_loss"] = final.detach()
    if config.get("qpc"):
        final = final + QPC_WEIGHT * qpc_loss(predictions["final"], target, diagnostics)
    total = final + weight * early
    if factor and diagnostics is not None:
        diagnostics["point_objective"] = total.detach()
    if multiplier is not None:
        weighted = total if multiplier == 1.0 else multiplier * total
        if diagnostics is not None:
            diagnostics["auxiliary_terms"] = torch.stack((
                total.new_tensor(multiplier), total.detach(), weighted.detach(), density_total.detach(),
                diagnostics["early_loss"], diagnostics["final_loss"], diagnostics["hqr_rank_loss"],
                diagnostics["qp_loss"], diagnostics["qpc_loss"]))
        return weighted + density_total
    return total + density_total if mode else total


def train_step(model, optimizer, scaler, images, target, config, device, diagnostics=None, *, require_finite=False,
               loop_count=None, epoch=None):
    optimizer.zero_grad(set_to_none=True)
    with autocast(device, config["precision"]):
        loss = supervised_point_loss(model, images, target, config, diagnostics, loop_count=loop_count, epoch=epoch)
    scaler.scale(loss).backward()
    if diagnostics is not None:
        scaler.unscale_(optimizer)
        grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        norms = torch._foreach_norm(grads)
        diagnostics["gradient_l2"] = torch.linalg.vector_norm(torch.stack(norms))
        if config.get("density_recovery") == RECOVERY or ABLATION in config or LOG_TRANSFER in config or MATRIX in config:
            diagnostics["head_bias_gradient"] = model.density.bias.grad.detach().float().sum()
            diagnostics["head_weight_gradient_l2"] = model.density.weight.grad.detach().float().norm()
        if config.get("density_mdc") in (MDC64, MDC64_GN):
            mdc = model.density_mdc
            for name, module in zip(MDC_PATHS, (*mdc.branches, mdc.shortcut), strict=True):
                parameters = [p.grad.detach() for p in module.parameters()]
                diagnostics[f"mdc_{name}_gradient_l2"] = torch.stack(torch._foreach_norm(parameters)).norm()
            norms = (layer for layer in mdc.modules() if isinstance(layer, torch.nn.BatchNorm2d))
            for i, norm in enumerate(norms, 1):
                diagnostics[f"mdc_bn{i}_mean_l2"] = norm.running_mean.detach().norm()
                diagnostics[f"mdc_bn{i}_variance_mean"] = norm.running_var.detach().mean()
                diagnostics[f"mdc_bn{i}_batches"] = norm.num_batches_tracked.detach().float()
        if _unshared_density(config):
            block_norms = []
            for block in model.blocks:
                grads = [p.grad for name, p in block.named_parameters() if name.startswith(("attn.", "ffn."))]
                if any(g is None for g in grads):
                    raise ValueError("unshared density block has a disconnected gradient")
                block_norms.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm([g.detach() for g in grads]))))
            diagnostics["density_block_grad_l2"] = torch.stack(block_norms)
        if config.get("independent_final_block"):
            final_grads = [p.grad for p in model.final_block.parameters()]
            if any(value is None for value in final_grads):
                raise ValueError("independent final block is missing a parameter gradient")
            diagnostics["independent_final_gradient_l2"] = torch.linalg.vector_norm(
                torch.stack(torch._foreach_norm([value.detach() for value in final_grads])))
        if config.get("loop_norm"):
            affine = [parameter for pair in model.loop_norm_layers() for layer in pair for parameter in
                      (layer.weight, layer.bias)]
            if config.get("continuous_time"):
                active = active_anchors(4 if loop_count is None else loop_count)
                if any((parameter.grad is not None) != (i // 4 in active) for i, parameter in enumerate(affine)):
                    raise ValueError("continuous-time LoopNorm gradient activity differs")
                norms = [p.grad.detach().norm() if p.grad is not None else p.new_zeros(()) for p in affine]
            else:
                if any(parameter.grad is None for parameter in affine):
                    raise ValueError("loop norm affine is dormant")
                norms = torch._foreach_norm([parameter.grad.detach() for parameter in affine])
            diagnostics["loop_norm_gradient_l2"] = torch.stack(norms).reshape(4, 2, 2)
    if require_finite and not torch.isfinite(torch.cat([v.reshape(-1) for v in (loss.detach(), *diagnostics.values())])).all():
        raise ValueError("nonfinite training loss or gradient before optimizer step")
    scaler.step(optimizer)
    scaler.update()
    return loss.detach()


def evaluate(model, records, manifest_dir, config, device, all_predictions=None, sweep=False, per_image=False,
             *, trace=None):
    model.eval()
    samples, count_samples, expected, observed = [], [], [], []
    summary = {}
    image_counts = []
    threshold = config["count_threshold"]
    if sweep and config["localization_min_score"] > min(SCORE_THRESHOLDS):
        raise ValueError("score floor is above the first validation sweep threshold")
    for record in records:
        with load_rgb(record, manifest_dir) as image:
            predictions = predict_image(model, image, config, device, trace=trace)
        if all_predictions is not None:
            all_predictions.append({
                "image_id": record.image_id, "dataset": record.dataset, **predictions.export(),
            })
        for key, value in predictions.diagnostics(threshold).items():
            summary[key] = summary.get(key, 0) + value
        if record.points is not None:
            owned = predictions.count_candidates()
            expected.append(len(record.points))
            observed.append(int((owned[:, 2] > threshold).sum()))
            if per_image:
                image_counts.append({
                    "image_id": record.image_id, "width": record.image_width, "height": record.image_height,
                    "expected_heads": expected[-1], "predicted_heads": observed[-1],
                })
            samples.append((record.points, predictions.candidates))
            if sweep:
                count_samples.append((record.points, owned))
    result = {
        "images": len(records), "labeled_images": len(expected),
        "count": count_metrics(observed, expected) if expected else None,
        "expected_heads": sum(expected) if expected else None,
        "predicted_heads_on_labeled": sum(observed) if expected else None,
        "nap_local_v1": point_nap(samples) if samples else None,
        "nwpu_official_f1": "not_ready",
        "candidate_diagnostics": summary,
        "nap_score_floor": config["localization_min_score"],
    }
    if sweep:
        result["score_threshold_sweep"] = score_threshold_sweep(count_samples)
    if per_image:
        result["per_image_counts"] = image_counts
    return result


def evaluate_outputs(model, records, manifest_dir, config, device, *, staged):
    model.eval()
    stages = ("early", "final") if staged else ("final",)
    samples = {stage: [] for stage in stages}
    counts = {stage: [] for stage in stages}
    cutoff = config["count_threshold"]
    for record in records:
        with load_rgb(record, manifest_dir) as image:
            outputs = (predict_image_stages(model, image, config, device) if staged
                       else {"final": predict_image(model, image, config, device)})
        for stage, predictions in outputs.items():
            owned = predictions.count_candidates()
            active = owned[owned[:, 2] > cutoff]
            matched, = count_match_metrics(record.points, active, (cutoff,))
            counts[stage].append({"gt": len(record.points), "matches": matched})
            samples[stage].append((record.points, predictions.candidates))
    result = {}
    for stage, rows in counts.items():
        metrics = summarize_counts(rows, "matches")
        result[stage] = {
            "images": len(records), "count": {key: metrics[key] for key in ("mae", "rmse")},
            "expected_heads": metrics["gt"], "predicted_heads_on_labeled": metrics["predicted"],
            "nap_local_v1": point_nap(samples[stage]), "nap_score_floor": config["localization_min_score"],
            "local_match_delta": 0.50,
            **{key: value for key, value in metrics.items() if key.startswith("local_")},
        }
    return result


def _epoch(model, optimizer, scaler, loader, config, device, schedule, *, ema=None, guard=None, loop_counts=None, epoch=None):
    model.train()
    losses = torch.zeros((), device=device)
    class_losses = torch.zeros_like(losses)
    offsets = torch.zeros_like(losses)
    staged = config.get("early_loss_weight") is not None
    stage_losses = {key: torch.zeros_like(losses) for key in (
        "early_loss", "early_classification_loss", "early_offset_loss", "final_loss",
    )} if staged else {}
    if config.get("dqs"):
        stage_losses.update({key: torch.zeros_like(losses) for key in DQS_LOSS_FIELDS})
    if config.get("hqr"):
        stage_losses.update({key: torch.zeros_like(losses) for key in HQR_LOSS_FIELDS})
    if config.get("prs"):
        stage_losses.update({key: torch.zeros_like(losses) for key in PRS_LOSS_FIELDS})
    if config.get("qp_lcu"):
        stage_losses.update({key: torch.zeros_like(losses) for key in QP_FIELDS})
    if config.get("qpr"):
        stage_losses.update({key: torch.zeros_like(losses) for key in QPR_FIELDS})
    order = hashlib.sha256() if staged or config.get("audit_training") else None
    image_order = hashlib.sha256() if order is not None and "train_crop_size" in config else None
    augmentation_order = hashlib.sha256() if config.get("photometric") else None
    augmented = 0
    valid_pixels = 0
    heads = overflow = images_seen = valid_slots = skipped = 0
    rates, gradient_norms = [], []
    norm_gradients = torch.zeros(4, 2, 2, device=device) if config.get("loop_norm") else None
    observed_depths, depth_stats = [], {}
    final_update_records = [] if config.get("independent_final_block") else None
    full_shb_records = [] if config.get("full_shb_train_only") else None
    qpc_records = [] if config.get("qpc") else None
    qpc_crops = [] if qpc_records is not None else None
    density_records = [] if config.get("density_regression") else None
    auxiliary_records = [] if progressive_recipe(config) else None
    recovery_records = [] if config.get("density_recovery") == RECOVERY or ABLATION in config or LOG_TRANSFER in config or MATRIX in config else None
    recovery_fields = RECOVERY_FIELDS + BACKGROUND_FIELDS if config.get("density_background") == BACKGROUND else RECOVERY_FIELDS
    if ABLATION in config or LOG_TRANSFER in config or MATRIX in config:
        recovery_fields += BACKGROUND_FIELDS + ("point_objective", "hqr_rank_loss", "qp_loss", "qpc_loss")
        if config.get(ABLATION) in ("BJ-LH", "BJ-LS"):
            recovery_fields += HYBRID_FIELDS
        if config.get(ABLATION) == "BJ-LS":
            recovery_fields += ("empty_alpha",)
    if config.get("density_mdc") == MDC64:
        recovery_fields += MDC_FIELDS
    elif config.get("density_mdc") == MDC64_GN:
        recovery_fields += BACKGROUND_FIELDS + GN_FIELDS
    separate_blocks = _unshared_density(config)
    block_records = [] if separate_blocks else None
    point_records = [] if separate_blocks and config["density_regression"] == "dual" else None
    if loop_counts is not None and len(loop_counts) != len(loader):
        raise ValueError("frozen depth schedule does not match optimizer batches")
    scale = scaler.get_scale()
    for batch, (images, target) in enumerate(loader):
        if guard is not None:
            guard.check("train_batch")
        if order is not None:
            crop_identity = target.pop("crop_identity")
            order.update(crop_identity.numpy().astype("<i8", copy=False).tobytes())
            if image_order is not None:
                image_order.update(crop_identity[:, 0].numpy().astype("<i8", copy=False).tobytes())
                valid_pixels += int(target.pop("valid_pixels").sum())
        if augmentation_order is not None:
            draws = target.pop("photometric_draw").numpy().astype("<i8", copy=False)
            augmentation_order.update(draws.tobytes())
            augmented += sum(map(photometric_enabled, draws))
        images_seen += len(images)
        heads += int(target["heads"].sum())
        overflow += int(target["overflow"].sum())
        valid_slots += int(target["valid"].sum()) * config["slots"]
        gpu_target = {key: value.to(device, non_blocking=True) for key, value in target.items()}
        diagnostics = {}
        rate = schedule.apply()
        depth = loop_counts[batch] if loop_counts is not None else None
        loss = train_step(model, optimizer, scaler, images.to(device, non_blocking=True),
                          gpu_target, config, device, diagnostics, require_finite=guard is not None, loop_count=depth,
                          epoch=epoch)
        if depth is not None:
            observed_depths.append(depth)
            keys = ("time_gate_delta_rms", "time_state_rms", "loop_norm_gradient_l2")
            keys += ("hqr_rank_loss",) if config.get("hqr") else ()
            if config.get("qp_lcu"):
                keys += ("qp_selected", "qp_total_final_loss")
            if depth not in depth_stats:
                depth_stats[depth] = {key: torch.zeros_like(diagnostics[key]) for key in keys} | {"loss": torch.zeros_like(loss)}
            totals = depth_stats[depth]
            for key in keys:
                totals[key] += diagnostics[key]
            totals["loss"] += loss
        next_scale = scaler.get_scale()
        updated = next_scale >= scale
        if updated:
            schedule.global_step += 1
            rates.append(rate)
            if final_update_records is not None:
                final_update_records.append(torch.stack([loss, *(diagnostics[key] for key in FINAL_UPDATE_FIELDS[1:])]))
            if full_shb_records is not None:
                full_shb_records.append(torch.stack([loss, *(diagnostics[key] for key in FULL_SHB_UPDATE_FIELDS[1:])]))
            if qpc_records is not None:
                qpc_records.append(torch.stack([diagnostics[key] for key in QPC_FIELDS]))
                qpc_crops.append(torch.stack((diagnostics["qpc_crop_numerator"], diagnostics["qpc_crop_denominator"]), dim=1))
            if density_records is not None:
                density_records.append(torch.stack([diagnostics[key] for key in DENSITY_FIELDS]))
            if auxiliary_records is not None:
                auxiliary_records.append(diagnostics["auxiliary_terms"])
            if recovery_records is not None:
                recovery_records.append(torch.stack([diagnostics[key] for key in recovery_fields]))
            if block_records is not None:
                block_records.append(diagnostics["density_block_grad_l2"])
            if point_records is not None:
                point_records.append(torch.stack([diagnostics[k] for k in UNSHARED_POINT_FIELDS]))
            if guard is not None:
                guard.record_update()
        else:
            skipped += 1
        if ema is not None:
            ema.update(updated=updated)
        if guard is not None:
            if not updated:
                raise ValueError("Stage 1 requires every optimizer update")
            ema.require_finite(check_live=True)
            guard.check()
        scale = next_scale
        losses += loss
        class_losses += diagnostics["classification_loss"]
        offsets += diagnostics["offset_loss"]
        for key in stage_losses:
            stage_losses[key] += diagnostics[key]
        gradient_norms.append(diagnostics["gradient_l2"])
        if norm_gradients is not None:
            norm_gradients += diagnostics["loop_norm_gradient_l2"]
    mean_loss = float(losses / len(loader))
    gradients = torch.stack(gradient_norms).cpu().numpy()
    finite = gradients[np.isfinite(gradients)]
    if not np.isfinite(mean_loss) or len(finite) + skipped < len(gradients):
        raise RuntimeError("training loss or observed gradient norm became non-finite")
    positive_slots = heads - overflow
    staged_metrics = {key: float(value / len(loader)) for key, value in stage_losses.items()}
    if order is not None:
        staged_metrics["crop_order_sha256"] = order.hexdigest()
        if not staged:
            staged_metrics["final_loss"] = mean_loss
    if image_order is not None:
        staged_metrics.update(image_order_sha256=image_order.hexdigest(), valid_crop_pixels=valid_pixels)
    if augmentation_order is not None:
        staged_metrics.update(photometric_draw_sha256=augmentation_order.hexdigest(), photometric_applied=augmented)
    if norm_gradients is not None:
        staged_metrics["loop_norm_gradient_l2_mean"] = (norm_gradients / len(loader)).tolist()
    if loop_counts is not None:
        histogram = {k: observed_depths.count(k) for k in DEPTHS}
        staged_metrics["continuous_time"] = {"depths": observed_depths, "sha256": json_digest(observed_depths),
            "histogram": histogram, "block_calls": sum(observed_depths),
            "per_depth": {k: {"active_anchor_times": [(i + 1) / 4 for i in active_anchors(k)],
                **{key: (value / histogram[k]).tolist() for key, value in totals.items()}}
                for k, totals in depth_stats.items()}}
    if final_update_records is not None:
        staged_metrics["independent_final_updates"] = torch.stack(final_update_records).cpu().tolist()
    if full_shb_records is not None:
        staged_metrics["full_shb_updates"] = torch.stack(full_shb_records).cpu().tolist()
    if qpc_records is not None:
        staged_metrics["qpc_updates"] = torch.stack(qpc_records).cpu().tolist()
        staged_metrics["qpc_crop_terms"] = [batch.tolist() for batch in torch.cat(qpc_crops).cpu().split(
            [len(batch) for batch in qpc_crops])]
    if density_records is not None:
        staged_metrics["density_updates"] = torch.stack(density_records).cpu().tolist()
    if auxiliary_records is not None:
        terms = torch.stack(auxiliary_records).cpu()
        if not torch.isfinite(terms).all() or not (terms[:, 0] == auxiliary_weight(epoch)).all():
            raise ValueError("invalid LC-040A objective trace")
        staged_metrics["auxiliary_updates"] = terms.tolist()
    if recovery_records is not None:
        staged_metrics["density_recovery_updates"] = torch.stack(recovery_records).cpu().tolist()
    if block_records is not None:
        staged_metrics["density_block_updates"] = torch.stack(block_records).cpu().tolist()
    if point_records is not None:
        staged_metrics["unshared_point_updates"] = torch.stack(point_records).cpu().tolist()
    return {
        "loss": mean_loss, "classification_loss": float(class_losses / len(loader)),
        "offset_loss": float(offsets / len(loader)), "crops": images_seen,
        "sampled_gt": heads, "overflow_gt": overflow, "overflow_rate": overflow / heads if heads else None,
        "positive_slots": positive_slots, "negative_slots": valid_slots - positive_slots,
        "gradient_l2_last_step": float(gradients[-1]) if np.isfinite(gradients[-1]) else None,
        "gradient_l2": {
            "mean": float(finite.mean()) if len(finite) else None,
            "std": float(finite.std()) if len(finite) else None,
            "min": float(finite.min()) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None,
            "samples": len(gradients), "nonfinite": len(gradients) - len(finite),
        },
        "global_step": schedule.global_step, "optimizer_updates": len(rates), "amp_skipped_updates": skipped,
        "learning_rate": rates[-1] if rates else None, "learning_rates": rates,
        **staged_metrics,
    }


def _phase(guard, name):
    return guard.phase(name) if guard is not None else nullcontext()


def fit(config, manifest, output, device, resume=False, stop_after=None, *, guard=None, expected=None,
        capture_lcsr=False, capture_qacs=False, capture_dqs=False, capture_lcpr=False, capture_hqr=False,
        capture_paired=False, capture_sha_development=False, capture_shb_ablation=False,
        capture_shb_factorial=False, loop_schedule=None, train_only=False, train_only_dataset="shanghaitech_b"):
    if capture_shb_factorial and (any((capture_lcsr, capture_qacs, capture_dqs, capture_lcpr, capture_hqr, capture_paired,
                                      capture_sha_development, capture_shb_ablation))
                                  or resume or stop_after is not None or not config.get("qp_lcu")
                                  or not config.get("loop_norm") or not config.get("depth_screen")
                                  or any(config.get(key) for key in ("qpr", "photometric", "scale_diversity"))
                                  or (config["variant"], bool(config.get("hqr"))) not in (
                                      ("shared_4", True), ("shifted_shared_4", False), ("shared_4", False))
                                  or (config["seed"], config["batch_size"], config["epochs"], config.get("ema_decay"),
                                      config.get("train_crop_size")) != (42, 2, 40, .99, 768)):
        raise ValueError("SHB factorial capture requires a fresh B, C or D recipe")
    if capture_shb_ablation and (any((capture_lcsr, capture_qacs, capture_dqs, capture_lcpr, capture_hqr, capture_paired,
                                     capture_sha_development)) or resume or stop_after is not None
                                 or not config.get("depth_screen")
                                 or (config["variant"], config["seed"], config["batch_size"], config["epochs"],
                                     config.get("ema_decay"), config.get("train_crop_size"))
                                 != ("shared_4", 42, 2, 40, .99, 768)):
        raise ValueError("SHB ablation capture requires the fresh frozen M0 recipe")
    if capture_sha_development and (any((capture_lcsr, capture_qacs, capture_dqs, capture_lcpr, capture_hqr, capture_paired))
                                    or resume or stop_after is not None or not config.get("depth_screen")
                                    or (config["seed"], config["batch_size"], config["epochs"], config.get("ema_decay"),
                                        config.get("train_crop_size")) != (43, 2, 40, .99, 768)):
        raise ValueError("SHA development capture requires the fresh frozen LC-014A recipe")
    if capture_paired and (any((capture_lcsr, capture_qacs, capture_dqs, capture_lcpr, capture_hqr))
                           or resume or stop_after is not None or not config.get("depth_screen")
                           or (config["seed"],config["batch_size"],config.get("ema_decay"),
                               config.get("train_crop_size")) != (43,8,.99,768)
                           or config["epochs"] not in (40,160)
                           or not (config.get("qpr") or config["variant"] == "shifted_unshared_4")):
        raise ValueError("paired capture requires the fresh LC-009G batch-8 recipe")
    config = DEFAULT_CONFIG | config
    if BJ_REPLICA in config and (not train_only or bjp_dataset(config) != train_only_dataset):
        raise ValueError("LC-052A requires a matching train-only dataset")
    if L3S in config:
        if not train_only or config[L3S] == "deploy" or config[L3S] != train_only_dataset or capacity_arm(config) != "L3S":
            raise ValueError("LC-051A requires the registered ShanghaiTech training split")
    elif L3 in config:
        if not train_only or config[L3] == "deploy" or config[L3] != train_only_dataset or capacity_arm(config) != "L3":
            raise ValueError("LC-050A requires the registered ShanghaiTech training split")
    elif FUSION in config:
        if not train_only or config[FUSION] != train_only_dataset or capacity_arm(config) != "BW":
            raise ValueError("LC-049A training role mismatch")
        if train_only_dataset == "nwpu_crowd":
            from scripts.gate_lc049a import require_pass
            require_pass(output, config)
    elif capacity_arm(config) and (not train_only or CAPACITY_DATA not in config or config[CAPACITY_DATA] != train_only_dataset):
        raise ValueError("LC-048A dataset or training role mismatch")
    if MATRIX in config and (not train_only or config[MATRIX] != train_only_dataset):
        raise ValueError("LC-047A dataset mismatch")
    if UJ_REPLICA in config and (not train_only or uj_dataset(config) != train_only_dataset):
        raise ValueError("LC-053A requires a matching train-only dataset")
    if UJ_PROGRESSIVE in config and (not train_only or uj_dataset(config) != train_only_dataset):
        raise ValueError("UJ-P requires its bound train-only dataset")
    if LOG_TRANSFER in config and (not train_only or transfer_dataset(config) != train_only_dataset):
        raise ValueError("LC-045A dataset does not match the train-only recipe")
    if progressive_aux(config) and (not train_only or train_only_dataset not in ("shanghaitech_a", "shanghaitech_b")):
        raise ValueError("LC-040A is restricted to ShanghaiTech train-only runs")
    full_sizes = {"shanghaitech_a": 299, "shanghaitech_b": 400, "nwpu_crowd": 3109}
    if train_only and train_only_dataset not in full_sizes:
        raise ValueError("unknown train-only dataset")
    full_size = full_sizes[train_only_dataset] if train_only else None
    batch_size, epochs = config["batch_size"], config["epochs"]
    density_mode = density_regression_mode(config)
    if (config.get("density_recovery") == RECOVERY or ABLATION in config) and (not train_only or train_only_dataset != "nwpu_crowd"):
        raise ValueError("LC-033A density recovery requires the frozen NWPU train-only run")
    if train_only and train_only_dataset == "nwpu_crowd" and density_mode is None:
        raise ValueError("NWPU train-only requires the registered density factorial recipes")
    if density_mode and not (train_only and (batch_size, epochs) == (8, 80)):
        raise ValueError("density regression requires an E80/batch-8 train-only recipe")
    full_train_recipe = (batch_size, epochs) == (2, 40) or (
        (train_only_dataset == "shanghaitech_a" or density_mode is not None) and (batch_size, epochs) == (8, 80)
    )
    if type(train_only) is not bool or train_only != full_shb_mode(config) or (train_only and (
        resume or stop_after is not None or expected is None or guard is None
        or expected.get("manifest_sha256") != file_sha(manifest)
        or any((capture_lcsr, capture_qacs, capture_dqs, capture_lcpr, capture_hqr, capture_paired,
                capture_sha_development, capture_shb_ablation, capture_shb_factorial))
        or not full_train_recipe
        or (config["seed"] != 42 and not (config.get("density_seed_replication") is True
            and config["seed"] in (43, 44) and density_mode == "dual"
            and (train_only_dataset in ("shanghaitech_a", "shanghaitech_b") or _lc057_nwpu_seed(config,train_only_dataset))))
        or (config.get("ema_decay"),
            config.get("train_crop_size"), config["patience"], config["fixed_training_horizon"])
           != (.99, 768, 0, True)
    )):
        raise ValueError("LC-021A requires a frozen fresh train-only run")
    if train_only and train_only_dataset == "shanghaitech_a" and (
        (config["variant"] not in ("shared_4", "shifted_unshared_4") and not _unshared_density(config))
        or (config["variant"] == "shared_4" and config.get("hqr") is not True and density_mode != "density")
    ):
        raise ValueError("SHA train-only requires frozen F4-B or U")
    if type(config.get("qpc", False)) is not bool or (config.get("qpc") and not (
        train_only and (train_only_dataset == "shanghaitech_a" or density_mode == "dual") and (batch_size, epochs) == (8, 80)
        and (config["variant"] == "shared_4" or (density_mode == "dual" and _unshared_density(config)))
        and config.get("hqr") is True
        and config.get("qp_lcu") is True and config.get("continuous_time") is True
        and not any(config.get(k) for k in ("qacs", "dqs", "prs", "qpr"))
    )):
        raise ValueError("QPC requires the registered E80/batch-8 F4-B train-only recipe")
    timed = continuous_time_mode(config)
    if timed != (loop_schedule is not None) or (timed and (
        resume or stop_after is not None or guard is None
        or any((capture_lcsr, capture_qacs, capture_dqs, capture_lcpr, capture_hqr, capture_paired,
                capture_sha_development, capture_shb_ablation, capture_shb_factorial))
        or len(loop_schedule) != (((full_size + batch_size - 1) // batch_size) * epochs if train_only else 7200)
        or any(type(k) is not int or k not in ((4,) if train_only else DEPTHS) for k in loop_schedule)
        or (not train_only and (config["seed"], batch_size, epochs, config.get("ema_decay"), config.get("train_crop_size"))
            != (42, 2, 40, .99, 768))
    )):
        raise ValueError("continuous time requires the frozen fresh LC-017A schedule")
    if independent_final_mode(config) and any(k != 4 for k in loop_schedule):
        raise ValueError("S3+U1 requires the fixed four-call optimizer schedule")
    if capture_lcsr and (not config.get("lcsr") or not config.get("depth_screen") or config.get("ema_decay") != .99
                         or config["epochs"] != LEDGER_EPOCH or resume or stop_after is not None):
        raise ValueError("LCSR capture requires the fresh fixed E40 EMA screen")
    if capture_qacs and (capture_lcsr or not config.get("qacs") or config.get("lcsr") or not config.get("depth_screen")
                         or config.get("ema_decay") != .99 or config["epochs"] != LEDGER_EPOCH
                         or resume or stop_after is not None):
        raise ValueError("QACS capture requires the fresh fixed E40 EMA screen")
    if capture_dqs and (capture_lcsr or capture_qacs or not config.get("dqs") or not config.get("depth_screen")
                        or config.get("ema_decay") != .99 or config["epochs"] != LEDGER_EPOCH
                        or resume or stop_after is not None):
        raise ValueError("DQS capture requires the fresh fixed E40 EMA screen")
    if capture_lcpr and (capture_lcsr or capture_qacs or capture_dqs or not config.get("lcpr")
                         or not config.get("depth_screen") or config.get("ema_decay") != .99
                         or config["epochs"] != LEDGER_EPOCH or resume or stop_after is not None):
        raise ValueError("LCPR capture requires the fresh fixed E40 EMA screen")
    if capture_hqr and (capture_lcsr or capture_qacs or capture_dqs or capture_lcpr or not config.get("hqr")
                       or not config.get("depth_screen") or config.get("ema_decay") != .99
                       or config["epochs"] != LEDGER_EPOCH or resume or stop_after is not None):
        raise ValueError("HQR capture requires the fresh fixed E40 EMA screen")
    nwpu = train_only and train_only_dataset == "nwpu_crowd"
    records = read_manifest(manifest, splits=None if nwpu else ("train", "val"), preserve_order=nwpu)
    train = [record for record in records if record.split == "train"]
    val = [record for record in records if record.split == "val"]
    if train_only and (len(train) != full_size or val or (nwpu and len(records) != len(train))
                       or any(r.dataset != train_only_dataset for r in train)):
        raise ValueError(f"train-only requires exactly {full_size} {train_only_dataset} records and no validation")
    if not train_only and (not train or not val or len({record.dataset for record in train + val}) != 1):
        raise ValueError("fit requires one dataset with nonempty train and validation splits")
    if capture_sha_development and (len(train), len(val), train[0].dataset) != (270, 30, "shanghaitech_a"):
        raise ValueError("SHA development capture requires the 270/30 development split")
    if not train_only and (capture_shb_ablation or capture_shb_factorial or timed) and (
        len(train), len(val), train[0].dataset
    ) != (360, 40, "shanghaitech_b"):
        raise ValueError("SHB native capture requires the 360/40 split")
    end_epoch = config["epochs"] if stop_after is None else stop_after
    if not 1 <= end_epoch <= config["epochs"]:
        raise ValueError("stop-after must be inside the training horizon")
    if output.exists() and not resume:
        raise ValueError(f"new run requires a new output directory: {output}")
    output.mkdir(parents=True, exist_ok=resume)
    staged = config["early_loss_weight"] is not None
    ema_enabled = config.get("ema_decay") is not None
    if guard is not None and not ema_enabled:
        raise ValueError("the Stage 1 resource guard requires parameter EMA")
    audited = staged or config["audit_training"] or ema_enabled
    with _phase(guard, "initialization"):
        spacings = training_spacings(train) if any(config.get(key) for key in ("dqs", "hqr", "qp_lcu")) else None
        qp_scenes = build_scenes(train, spacings, crop_bins=nwpu) if config.get("qp_lcu") else None
        seed_all(config["seed"])
        model = make_model(config, initialize=not resume)
        initial_sha = state_sha(model) if audited and not resume else None
        if expected is not None and "initial_sha256" in expected and initial_sha != expected["initial_sha256"]:
            raise ValueError("starting model differs from the frozen initialization")
        if capture_paired:
            backbone = state_sha(model,prefixes=("p2.","p3."))
            expected_backbone = (expected or {}).get("initial_backbone_sha256")
            if expected_backbone is not None and backbone != expected_backbone:
                raise ValueError("paired seed-43 backbone initialization differs")
            paired_initial = dict(backbone_sha256=backbone,state_sha256=initial_sha,
                                  rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                                  state_tensors=len(model.state_dict()),parameters=sum(p.numel() for p in model.parameters()))
        model.to(device)
        ema = ParameterEMA(model, config["ema_decay"]) if ema_enabled else None
    optimizer = optimizer_for(model, config)
    scaler = gpu_scaler(device, config["precision"])
    updates_per_epoch = (len(train) + config["batch_size"] - 1) // config["batch_size"]
    schedule = UpdateSchedule(optimizer, config, updates_per_epoch * config["epochs"])
    history, best_mae, best_epoch = [], float("inf"), 0
    run = provenance(config, device, manifest)
    run["data"]["training_images"], run["data"]["validation_images"] = len(train), len(val)
    run["weight_initialization"] = weight_provenance(config, config["pretrained"] and not resume)
    run["execution"] = "in_progress"
    run["updates_per_epoch"] = updates_per_epoch
    run["planned_updates"] = schedule.total_updates
    run["warmup_updates"] = schedule.warmup_updates
    if train_only:
        run.update(train_only=True, validation_sweeps=0, official_forwards=0,
                   checkpoint_policy=f"fixed E{epochs} EMA", resumable=False)
    last_path, best_path = output / "last.pt", output / "best.pt"
    data_sha = run["data"]["sha256"]
    checkpoint_index = []
    index_path = output / "checkpoint_index.json"
    if ema is not None or config.get("depth_screen"):
        boundaries = (expected["density_tertiles"] if train_only else
                      np.quantile([density(record) for record in train], (1 / 3, 2 / 3)).tolist())
    if ema is not None:
        run["ema"] = {"decay": ema.decay, "buffers": "live", "density_tertiles": boundaries}
        if not train_only:
            (output / "images").mkdir(exist_ok=resume)

    if resume:
        state = load_checkpoint(last_path, device)
        saved_config = DEFAULT_CONFIG | state["config"]
        compatible_fields = config.keys() if schedule.fixed else config.keys() - {"epochs"}
        compatible_fields = compatible_fields - {"lcsr", "qacs", "dqs", "lcpr", "hqr", "prs", "qp_lcu", "qpr", "photometric"}
        legacy_constant = "scheduler" not in state and not schedule.fixed
        if (
            any(saved_config.get(k) != config[k] for k in compatible_fields)
            or saved_config.get("photometric") != config.get("photometric")
            or saved_config.get("train_crop_size") != config.get("train_crop_size")
            or saved_config.get("loop_norm", False) != config.get("loop_norm", False)
            or saved_config.get("lcsr", False) != config.get("lcsr", False)
            or saved_config.get("qacs", False) != config.get("qacs", False)
            or saved_config.get("dqs", False) != config.get("dqs", False)
            or saved_config.get("lcpr", False) != config.get("lcpr", False)
            or saved_config.get("hqr", False) != config.get("hqr", False)
            or saved_config.get("prs", False) != config.get("prs", False)
            or saved_config.get("qp_lcu", False) != config.get("qp_lcu", False)
            or saved_config.get("qpr", False) != config.get("qpr", False)
            or saved_config.get("independent_final_block", False) != config.get("independent_final_block", False)
            or saved_config.get("full_shb_train_only", False) != config.get("full_shb_train_only", False)
            or saved_config.get("ema_decay") != config.get("ema_decay")
            or state["data_sha256"] != data_sha
            or (state["git_commit"] != run["git_commit"] and not legacy_constant)
        ):
            raise ValueError("resume requires matching commit, manifest and config for a fixed training horizon")
        history, best_mae, best_epoch = state["history"], state["best_mae"], state["best_epoch"]
        if end_epoch <= len(history):
            raise ValueError("resume must request an epoch beyond the last checkpoint")
        if ema is None and not best_path.is_file():
            raise ValueError("resume requires best.pt from the existing run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if legacy_constant:
            schedule.global_step = len(history) * updates_per_epoch
            if scaler.is_enabled():
                steps = [int(values["step"]) for values in optimizer.state.values() if "step" in values]
                schedule.global_step = max(steps, default=0)
        else:
            schedule.load_state_dict(state["scheduler"])
            if schedule.global_step != state["global_step"]:
                raise ValueError("checkpoint optimizer position and scheduler state differ")
        if ema is not None:
            if "ema" not in state:
                raise ValueError("EMA checkpoint is missing its shadow state")
            ema.load_state_dict(state["ema"], expected_step=schedule.global_step)
            checkpoint_index = json.loads(index_path.read_text(encoding="utf-8"))
            if (len(checkpoint_index) != len(history) or checkpoint_index[-1]["sha256"] != file_sha(last_path)):
                raise ValueError("EMA checkpoint provenance index differs")
        run["weight_initialization"] = state["weight_initialization"]
        if audited:
            initial_sha = state["initial_state_sha256"]
        run["resumed_from"] = {
            "epoch": len(history), "sha256": file_sha(last_path), "git_commit": state["git_commit"],
            "global_step": schedule.global_step,
        }

    if audited:
        run["initial_state_sha256"] = initial_sha
    if capture_paired:
        run["paired_initialization"] = paired_initial
    if timed:
        run["continuous_time_schedule_sha256"] = json_digest(list(loop_schedule))
    write_json(output / "run_manifest.json", run)
    def checkpoint_state():
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "scheduler": schedule.state_dict(), "global_step": schedule.global_step,
            "config": config, "data_sha256": data_sha, "history": history,
            "best_epoch": best_epoch, "best_mae": best_mae, "git_commit": run["git_commit"],
            "weight_initialization": run["weight_initialization"],
        }
        if audited:
            state["initial_state_sha256"] = initial_sha
        if ema is not None:
            state["ema"] = ema.state_dict()
        return state

    for epoch in range(len(history) + 1, end_epoch + 1):
        start = perf_counter()
        epoch_seed = config["seed"] + epoch
        seed_all(epoch_seed)
        loader = DataLoader(
            TrainingCrops(train, manifest.parent, config, epoch, spacings=spacings, qp_scenes=qp_scenes),
            batch_size=config["batch_size"],
            shuffle=True, num_workers=config["workers"], pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(epoch_seed),
            collate_fn=collate_crop_bins if nwpu and qp_scenes is not None else None,
        )
        if audited and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        candidate_ledger = None
        try:
            with _phase(guard, "training"):
                batch_depths = loop_schedule[(epoch - 1) * updates_per_epoch:epoch * updates_per_epoch] if timed else None
                scheduled = config.get(ABLATION) == "BJ-LS"
                epoch_options = {"epoch": epoch} if progressive_recipe(config) or scheduled else {}
                details = _epoch(model, optimizer, scaler, loader, config, device, schedule, ema=ema, guard=guard,
                                 loop_counts=batch_depths, **epoch_options)
            if timed and details["continuous_time"]["depths"] != list(batch_depths):
                raise ValueError("observed and frozen loop depths differ")
            if guard is not None and details["optimizer_updates"] != updates_per_epoch:
                raise ValueError("missing optimizer updates in Stage 1 epoch")
            if ema is not None and ema.step != schedule.global_step:
                raise ValueError("EMA update position diverged from the optimizer")
            if expected is not None:
                actual = details["crop_order_sha256"], json_digest(details["learning_rates"])
                if actual != expected["trajectory"][epoch - 1]:
                    write_json(output / "mismatched_epoch.json", {"epoch": epoch, "training": details})
                    raise ValueError(f"observed crop order or LR differs at epoch {epoch}")
                if "crop_exposure" in expected and any(
                    details[k] != value for k, value in expected["crop_exposure"][epoch - 1].items()
                ):
                    write_json(output / "mismatched_epoch.json", {"epoch": epoch, "training": details})
                    raise ValueError(f"observed crop exposure differs at epoch {epoch}")
            if (BJ_REPLICA in config or uj_dataset(config) or matrix_arm(config) in ("BJ-P", "UJ-P")) and epoch <= 40:
                mass = np.asarray(details["density_updates"])[:, DENSITY_FIELDS.index("density_final_predicted_mass")]
                current = [float(details["loss"]), float(mass.mean())]
                reference = expected["uj_prefix"][epoch-1]
                if not np.allclose(current, reference, rtol=.01, atol=1e-6):
                    write_json(output / "mismatched_epoch.json", {"epoch": epoch, "training": details})
                    arm = "BJ-P" if BJ_REPLICA in config else matrix_arm(config) or "UJ-P"
                    raise ValueError(f"{arm} E{epoch} prefix loss/mass mismatch {current} vs {reference}")
            if scheduled:
                alpha = empty_alpha(epoch)
                details["empty_alpha"] = alpha
                try:
                    if not all(row[-1] == np.float32(alpha) for row in details["density_recovery_updates"]):
                        raise ValueError("BJ-LS alpha mismatch")
                    if epoch <= 40:
                        reference = expected["bj_l_prefix"][epoch-1]
                        d = np.asarray(details["density_updates"])
                        mass = d[:, DENSITY_FIELDS.index("density_final_predicted_mass")]
                        current = [float(details["loss"]), float(np.average(mass, weights=[8]*388+[5]))]
                        if not np.allclose(current, reference, rtol=.01, atol=1e-6):
                            raise ValueError(f"BJ-LS E{epoch} prefix loss/mass mismatch {current} vs {reference}")
                except Exception:
                    write_json(output / "mismatched_epoch.json", {"epoch": epoch, "training": details})
                    raise
            details["train_seconds"] = perf_counter() - start
            if audited:
                details["mean_train_batch_ms"] = 1000 * details["train_seconds"] / len(loader)
                if device.type == "cuda":
                    details["peak_train_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    details["peak_train_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            stage_metrics = None
            validation_options = {}
            if "depth_readout_start_epoch" in config:
                validation_options["depth_diagnostic"] = epoch >= config["depth_readout_start_epoch"]
            if train_only:
                details["ema_step"] = ema.step
            elif ema is not None:
                with preserve_training_context(model, device):
                    readouts, image_rows = {}, []
                    for policy, weights in (("live", nullcontext()), ("ema", ema.use_shadow())):
                        with _phase(guard, f"validation_{policy}"), weights:
                            options = validation_options
                            if capture_due(capture_lcsr, epoch, policy):
                                candidate_ledger = LCSRLedger(output / "lcsr_e40_ema", val, run, ema.step)
                                ledger_key = "lcsr_ledger_index"
                                options = options | {"lcsr_ledger": candidate_ledger}
                            if capture_due(capture_qacs, epoch, policy):
                                candidate_ledger = QACSLedger(output / "qacs_e40_ema", val, run, ema.step)
                                ledger_key = "qacs_ledger_index"
                                options = options | {"qacs_ledger": candidate_ledger}
                            if config.get("dqs") and policy == "ema" and 36 <= epoch <= LEDGER_EPOCH:
                                options = options | {"dqs_metrics": True}
                            if capture_due(capture_dqs, epoch, policy):
                                candidate_ledger = DQSLedger(output / "dqs_e40_ema", val, run, ema.step)
                                ledger_key = "dqs_ledger_index"
                                options = options | {"dqs_ledger": candidate_ledger}
                            if capture_due(capture_lcpr, epoch, policy):
                                candidate_ledger = LCPRLedger(output / "lcpr_e40_ema", val, run, ema.step)
                                ledger_key = "lcpr_ledger_index"
                                options = options | {"lcpr_ledger": candidate_ledger}
                            if capture_due(capture_hqr, epoch, policy):
                                candidate_ledger = HQRLedger(output / "hqr_e40_ema", val, run, ema.step)
                                ledger_key = "hqr_ledger_index"
                                options = options | {"hqr_ledger": candidate_ledger}
                            if capture_paired and policy == "ema" and epoch in (40,end_epoch):
                                ledger_key = "paired_ledger_index"
                                directory = output / f"paired_e{epoch}_ema"
                                if config.get("qpr"):
                                    candidate_ledger = PairedHQRLedger(directory, val, run, ema.step,epoch=epoch)
                                    options = options | {"hqr_ledger": candidate_ledger}
                                else:
                                    candidate_ledger = PairedNativeLedger(directory, val, run, ema.step,epoch=epoch)
                                    options = options | {"paired_native_ledger": candidate_ledger}
                            if capture_sha_development and policy == "ema" and epoch == 40:
                                ledger_key = "sha_native_ledger_index"
                                candidate_ledger = SHADevelopmentLedger(output / "sha_e40_ema", val, run, ema.step)
                                options = options | {"sha_development_ledger": candidate_ledger}
                            if capture_shb_ablation and policy == "ema" and epoch == 40:
                                ledger_key = "m0_native_ledger_index"
                                candidate_ledger = SHBAblationLedger(output / "shb_e40_ema", val, run, ema.step)
                                options = options | {"shb_ablation_ledger": candidate_ledger}
                            if capture_shb_factorial and policy == "ema" and epoch == 40:
                                ledger_key = "factorial_native_ledger_index"
                                candidate_ledger = SHBFactorialLedger(output / "shb_e40_ema", val, run, ema.step)
                                options = options | {"shb_factorial_ledger": candidate_ledger}
                            metrics, rows = grouped_validation(
                                model, val, manifest.parent, config, device, staged=staged, boundaries=boundaries,
                                check=(lambda: guard.check("validation_image")) if guard is not None else (lambda: None),
                                **options)
                            if candidate_ledger is not None and policy == "ema":
                                details[ledger_key] = candidate_ledger.validate()
                            if model.channel_gate_deltas is not None:
                                details.setdefault("channel_gate_statistics", {})[policy] = model.channel_gate_statistics()
                            if config.get("loop_norm"):
                                details.setdefault("loop_norm_affine_l2", {})[policy] = model.loop_norm_statistics()
                        readouts[policy] = metrics
                        image_rows.extend({"policy": policy, **row} for row in rows)
                details["ema_validation"] = readouts["ema"]
                if config.get("depth_screen"):
                    details["depth_live_validation"] = readouts["live"]
                details["ema_step"] = ema.step
                stage_metrics = readouts["live"]
                image_path = output / "images" / f"{epoch:02d}.json"
                write_json(image_path, image_rows)
                details["image_metrics_sha256"] = file_sha(image_path)
            elif audited:
                if config.get("depth_screen"):
                    stage_metrics, rows = grouped_validation(
                        model, val, manifest.parent, config, device, staged=staged, boundaries=boundaries,
                        check=lambda: None, **validation_options)
                    details["depth_live_validation"] = stage_metrics
                else:
                    stage_metrics = evaluate_outputs(model, val, manifest.parent, config, device, staged=staged)
            if ema is None and model.channel_gate_deltas is not None:
                details["channel_gate_statistics"] = {"live": model.channel_gate_statistics()}
        except Exception as error:
            if guard is not None:
                partial = output / "interrupted.pt"
                checkpoint(partial, checkpoint_state() | {"interrupted_epoch": epoch})
                run.update(execution="stopped", reason=f"{type(error).__name__}: {error}",
                           completed_epochs=len(history), global_step=schedule.global_step,
                           interrupted_checkpoint={"path": str(partial), "sha256": file_sha(partial)})
                write_json(output / "run_manifest.json", run)
            raise
        details["epoch"] = epoch
        if train_only:
            improved = False
        elif stage_metrics is not None:
            if staged:
                details["early_validation"] = stage_metrics["early"]
            details["validation"] = stage_metrics["final"]
        else:
            gains = model.loop_gains()
            trace = LoopStatistics() if gains is not None else None
            details["validation"] = evaluate(model, val, manifest.parent, config, device, trace=trace)
            if trace is not None:
                details["loop_gains"] = gains.detach().tolist()
                details["validation_loop_statistics"] = trace.result()
        if L3S in config:
            norm = model.lateral8.weight.detach().float().norm()
            if not torch.isfinite(norm):
                raise ValueError("nonfinite lateral8 weight norm")
            details["lateral8_weight_norm"] = norm.item()
        details["epoch_seconds"] = perf_counter() - start
        history.append(details)
        if not train_only:
            mae = details["validation"]["count"]["mae"]
            improved = ema is None and mae < best_mae
            if improved:
                best_mae, best_epoch = mae, epoch
        state = checkpoint_state()
        if improved:
            checkpoint(best_path, state)
        with _phase(guard, "checkpoint"):
            checkpoint(last_path, state)
            if candidate_ledger is not None:
                candidate_ledger.seal(last_path, epoch, ema.step, details[ledger_key])
        if ema is not None:
            checkpoint_index.append({"epoch": epoch, "step": ema.step, "sha256": file_sha(last_path)})
            write_json(index_path, checkpoint_index)
        write_json(output / "history.json", history)
        print(json.dumps(details, allow_nan=False), flush=True)
        if config["patience"] and epoch - best_epoch >= config["patience"]:
            break

    run["completed_epochs"] = len(history)
    run["best_epoch"] = best_epoch
    run["global_step"] = schedule.global_step
    run["execution"] = "paused" if len(history) == end_epoch < config["epochs"] else "completed"
    snapshots = (best_path, last_path) if ema is None else (last_path,)
    run["checkpoints"] = {p.name: {"path": str(p.resolve()), "sha256": file_sha(p)} for p in snapshots}
    write_json(output / "run_manifest.json", run)
    return run

def _lc057_nwpu_seed(config, dataset):
    """Narrow #171 opt-in; historical NWPU and other training stay unchanged."""
    if dataset != "nwpu_crowd" or "lc057a_paired" not in config:
        return False
    from .lc057a import registered_nwpu
    return registered_nwpu(config)
