"""Evaluate count and pooled point nAP across fixed internal-val density groups."""

import numpy as np

from .accuracy_diagnosis import density, density_bin
from .calibration import DENSITY_GROUPS, count_match_metrics, rank_metrics, summarize_counts
from .data import load_rgb
from .inference import predict_image, predict_image_depth, predict_image_stages
from .metrics import NAP_THRESHOLDS, image_matches, pooled_point_nap


DQS_FUSED_METRIC = "local_nap_dqs_fused_v1"


class GainStatistics:
    """Pooled valid tile-cell moments for the actual and paired gain maps."""

    def __init__(self):
        self.cells = self.changed = 0
        self.minimum, self.maximum = 1.25, .75
        self.total = self.squares = self.cross = 0.

    def add(self, gain, width, height):
        actual = gain[:(height + 7) // 8, :(width + 7) // 8].astype(np.float64).ravel()
        if not len(actual) or not np.isfinite(actual).all() or actual.min() < .75 or actual.max() > 1.25:
            raise ValueError("invalid confidence refinement gain")
        # For a placebo map the inverse half-roll recovers the aligned values.
        # A circular shift has the same changed count and covariance as its inverse.
        values = actual - 1
        shifted = values.size // 2
        permuted = np.roll(values, shifted)
        self.cells += values.size
        self.changed += np.count_nonzero(values != permuted)
        self.minimum = min(self.minimum, float(actual.min()))
        self.maximum = max(self.maximum, float(actual.max()))
        self.total += float(values.sum())
        self.squares += float(np.einsum("i,i->", values, values))
        self.cross += float(np.einsum("i,i->", values, permuted))

    def result(self):
        if not self.cells:
            return None
        mean = self.total / self.cells
        variance = max(0., self.squares / self.cells - mean**2)
        # Repeated constant float32 values can leave a rounding residual in moments.
        correlation = ((self.cross / self.cells - mean**2) / variance
                       if self.minimum != self.maximum and variance > 0 else None)
        return {"min": self.minimum, "max": self.maximum, "mean": 1 + mean,
                "sd": float(np.sqrt(variance)) if self.minimum != self.maximum else 0.,
                "valid_tokens": int(self.cells), "changed_tokens": int(self.changed),
                "changed_fraction": float(self.changed / self.cells),
                "aligned_permuted_pearson": float(np.clip(correlation, -1, 1)) if correlation is not None else None}


def summarize(rows, ranked):
    if not rows:
        return {"images": 0}
    counts = summarize_counts(rows, "matches")
    scores, assignments = zip(*ranked)
    nap = pooled_point_nap(scores, assignments, counts["gt"])
    if not all(np.isfinite(value) for value in (counts["mae"], counts["rmse"], nap["nap"]) if value is not None):
        raise ValueError("nonfinite validation metrics")
    return {
        "images": counts["images"], "count": {key: counts[key] for key in ("mae", "rmse")},
        "expected_heads": counts["gt"], "predicted_heads_on_labeled": counts["predicted"],
        "signed_count_error": counts["predicted"] - counts["gt"], "nap_local_v1": nap,
        **{key: value for key, value in counts.items() if key.startswith("local_")},
    }


def grouped_validation(model, records, directory, config, device, *, staged, boundaries, check, depth_diagnostic=True,
                       lcsr_ledger=None, qacs_ledger=None, dqs_ledger=None, dqs_metrics=False, lcpr_ledger=None,
                       hqr_ledger=None, paired_native_ledger=None, sha_development_ledger=None,
                       shb_ablation_ledger=None, shb_factorial_ledger=None, loop_count=None):
    model.eval()
    stages = ("early", "final") if staged else ("final",)
    depth = config.get("depth_screen", False)
    if lcsr_ledger is not None and not (config.get("lcsr") and depth and depth_diagnostic):
        raise ValueError("an LCSR ledger requires all four depth readouts")
    if qacs_ledger is not None and not (config.get("qacs") and depth and depth_diagnostic and lcsr_ledger is None):
        raise ValueError("a QACS ledger requires four native readouts without LCSR")
    if dqs_ledger is not None or dqs_metrics:
        if not (config.get("dqs") and depth and not (lcsr_ledger or qacs_ledger)
                and (dqs_ledger is None or depth_diagnostic)):
            raise ValueError("DQS evidence requires a DQS depth readout")
    if lcpr_ledger is not None and not (config.get("lcpr") and depth and depth_diagnostic
                                        and not (lcsr_ledger or qacs_ledger or dqs_ledger or dqs_metrics)):
        raise ValueError("LCPR ledger requires the four-stage coordinate diagnostic")
    if hqr_ledger is not None and not (config.get("hqr") and depth and depth_diagnostic
                                       and not (lcsr_ledger or qacs_ledger or dqs_ledger or dqs_metrics or lcpr_ledger)):
        raise ValueError("HQR ledger requires the four-stage native-anchored coordinate diagnostic")
    ledger = lcsr_ledger or qacs_ledger or dqs_ledger or lcpr_ledger or hqr_ledger
    if paired_native_ledger is not None:
        if ledger is not None or not (depth and depth_diagnostic and config["variant"] == "shifted_unshared_4"):
            raise ValueError("paired native ledger requires the original Unshared four-stage readout")
        ledger = paired_native_ledger
    if sha_development_ledger is not None:
        if (ledger is not None or not (depth and depth_diagnostic)
                or config["variant"] not in ("shifted_shared_4", "shifted_unshared_4")):
            raise ValueError("SHA native capture requires the four-stage shifted readout")
        ledger = sha_development_ledger
    if shb_ablation_ledger is not None:
        if ledger is not None or not (depth and depth_diagnostic and config["variant"] == "shared_4"):
            raise ValueError("SHB M0 native capture requires the unshifted four-stage readout")
        ledger = shb_ablation_ledger
    if shb_factorial_ledger is not None:
        if (ledger is not None or not (depth and depth_diagnostic and config.get("qp_lcu") and config.get("loop_norm"))
                or config["variant"] not in ("shared_4", "shifted_shared_4") or config.get("qpr")):
            raise ValueError("SHB factorial native capture requires a frozen shared QP-LCU readout")
        ledger = shb_factorial_ledger
    fused_ranked = [] if dqs_metrics or dqs_ledger is not None else None
    if depth:
        options = {"loop_count": loop_count} if loop_count is not None else {}
        stages = tuple(model.depth_readout_stages(depth_diagnostic, **options).values())
    elif loop_count is not None:
        raise ValueError("explicit validation depth requires a depth screen")
    state_stats = {stage: [] for stage in stages}
    gain_stats = {group: GainStatistics() for group in ("all", *DENSITY_GROUPS)} if config.get("refinement") else {}
    rows, ranked = ({stage: [] for stage in stages} for _ in range(2))
    threshold = config["count_threshold"]
    for record in records:
        if record.split != "val":
            raise ValueError("grouped evaluation requires internal-validation images")
        check()
        group = density_bin(density(record), boundaries)
        with load_rgb(record, directory) as image:
            if depth:
                gains = [] if gain_stats else None
                capture = {}
                if ledger is not None:
                    capture = dict(export_identity=True, out_of_frame={})
                    if lcsr_ledger is not None:
                        capture.update(native_final=[], paired_final=[])
                    if lcpr_ledger is not None or hqr_ledger is not None:
                        capture["coordinate_pairs"] = {}
                if fused_ranked is not None:
                    capture["quality"] = True
                outputs, norms = predict_image_depth(model, image, config, device, diagnostic=depth_diagnostic,
                                                     refinement_gains=gains, **options, **capture)
                if ledger is not None:
                    ledger.append(record, group, outputs, capture.get("native_final"), capture["out_of_frame"],
                                  capture.get("coordinate_pairs", capture.get("paired_final")), config)
                if gains is not None:
                    for gain, tile in zip(gains, outputs["final"].tiles, strict=True):
                        left, top, right, bottom = tile["image_xyxy"]
                        for bucket in ("all", group):
                            gain_stats[bucket].add(gain, right - left, bottom - top)
            else:
                outputs = (predict_image_stages(model, image, config, device, require_finite=True) if staged else
                           {"final": predict_image(model, image, config, device, require_finite=True)})
        for index, (stage, predictions) in enumerate(outputs.items()):
            active = predictions.count_candidates()
            active = active[active[:, 2] > threshold]
            matches, = count_match_metrics(record.points, active, (threshold,))
            rows[stage].append({"image_id": record.image_id, "gt": len(record.points),
                                "density_group": group, "matches": matches})
            ranked[stage].append(rank_metrics(record.points, predictions))
            if stage == "final" and fused_ranked is not None:
                fused = predictions.fused_candidates()
                order, matches = image_matches(record.points, fused, NAP_THRESHOLDS)
                fused_ranked.append((fused[order, 2], matches >= 0))
            if depth:
                state_stats[stage].append(norms[:, index].mean(axis=0, dtype=np.float64))
    check()
    results = {stage: summarize(rows[stage], ranked[stage]) | {
        "nap_score_floor": config["localization_min_score"], "local_match_delta": 0.50,
    } for stage in stages}
    image_rows = []
    for stage in stages:
        results[stage]["density_groups"] = {}
        if depth:
            state, update = np.sqrt(np.mean(state_stats[stage], axis=0))
            results[stage]["state_update"] = {"state_rms": float(state), "update_rms": float(update),
                                              "relative_rms": float(update / state) if state else None,
                                              "nonfinite": 0}
        for group in DENSITY_GROUPS:
            index = [i for i, row in enumerate(rows[stage]) if row["density_group"] == group]
            results[stage]["density_groups"][group] = summarize(
                [rows[stage][i] for i in index], [ranked[stage][i] for i in index])
        image_rows.extend({key: val for key, val in row.items() if key != "matches"} | row["matches"] | {
            "stage": stage,
        } for row in rows[stage])
    if gain_stats:
        results["final"]["refinement_gain"] = {group: stats.result() for group, stats in gain_stats.items()}
    if fused_ranked is not None:
        for group in ("all", *DENSITY_GROUPS):
            indexes = [i for i, row in enumerate(rows["final"]) if group in ("all", row["density_group"])]
            if indexes:
                scores, matches = zip(*(fused_ranked[i] for i in indexes))
                gt = sum(rows["final"][i]["gt"] for i in indexes)
                summary = results["final"] if group == "all" else results["final"]["density_groups"][group]
                summary[DQS_FUSED_METRIC] = pooled_point_nap(scores, matches, gt)
    return results, image_rows
