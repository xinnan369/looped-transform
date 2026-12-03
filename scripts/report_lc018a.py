"""Render findings from verified LC-018A image-level ledgers."""

import numpy as np


def report(path, data, states, points, contrasts, run):
    arms = tuple(data)
    state = {(r["arm"], r["step"], r["metric"]): r for r in states if (r["mask"], r["group"]) == ("owned", "all")}
    scores = {(r["arm"], r["stage"], r["group"]): r for r in points}
    paired = {(r["comparison"], r["group"], r["metric"]): r for r in contrasts}
    metrics = ("mae", "rmse", "local_nap")
    lines = ["# LC-018A · Directional refinement", "",
        "**COMPLETE / READY_FOR_REVIEW**. F, A and U each traversed the same ordered 40 SHB internal validation images. "
        f"The run executed {run['model_images']} model-image traversals and {run['tiles']} tile forwards. "
        "The actual final readouts reproduced historical E40 counts and pooled AP. A also matched every saved final native coordinate, identity and ownership flag. "
        "The run used zero training updates and zero official images.", "",
        "## Within-model directional evolution", "",
        "| Arm | z0–z3 cosine to z4 | k1–k4 relative update vs previous | Images rising through z3 | Images declining k1–k4 |",
        "|---|---|---|---:|---:|"]
    directions = {}
    for arm in arms:
        cos = [state[arm, k, "cos_final"]["mean"] for k in range(4)]
        rms = [state[arm, k, "rel_previous"]["mean"] for k in range(1, 5)]
        n_rising = state[arm, 1, "cos_final"]["positive_cos_change_before_final_images"]
        n_decline = state[arm, 1, "rel_previous"]["decreasing_relative_update_images"]
        directions[arm] = {"cosine_mean_rises_through_z3": all(b > a for a, b in zip(cos, cos[1:])),
                           "relative_update_mean_declines_k1_to_k4": all(b < a for a, b in zip(rms, rms[1:])),
                           "rising_images": n_rising, "declining_images": n_decline}
        lines.append(f"| {arm} | {' / '.join(f'{v:.4f}' for v in cos)} | {' / '.join(f'{v:.4f}' for v in rms)} | "
                     f"{n_rising}/40 | {n_decline}/40 |")
    lines.extend(["", "The primary estimate pools owned-token dot products within each image and weights each image equally. "
        "Earlier cosines and relative update sizes describe each model's own states. The final self-cosine is excluded from the rising test. "
        "The CSVs include token-pooled sensitivity, all-valid tokens, normalized endpoint distance, consecutive and update cosines, residual energies and undefined-norm counts. "
        "These observations do not establish contraction. [Déjà View Figure 3](https://arxiv.org/html/2605.30215v1#S4.F3)", "",
        "## Native stage change and HQR head contribution", "",
        "| Arm | Readout | MAE | RMSE | Local nAP |",
        "|---|---|---:|---:|---:|"])
    for arm in arms:
        for stage in ("k1", "k2", "k3", "k4", "actual"):
            row = scores[arm, stage, "all"]
            lines.append(f"| {arm} | {stage} | " + " | ".join(f"{row[m]:.6f}" for m in metrics) + " |")
    lines.extend(["", "| Contrast | MAE Δ [95% CI] | RMSE Δ [95% CI] | Pooled nAP Δ [95% CI] |",
                  "|---|---:|---:|---:|"])
    for arm in arms:
        for step in ("k3-k2", "k4-k3", "k4-k2", "actual-k4"):
            comparison = f"{arm}:{step}"
            rows = [paired[comparison, "all", metric] for metric in metrics]
            lines.append(f"| {comparison} | " + " | ".join(f"{r['estimate']:+.5f} "
                f"[{r['q025']:+.5f}, {r['q975']:+.5f}]" for r in rows) + " |")
    lines.extend(["", "The k1–k4 readouts use the ordinary native point head. The actual output for F and A uses HQR offsets from the same traversal. "
        "Intermediate heads come from the four-call trajectory. Local nAP pools all in-frame score > 0.05 candidates. "
        "Counting uses owned candidates with score > 0.30. Paired intervals use 2,000 image resamples with seed 2000 and recompute pooled AP for every draw.", "",
        "## High-density errors", "",
        "| Arm | Actual MAE | Signed bias/image | FP | FN | Duplicate FP | Near localization FP | Background FP | Native k3→k4 new/lost owned detections |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm in arms:
        row = scores[arm, "actual", "high"]
        high = [item["changes"]["k3-k4"] for item in data[arm] if item["meta"]["density_group"] == "high"]
        births, deaths = (sum(item[key] for item in high) for key in ("new", "disappeared"))
        lines.append(f"| {arm} | {row['mae']:.3f} | {row['count_error']:+.3f} | {row['total_fp']} | {row['total_fn']} | "
                     f"{row['total_duplicate_fp']} | {row['total_near_localization_fp']} | {row['total_background_fp']} | {births}/{deaths} |")
    f, u = (scores[arm, "actual", "high"] for arm in ("F", "U"))
    high_delta = {k: f[f"total_{k}"] - u[f"total_{k}"] for k in (
        "fp", "fn", "duplicate_fp", "near_localization_fp", "background_fp")}
    raw_miss = round((f["fn_no_raw_strict_candidate"] - u["fn_no_raw_strict_candidate"]) * f["images"])
    lines.extend(["", f"On the 11 high-density validation images, F minus U has {high_delta['fp']:+d} FP and "
        f"{high_delta['fn']:+d} FN, including {raw_miss:+d} unmatched heads with no strict raw-pool candidate. "
        f"The FP difference comprises {high_delta['duplicate_fp']:+d} duplicates, {high_delta['near_localization_fp']:+d} "
        f"near-localization FP and {high_delta['background_fp']:+d} background FP under the definitions below. "
        "Because signed count bias combines FP and FN, lower count error alone does not identify better localization.",
        "", "Duplicate FP are unmatched owned predictions within a strict spacing-normalized distance of 0.50 from some GT. "
        "Near-localization FP have no strict 0.50 neighbor but have a strict 1.0 neighbor. Background FP have neither. "
        "Identity transitions use source tile, grid row, grid column and slot. Threshold and geometry categories can overlap. "
        "The archived correlation uses per-image AP as a proxy, and the high-density subset has 11 images from one trained seed.", "",
        "## Next hypothesis", "",
        "No new intervention is selected. Within-model alignment, changes from the ordinary decoder and changes from the HQR head measure different parts of the system. "
        "The single-seed diagnostic and the paired intervals do not identify which proposed architecture change would remedy the remaining errors.", "",
        "[State distributions](results/state_summary.csv) · [State contrasts](results/state_paired.csv) · "
        "[Per-image states](results/state_per_image.csv) · [Per-image paired deltas](results/state_deltas_per_image.csv) · "
        "[Point and density metrics](results/point_summary.csv) · "
        "[Paired metric intervals](results/point_paired.csv) · [Slot identity transitions](results/identity_transitions.csv) · "
        "[Late-update correlations](results/late_correlations.csv) · [F gate scales](results/f_scales_per_tile.csv) · "
        "[Freeze](freeze.json) · [Native ledger hashes](results/evidence.json)"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"directional": directions, "high_density_f_minus_u": high_delta, "hypothesis": "no new intervention"}
