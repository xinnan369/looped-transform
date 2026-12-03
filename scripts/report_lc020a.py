"""Summarize the prespecified calibration comparisons and MSE components."""

from collections import Counter
import csv

import numpy as np

from scripts.lc020a_inputs import ARMS


PRIMARY = ("raw_mae", "raw_rmse", "local_nap")


def pct(n):
    return f"{100 * n:.1f}%" if n is not None else "undefined"


def report(path, frozen, all_groups, shares, intervals):
    internal, official = all_groups["internal"], all_groups["official"]
    whole = {(a, p): official[a, p, "all"] for a in ARMS for p in ("original", "calibrated")}
    calibrated_u = whole["U4", "calibrated"]
    boot = {(r["contrast"], r["group"], r["metric"]): r for r in intervals}
    gains, wins = {}, {}
    for arm in ARMS:
        original, calibrated = (whole[arm, p] for p in ("original", "calibrated"))
        gains[arm] = all(calibrated[k] < original[k] for k in PRIMARY[:2])
        if arm != "U4":
            wins[arm] = (all(calibrated[k] < calibrated_u[k] for k in PRIMARY[:2])
                         and calibrated["local_nap"] > calibrated_u["local_nap"])
    lines = ["# LC-020A · Frozen-prediction count calibration", "",
        "**COMPLETE / READY_FOR_REVIEW**. The same internal-only search selected one threshold per arm. "
        "Each selected threshold was applied once offline on the same 316 official ledgers. All raw localization scores, candidate "
        "coordinates, identities, ownership, order and the strict 0.05 floor were preserved. Local nAP is identical before and "
        "after within every arm. The task used zero model forwards and optimizer updates.", "",
        "## Internal calibration", "",
        "| Arm | Selected τ | Objective | Cleaned MAE at .30 → selected | Cleaned RMSE at .30 → selected | LOO τ frequencies | LOO MAE / RMSE |",
        "|---|---:|---:|---:|---:|---|---:|"]
    with (path.parent / "internal_loo.csv").open() as stream:
        folds = list(csv.DictReader(stream))
    for arm in ARMS:
        original, calibrated = (internal[arm, p, "all"] for p in ("original", "calibrated"))
        history = [r for r in folds if r["arm"] == arm]
        frequencies = ", ".join(f"{float(k):.2f} × {v}" for k, v in sorted(Counter(r["tau"] for r in history).items(), key=lambda kv: float(kv[0])))
        error = np.asarray([int(r["cleaned_error"]) for r in history])
        choice = frozen["choices"][arm]
        lines.append(f"| {arm} | {choice['tau']:.2f} | {choice['objective']:.6f} | "
                     f"{original['cleaned_mae']:.3f} → {calibrated['cleaned_mae']:.3f} | "
                     f"{original['cleaned_rmse']:.3f} → {calibrated['cleaned_rmse']:.3f} | "
                     f"{frequencies} | {np.abs(error).mean():.3f} / {np.sqrt((error**2).mean()):.3f} |")
    lines.extend(["", "Each LOO fold fits on 39 internal images with fold-specific baseline normalization and scores the excluded image. "
        "These folds are descriptive and do not select the official thresholds. Internal original counts incorporate the 11 audited "
        "out-of-bounds annotation records. The threshold objective uses the cleaned internal labels.", "",
        "## Official comparison", "",
        "| Arm | Count policy | τ | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    keys = ("raw_mae", "raw_rmse", "cleaned_mae", "cleaned_rmse", "game0", "game1", "game2", "game3", "local_nap")
    for (arm, policy), r in whole.items():
        lines.append(f"| {arm} | {policy} | {r['tau']:.2f} | " + " | ".join(f"{r[k]:.6f}" for k in keys) + " |")
    both = ", ".join(arm for arm, gain in gains.items() if gain) or "none"
    beating = ", ".join(arm for arm, win in wins.items() if win) or "none"
    lines.extend(["", f"Arms improving both original-label count errors after calibration: **{both}**. "
                  f"Calibrated arms beating calibrated U4 on all three point estimates: **{beating}**.",
                  "", "| Prespecified contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |",
                  "|---|---:|---:|---:|"])
    comparisons = list(dict.fromkeys(r["contrast"] for r in intervals))
    for contrast in comparisons:
        vals = [boot[contrast, "all", metric] for metric in PRIMARY]
        lines.append(f"| {contrast} | " + " | ".join(f"{r['estimate']:+.6f} [{r['q025']:+.6f}, {r['q975']:+.6f}]" for r in vals) + " |")
    lines.extend(["", "Intervals resample paired image IDs 2,000 times with seed 2000, with fixed thresholds and pooled AP recomputed "
        "for each draw. They condition on the selected thresholds and one training seed. Original-label spatial GAME(1–3) "
        "are unavailable on images with out-of-bounds GT. The cleaned GAME values in the table use the audited labels.", "",
        "## Error decomposition and tails", "",
        "| Arm | Count policy | Global bias² | Global residual variance | High bias | High variance | High contribution to global MSE | High top-10 squared-error share | High TP / FP / FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    top = {(r["arm"], r["policy"]): r["share"] for r in shares["official"]
           if (r["group"], r["gt_policy"], r["top"]) == ("high", "raw", 10)}
    for (arm, policy), r in whole.items():
        high = official[arm, policy, "high"]
        lines.append(f"| {arm} | {policy} | {r['raw_bias_squared']:.3f} | {r['raw_variance']:.3f} | "
                     f"{high['raw_bias']:+.3f} | {high['raw_variance']:.3f} | "
                     f"{high['raw_contribution_to_global_mse']:.3f} | {pct(top[arm, policy])} | "
                     f"{high['tp']} / {high['fp']} / {high['fn']} |")
    lines.extend(["", "| Arm | High ΔTP | High ΔFP | High ΔFN | High Δduplicate FP | High Δnear-localization FP | High Δbackground FP |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        old, new = (official[arm, p, "high"] for p in ("original", "calibrated"))
        lines.append(f"| {arm} | " + " | ".join(f"{new[k]-old[k]:+d}" for k in
            ("tp", "fp", "fn", "duplicate_fp", "near_localization_fp", "background_fp")) + " |")
    lines.append("")
    for arm in ARMS:
        a, b = (whole[arm, p] for p in ("original", "calibrated"))
        old, new = (official[arm, p, "high"] for p in ("original", "calibrated"))
        lines.append(f"- {arm} changes global MSE by {b['raw_mse']-a['raw_mse']:+.3f}, comprising "
            f"{b['raw_bias_squared']-a['raw_bias_squared']:+.3f} from squared bias and "
            f"{b['raw_variance']-a['raw_variance']:+.3f} from population error variance. "
            f"The high-density contribution changes by {new['raw_contribution_to_global_mse']-old['raw_contribution_to_global_mse']:+.3f}.")
    lines.extend(["", "MSE equals squared signed bias plus population error variance. The group contribution divides the group's sum of "
        "squared errors by 316. A threshold can remove TP and FP together, and lower mean bias or FP can coexist with an unchanged or "
        "larger error variance. Local AP uses the frozen raw pool, so it stays fixed while owned counts can change. The files rank "
        "large squared-error contributions descriptively with no image exclusion.", "",
        "## Interpretation", "",
        "A scalar count policy can change counting behavior independently of the localization ranking. The remaining high-density "
        "errors are descriptive and do not distinguish a feature, geometric or ranking mechanism. A separate count head remains "
        "a possible later hypothesis if scalar calibration leaves material counting error, but this analysis supplies no evidence "
        "that an added head would outperform calibrated U4. The benchmark was previously exposed and this is a one-seed screening result.", "",
        "[Frozen thresholds](freeze.json) · [Internal curves](internal_curve.csv) · [LOO](internal_loo.csv) · "
        "[Official summary](results/official_summary.csv) · [Per-image counts](results/official_per_image.csv) · "
        "[FP changes](results/official_threshold_changes.csv) · [Tail contributions](results/official_paired_error_contributions.csv) · "
        "[AP byte-parity evidence](results/raw_ap_invariance.json) · [Paired bootstrap](results/official_paired_bootstrap.csv)"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"both_count_metrics_improve": gains, "joint_wins_vs_calibrated_u4": wins,
            "thresholds": {arm: frozen["choices"][arm]["tau"] for arm in ARMS}, "raw_ap_unchanged": True}
