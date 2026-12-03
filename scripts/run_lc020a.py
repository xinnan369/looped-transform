"""Freeze a dev-only count threshold and score each selected policy once offline."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from loopcrowd.benchmark import image_metrics
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import NAP_THRESHOLDS, image_matches, point_spacing, pooled_point_nap
from scripts.archive_lc014a import GROUPS, table
from scripts.archive_lc018a import geometry_hits
from scripts.lc008a2_metrics import bootstrap_ap
from scripts.lc020a_inputs import (ARMS, BASE, DIAG, DIAG_LABELS, PRIOR, Sources, array_digest,
                                  checked_pairing, csv_rows, index_rows, load_arm, read)
from scripts.prepare_lc014a import need
from scripts.run_lc016a_official import git


DEST = Path("reports/LC-020A")
FREEZE = DEST / "freeze.json"
GRID = np.arange(10, 61)
BASE_INDEX = 20
BASE_CUTOFF = .30
BOOT = 2000
SEED = 2000
POLICIES = ("original", "calibrated")
COUNT_METRICS = ("raw_mae", "raw_rmse", "cleaned_mae", "cleaned_rmse", "game0", "game1", "game2", "game3",
                 "raw_bias", "cleaned_bias", "tp", "fp", "fn", "duplicate_fp", "near_localization_fp", "background_fp")
PRIMARY = ("raw_mae", "raw_rmse", "local_nap")
COMPARISONS = {f"{arm}:calibrated-original": ((arm, "calibrated"), (arm, "original")) for arm in ARMS} | {
    f"{arm}:calibrated-U4:{policy}": ((arm, "calibrated"), ("U4", policy))
    for arm in ARMS[:2] for policy in POLICIES}


def owned_counts(scores, owned, grid):
    need(scores.dtype.kind == "f" and len(scores) == len(owned) and owned.dtype == np.bool_
         and np.isfinite(scores).all() and (scores > .05).all(), "invalid frozen raw-score pool")
    thresholds = np.asarray(grid, dtype=scores.dtype)
    need(np.isfinite(thresholds).all() and (thresholds >= .05).all(), "threshold below the archived floor")
    ordered = np.sort(scores[owned])
    return len(ordered) - np.searchsorted(ordered, thresholds, side="right")


def objective(errors):
    need(errors.ndim == 2 and errors.shape[1] == len(GRID) and len(errors) > 0, "invalid internal cutoff grid")
    mae = np.abs(errors).mean(axis=0)
    rmse = np.sqrt(np.square(errors).mean(axis=0))
    need(mae[BASE_INDEX] > 0 and rmse[BASE_INDEX] > 0, "zero baseline error, normalized objective undefined")
    return .5 * (mae / mae[BASE_INDEX] + rmse / rmse[BASE_INDEX]), mae, rmse


def winner(costs):
    return min(range(len(GRID)), key=lambda j: (costs[j], abs(GRID[j] - 30), GRID[j]))


def fit_internal(records):
    counts = np.stack([owned_counts(r.candidates[:, 2], r.owned, GRID / 100) for r in records])
    errors = counts - np.asarray([len(r.cleaned_gt) for r in records])[:, None]
    costs, mae, rmse = objective(errors)
    selection = winner(costs)
    frontier = ~np.any((mae[:, None] <= mae) & (rmse[:, None] <= rmse)
                      & ((mae[:, None] < mae) | (rmse[:, None] < rmse)), axis=0)
    lines = [{"tau": j / 100, "mae": a, "rmse": b, "objective": c, "pareto": bool(p), "selected": i == selection}
             for i, (j, a, b, c, p) in enumerate(zip(GRID, mae, rmse, costs, frontier, strict=True))]
    loo = []
    for i, r in enumerate(records):
        costs, _, _ = objective(np.delete(errors, i, axis=0))
        k = winner(costs)
        loo.append({"image_id": r.image_id, "tau": int(GRID[k]) / 100, "cleaned_error": int(errors[i, k]),
                    "baseline_error": int(errors[i, BASE_INDEX])})
    return lines[selection], lines, loo


def matches(row, cutoff):
    scores = row.candidates[:, 2]
    active = row.candidates[row.owned & (scores > np.asarray(cutoff, dtype=scores.dtype))]
    rank, matched = image_matches(row.cleaned_gt, active, (.50,))
    unmatched = matched[0] < 0
    fp = int(unmatched.sum())
    tp = len(active) - fp
    fn = len(row.cleaned_gt) - tp
    scale = point_spacing(row.cleaned_gt)
    within, _ = geometry_hits(row.cleaned_gt, active[rank, :2], scale, .50)
    near, _ = geometry_hits(row.cleaned_gt, active[rank, :2], scale, 1.)
    duplicate, nearby, background = (int(mask.sum()) for mask in
                                    (unmatched & within, unmatched & ~within & near, unmatched & ~near))
    clean = image_metrics(row.cleaned_gt, row.width, row.height, predictions=active[:, :2])
    raw = image_metrics(row.raw_gt, row.width, row.height, predictions=active[:, :2], allow_ungriddable_gt=True)
    ce, re = len(active) - len(row.cleaned_gt), len(active) - len(row.raw_gt)
    need(ce == fp - fn and re == ce - (len(row.raw_gt) - len(row.cleaned_gt)) and duplicate + nearby + background == fp,
         f"{row.image_id}: count identity or FP subtype identity changed")
    return {"image_id": row.image_id, "group": row.group, "tau": cutoff, "predicted": len(active),
        "raw_gt": len(row.raw_gt), "cleaned_gt": len(row.cleaned_gt), "raw_error": re, "cleaned_error": ce,
        "raw_abs": abs(re), "cleaned_abs": abs(ce), "raw_sq": re**2, "cleaned_sq": ce**2,
        "tp": tp, "fp": fp, "fn": fn, "duplicate_fp": duplicate, "near_localization_fp": nearby, "background_fp": background,
        **{f"game{i}": clean[f"game{i}"] for i in range(4)}, **{f"raw_game{i}": raw[f"game{i}"] for i in range(4)}}


def raw_rank(row):
    order, assigned = image_matches(row.cleaned_gt, row.candidates, NAP_THRESHOLDS)
    return SimpleNamespace(scores=row.candidates[order, 2], matched=assigned >= 0, gt=len(row.cleaned_gt))


def nap(ranks):
    return pooled_point_nap([r.scores for r in ranks], [r.matched for r in ranks], sum(r.gt for r in ranks))


def point_stats(rows, ranks):
    summary = {"images": len(rows), "local_nap": nap(ranks)["nap"]}
    for name in ("raw", "cleaned"):
        errors = np.asarray([r[f"{name}_error"] for r in rows], dtype=float)
        bias, variance = float(errors.mean()), float(errors.var())
        mse = float(np.square(errors).mean())
        need(abs(mse - (bias**2 + variance)) < 1e-9, "MSE decomposition failed")
        summary.update({f"{name}_mae": float(np.abs(errors).mean()), f"{name}_rmse": float(np.sqrt(mse)),
                        f"{name}_bias": bias, f"{name}_bias_squared": bias**2, f"{name}_variance": variance,
                        f"{name}_mse": mse, f"{name}_sse": int(np.square(errors).sum()),
                        f"{name}_overcount": int((errors > 0).sum()), f"{name}_undercount": int((errors < 0).sum()),
                        f"{name}_exact": int((errors == 0).sum())})
    for key in ("raw_gt", "cleaned_gt", "predicted", "tp", "fp", "fn", "duplicate_fp", "near_localization_fp", "background_fp"):
        summary[key] = sum(r[key] for r in rows)
    for key in (*(f"game{i}" for i in range(4)), *(f"raw_game{i}" for i in range(4))):
        fields = [r[key] for r in rows]
        summary[key] = float(np.mean(fields)) if all(x is not None for x in fields) else None
    return summary


def baseline_parity(arm, split, observed, ranks):
    if split == "internal":
        if arm in DIAG_LABELS:
            table_old = {r["image_id"]: r for r in csv_rows(DIAG / "results/points_per_image.csv")
                         if r["arm"] == DIAG_LABELS[arm] and r["stage"] == "actual"}
            summary = read(DIAG / "freeze.json")["models"][DIAG_LABELS[arm]]["internal_e40"]
            references = {"predicted": "predicted", "cleaned_error": "count_error", "tp": "tp", "fp": "fp", "fn": "fn",
                          **{f"game{k}": f"game{k}" for k in range(4)}}
        else:
            table_old = {r["image_id"]: r for r in index_rows(PRIOR / "results/internal/predictions.jsonl")}
            summary = read(PRIOR / "evaluation_freeze.json")["models"][arm]["internal_e40"]
            references = {"predicted": "predicted", "cleaned_error": "count_error", "tp": "local_tp", "fp": "local_fp", "fn": "local_fn"}
        for row in observed:
            need(all(row[k] == float(table_old[row["image_id"]][v]) for k, v in references.items()),
                 f"{arm} internal {row['image_id']}: baseline changed")
        aggregate = point_stats(observed, ranks)
        expected = (summary["count"]["mae"], summary["count"]["rmse"], summary["nap_local_v1"]["nap"])
        actual = tuple(aggregate[k] for k in ("cleaned_mae", "cleaned_rmse", "local_nap"))
    else:
        source = PRIOR / "results" / arm
        for stem, prefix in (("official", "raw_"), ("cleaned", "")):
            old = csv_rows(source / f"{stem}_per_image.csv")
            for row, ref in zip(observed, old, strict=True):
                gt = "raw_gt" if prefix else "cleaned_gt"
                need((row["image_id"], row["group"], row["predicted"], row[gt]) ==
                     (ref["image_id"], ref["density_group"], int(ref["predicted"]), int(ref["gt"])),
                     f"{arm} official {row['image_id']}: baseline counts changed")
                for k in range(4):
                    val = row[f"{prefix}game{k}"]
                    need((val is None and ref[f"game{k}"] == "") or
                         (val is not None and val == float(ref[f"game{k}"])), "historic GAME baseline changed")
        old = csv_rows(source / "recomputed_per_image.csv")
        for row, ref in zip(observed, old, strict=True):
            need(row["image_id"] == ref["image_id"] and all(row[k] == int(ref[f"local_{k}"]) for k in ("tp", "fp", "fn")),
                 f"{arm}: historical TP/FP/FN baseline changed")
        archived_fp = [r for r in csv_rows(PRIOR / "results/fp_per_image.csv") if r["arm"] == arm]
        for row, ref in zip(observed, archived_fp, strict=True):
            need(row["image_id"] == ref["image_id"] and all(row[k] == int(ref[k]) for k in
                 ("duplicate_fp", "near_localization_fp", "background_fp")), f"{arm}: historical FP subtype differs")
        summary = next(r for r in csv_rows(PRIOR / "results/official_metrics.csv") if (r["model"], r["group"]) == (arm, "all"))
        aggregate = point_stats(observed, ranks)
        keys = {"raw_mae": "official_mae", "raw_rmse": "official_rmse", "cleaned_mae": "cleaned_mae",
                "cleaned_rmse": "cleaned_rmse", "local_nap": "local_nap"}
        expected, actual = tuple(float(summary[v]) for v in keys.values()), tuple(aggregate[k] for k in keys)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    return aggregate


def baseline(data, split):
    examples, ranks, parity = {}, {}, {}
    for arm, rows in data.items():
        examples[arm, "original"] = [matches(r, BASE_CUTOFF) for r in rows]
        ranks[arm] = [raw_rank(r) for r in rows]
        parity[arm] = baseline_parity(arm, split, examples[arm, "original"], ranks[arm])
    return examples, ranks, parity


def checked_revision():
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not git("status", "--porcelain"), "execution requires a clean checkout")
    need(not git("diff", BASE, "--", str(PRIOR), str(DIAG), "reports/LC-012A/data_audit.json"),
         "reviewed result trees changed")
    return revision


def freeze():
    revision = checked_revision()
    need(not FREEZE.exists(), "cannot overwrite a threshold freeze")
    sources = Sources()
    data = {arm: load_arm(sources, arm, "internal") for arm in ARMS}
    checked_pairing(data)
    _, _, parity = baseline(data, "internal")
    choices, curves, loo = {}, [], []
    for arm, rows in data.items():
        choice, trace, folds = fit_internal(rows)
        choices[arm] = choice
        curves.extend({"arm": arm, **row} for row in trace)
        loo.extend({"arm": arm, **row} for row in folds)
    table(DEST / "internal_curve.csv", curves)
    table(DEST / "internal_loo.csv", loo)
    write_json(FREEZE, {"issue": 95, "reviewed_base": BASE, "implementation_commit": revision, "threshold_grid": (GRID / 100).tolist(),
        "strict": True, "raw_floor": .05, "original_tau": BASE_CUTOFF,
        "objective": "0.5*(internal cleaned MAE(tau)/MAE(.30)+RMSE(tau)/RMSE(.30))",
        "tie_rule": "minimum objective, then distance to .30 in integer cents, then smaller tau",
        "choices": choices, "development_ids": [r["id"] for r in sources.cohort("internal")],
        "official_ids": [r["id"] for r in sources.cohort("official")],
        "input_bindings": sources.references, "checkpoint_bindings": sources.models, "internal_baseline": parity,
        "internal_curve": evidence_ref(DEST / "internal_curve.csv"), "internal_loo": evidence_ref(DEST / "internal_loo.csv"),
        "selection_uses_official_metrics": False, "bootstrap": {"draws": BOOT, "seed": SEED},
        "downloads": 0, "gpu": False, "optimizer_updates": 0, "model_forwards": 0, "sha_official": "sealed"})
    print("Thresholds frozen using only the original 40 paired internal images", flush=True)
    print({arm: result["tau"] for arm, result in choices.items()}, flush=True)


def apply_frozen(data, original, ranks, choices, split):
    evidence = {}
    for arm, rows in data.items():
        before_digests = [array_digest(r.candidates, r.owned, r.ids, r.tiles) for r in rows]
        ap_before = nap(ranks[arm])
        cutoff = choices[arm]["tau"]
        need(cutoff in (GRID / 100), "frozen threshold is outside the registered grid")
        original[arm, "calibrated"] = ([matches(r, cutoff) for r in rows] if cutoff != BASE_CUTOFF
                                       else original[arm, "original"])
        after_digests = [array_digest(r.candidates, r.owned, r.ids, r.tiles) for r in rows]
        ap_after = nap(ranks[arm])
        need(ap_before == ap_after and before_digests == after_digests, "raw pool or AP input changed")
        evidence[arm] = {"split": split, "pool_floor": .05, "raw_score_dtype": rows[0].candidates.dtype.str,
            "policy_counts": [BASE_CUTOFF, cutoff], "raw_ap": ap_after, "exact_ap_match": True,
            "before_sha256": before_digests, "after_sha256": after_digests,
            "ordered_native_attachments": [{"id": r.image_id, **r.ref} for r in rows]}
    return original, evidence


def draws(records, samples, ap):
    count = {}
    for name in ("raw", "cleaned"):
        error = np.asarray([r[f"{name}_error"] for r in records])[samples]
        count.update({f"{name}_mae": np.abs(error).mean(axis=1), f"{name}_rmse": np.sqrt(np.square(error).mean(axis=1)),
                      f"{name}_bias": error.mean(axis=1)})
    for k in COUNT_METRICS:
        if k not in count:
            count[k] = np.asarray([r[k] for r in records])[samples].mean(axis=1)
    return count | {"local_nap": ap}


def bootstrap(rows, ranks):
    estimates = []
    for group in GROUPS:
        indices = [i for i, r in enumerate(rows[ARMS[0], "original"]) if group in ("all", r["group"])]
        count = len(indices)
        indices = np.asarray(indices)
        samples = np.vstack((np.arange(count), np.random.default_rng(SEED).integers(count, size=(BOOT, count))))
        scores = {}
        for arm in ARMS:
            ap = bootstrap_ap([ranks[arm][i] for i in indices], samples)[:, -1]
            for policy in POLICIES:
                selected = [rows[arm, policy][i] for i in indices]
                scores[arm, policy] = draws(selected, samples, ap)
        for contrast, (candidate, reference) in COMPARISONS.items():
            actual, old = scores[candidate], scores[reference]
            for key in (*COUNT_METRICS, "local_nap"):
                delta = actual[key] - old[key]
                lower, upper = np.quantile(delta[1:], (.025, .975))
                estimates.append({"contrast": contrast, "group": group, "metric": key, "images": count,
                                  "estimate": float(delta[0]), "q025": float(lower), "q975": float(upper),
                                  "draws": BOOT, "seed": SEED})
        print(f"{group}: paired official bootstrap complete", flush=True)
    return estimates


def summarize(rows, ranks):
    result, groups = [], {}
    n = len(rows[ARMS[0], "original"])
    for (arm, policy), bucket in rows.items():
        for group in GROUPS:
            selected = [i for i, r in enumerate(bucket) if group in ("all", r["group"])]
            summary = point_stats([bucket[i] for i in selected], [ranks[arm][i] for i in selected])
            item = {"arm": arm, "policy": policy, "group": group, "tau": bucket[0]["tau"], **summary,
                    **{f"{k}_contribution_to_global_mse": summary[f"{k}_sse"] / n for k in ("raw", "cleaned")}}
            groups[arm, policy, group] = item
            result.append(item)
    return result, groups


def tails(rows):
    tail_rows, summaries, against_u = [], [], []
    for (arm, policy), items in rows.items():
        u = rows["U4", policy]
        for group in GROUPS:
            included = [(a, b) for a, b in zip(items, u, strict=True) if group in ("all", a["group"])]
            for mode in ("raw", "cleaned"):
                largest = sorted(included, key=lambda pair: (-pair[0][f"{mode}_abs"], pair[0]["image_id"]))
                total = sum(a[f"{mode}_sq"] for a, _ in included)
                for n in (5, 10):
                    subtotal = sum(a[f"{mode}_sq"] for a, _ in largest[:n])
                    summaries.append({"arm": arm, "policy": policy, "group": group, "gt_policy": mode, "top": n,
                        "images": min(n, len(largest)), "squared_error": subtotal, "group_squared_error": total,
                        "share": subtotal / total if total else None})
                tail_rows.extend({"arm": arm, "policy": policy, "group": group, "gt_policy": mode, "rank": i,
                    "image_id": a["image_id"], "signed_error": a[f"{mode}_error"], "absolute_error": a[f"{mode}_abs"],
                    "squared_error": a[f"{mode}_sq"]} for i, (a, _) in enumerate(largest[:10], 1))
                if arm != "U4":
                    diff = sorted(included, key=lambda p: (-(p[0][f"{mode}_sq"] - p[1][f"{mode}_sq"]), p[0]["image_id"]))
                    against_u.extend({"arm": arm, "policy": policy, "group": group, "gt_policy": mode, "rank": i,
                        "image_id": a["image_id"], "s3_or_f4_sq_error": a[f"{mode}_sq"], "u4_sq_error": b[f"{mode}_sq"],
                        "delta_sq_error": a[f"{mode}_sq"] - b[f"{mode}_sq"]}
                        for i, (a, b) in enumerate(diff, 1))
    return tail_rows, summaries, against_u


def archive_tables(target, rows, ranks, split):
    table(target / f"{split}_per_image.csv", [{"arm": arm, "policy": policy, **row} for (arm, policy), values in rows.items()
                                            for row in values])
    summary, groups = summarize(rows, ranks)
    table(target / f"{split}_summary.csv", summary)
    tail, shares, delta = tails(rows)
    table(target / f"{split}_tail_images.csv", tail)
    table(target / f"{split}_tail_shares.csv", shares)
    table(target / f"{split}_paired_error_contributions.csv", delta)
    table(target / f"{split}_threshold_changes.csv", [{"arm": arm, "group": group, "metric": key,
        "original": groups[arm, "original", group][key], "calibrated": groups[arm, "calibrated", group][key],
        "delta": groups[arm, "calibrated", group][key] - groups[arm, "original", group][key]}
        for arm in ARMS for group in GROUPS for key in ("predicted", "tp", "fp", "fn",
            "duplicate_fp", "near_localization_fp", "background_fp")])
    return groups, shares


def execute(output):
    revision = checked_revision()
    frozen = read(FREEZE)
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], revision)
    sources = Sources()
    need(sources.references == frozen["input_bindings"] and sources.models == frozen["checkpoint_bindings"]
         and evidence_ref(DEST / "internal_curve.csv") == frozen["internal_curve"]
         and evidence_ref(DEST / "internal_loo.csv") == frozen["internal_loo"], "frozen prediction inputs or curves changed")
    output.mkdir()
    write_json(output / "execution.json", {"commit": revision, "freeze": evidence_ref(FREEZE), "official_policies": {
        arm: [BASE_CUTOFF, frozen["choices"][arm]["tau"]] for arm in ARMS}, "model_forwards": 0, "optimizer_updates": 0,
        "gpu": False, "downloads": 0, "images": {"internal": 40, "official": 316}})
    final, tail_shares, all_ap = {}, {}, {}
    for split in ("internal", "official"):
        data = {arm: load_arm(sources, arm, split) for arm in ARMS}
        checked_pairing(data)
        need([r.image_id for r in data[ARMS[0]]] == frozen[f"{'development' if split == 'internal' else 'official'}_ids"],
             "committed image IDs changed after the freeze")
        original, ranks, checks = baseline(data, split)
        write_json(output / f"{split}_baseline_parity.json", checks)
        rows, ap_evidence = apply_frozen(data, original, ranks, frozen["choices"], split)
        all_ap[split] = ap_evidence
        final[split], tail_shares[split] = archive_tables(output, rows, ranks, split)
        if split == "official":
            intervals = bootstrap(rows, ranks)
            table(output / "official_paired_bootstrap.csv", intervals)
    write_json(output / "raw_ap_invariance.json", all_ap)
    from scripts.report_lc020a import report
    decision = report(DEST / "results.md", frozen, final, tail_shares, intervals)
    write_json(output / "decision.json", decision)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "execute"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.phase == "freeze":
        freeze()
    else:
        execute(args.output)
