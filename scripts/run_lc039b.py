"""Run one provenance-checked CPU-only scalar analysis for Issue 135."""
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from scripts.lc039b_inputs import (ARMS, BASE, COMMITS, DEST, DOMAINS, GAMES, ROOT, bind, csv,
                                   domain, fingerprint, git, require)
from scripts.lc039b_stats import compare, geometry, groups, seed_rows, sign_groups, summary

METRICS = ["mae", "rmse", "bias", "nae", *GAMES]


def save_json(name, data):
    (DEST / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def verify_metrics(frame, key, row, mask):
    gt = frame.original_gt.to_numpy()[mask]
    require(len(gt) == int(row.get("n", row.get("images"))), "archived stratum size mismatch")
    if len(gt):
        scores = summary(frame[key].to_numpy()[mask], gt)
        for k in GAMES:
            col = f"{k}_{key[1:]}" if key.startswith("p") else f"{key}_{k}"
            scores[k] = frame[col].to_numpy()[mask].mean()
        for k in METRICS:
            if k in row:
                np.testing.assert_allclose(scores[k], row[k], atol=1e-8, rtol=0, equal_nan=True)


def validate(ds, f):
    masks = {group: mask for kind, group, mask in groups(ds, f) if kind in ("all", "count", "historical")}
    for row in csv("039", "metrics").query("dataset == @ds").to_dict("records"):
        verify_metrics(f, f"p{row['size']}", row, masks["all"])
    if ds == "NWPU":
        require(masks[">5000"].sum() == 5 and masks["0"].sum() == 35 and (f.original_gt > 500).sum() == 90,
                "NWPU count strata differ")
        for code, path in (("032", "val_metrics"), ("033", "validation")):
            for row in csv(code, path).to_dict("records"):
                verify_metrics(f, row["arm"], row, masks[row["group"]])
    else:
        for row in csv("030", f"{ds}/results/metrics").rename(columns=str.lower).to_dict("records"):
            verify_metrics(f, row["arm"], row, masks[row["group"]])
        seeds = csv("038", "seed_metrics").query("dataset == @ds")
        for row in seeds.to_dict("records"):
            verify_metrics(f, f"{row['arm']}{row['seed']}", row, masks[row["group"]])
        lookup = seeds.set_index(["seed", "group", "arm"])
        for row in csv("038", "paired_seed_deltas").query("dataset == @ds").itertuples():
            pair = lookup.loc[(row.seed, row.group, "BJ"), row.metric] - lookup.loc[(row.seed, row.group, "UJ"), row.metric]
            np.testing.assert_allclose(pair, row.BJ_minus_UJ, atol=1e-9, rtol=0)
        if ds == "SHB":
            require([masks[k].sum() for k in ("low", "mid", "high")] == [110, 99, 107], "SHB group mismatch")
    for row in csv("039", "strata").query("dataset == @ds").to_dict("records"):
        if row["stratum"] == "padding":
            mask = dict((k, v) for _, k, v in padding_groups(f, row["size"]))[row["group"]]
        elif row["stratum"] == "sensitivity":
            mask = f.original_gt.to_numpy() <= 5000
        else:
            mask = masks[row["group"]]
        for prefix, arm in (("baseline_", "p512"), ("larger_", f"p{row['size']}")):
            verify_metrics(f, arm, {"n": row["n"], **{k: row[prefix+k] for k in METRICS}}, mask)


def padding_groups(f, size):
    small, large = f.padding_512.to_numpy() > 0, f[f"padding_{size}"].to_numpy() > 0
    return [("padding", "neither", ~small & ~large), ("padding", "larger only", ~small & large),
            ("padding", "both", small & large)]


def recovery():
    epochs = csv("032", "training/epochs")
    trajectory = csv("033", "mass_trajectory")
    updates = csv("033", "training/recovery_updates")
    require(len(epochs) == 320 and len(updates) == 31120 and not updates.duplicated(["epoch", "batch"]).any(),
            "training context incomplete")
    np.testing.assert_allclose(trajectory.total_prediction/trajectory.total_target, trajectory.mass_ratio)
    selected = epochs[epochs.epoch.isin([10, 20, 40, 60, 80])].copy()
    selected["mass_ratio"] = selected.density_final_predicted_mass / selected.density_final_target_mass
    joined = selected[selected.arm == "BD"].merge(trajectory[trajectory.arm == "BD"], on="epoch", validate="1:1")
    np.testing.assert_allclose(joined.mass_ratio_x, joined.mass_ratio_y, atol=.005)
    return {"trajectory": trajectory.to_dict("records"),
            "batch_mean_ratios": selected[["arm", "epoch", "mass_ratio"]].to_dict("records"),
            "recovery_median_final_near_zero": float(updates.final_near_zero_fraction.median())}


def verify_inputs():
    bindings = bind()
    archived = ROOT / "LC-039A"
    binding = json.loads((archived / "binding.json").read_text())
    scope = json.loads((archived / "scope.json").read_text())
    old = json.loads((archived / "freeze.json").read_text())
    require(binding["freeze"] == fingerprint((archived / "freeze.json").read_bytes())
            and old["base"] == COMMITS["038"] and old["origin"] == COMMITS["037"], "freeze mismatch")
    git("merge-base", "--is-ancestor", binding["revision"], BASE)
    data = csv("039", "per_image")
    resources = csv("039", "resources")
    require(len(data) == scope["images"] == 2994 and len(resources) == 9
            and data.tiles.sum() == scope["real_tiles"] == 52797, "evaluation scope differs")
    for row in resources.to_dict("records"):
        cell = data[(data.dataset == row["dataset"]) & (data["size"] == row["size"])]
        require(len(cell) == row["images"] and row["state_before"] == row["state_after"]
                and all(cell[k].sum() == row[k] for k in ("tiles", "pixels", "valid_pixels")), "resource mismatch")
    frames, cuts = {}, {}
    for ds in DOMAINS:
        frames[ds], cuts[ds] = domain(ds, data)
        validate(ds, frames[ds])
        print(ds, "matched", len(frames[ds]), "IDs", flush=True)
    save_json("freeze.json", {"base": BASE, "review": 6312157093, "sources": bindings,
        "analysis_revision": git("rev-parse", "HEAD"), "area_thresholds_mp": cuts,
        "missing_spacing": {ds: int(f.spacing_px.isna().sum()) for ds, f in frames.items()},
        "bootstrap": {"seed": 2000, "draws": 2000}, "budget_seconds": 1800,
        "protocol": fingerprint((DEST / "protocol.md").read_bytes()), "recovery": recovery()})
    return frames


def analyze(frames):
    comparisons, intervals, correlations, iterations, seeds, images = [], [], [], [], [], []
    for ds, f in frames.items():
        f["overlap"] = 128
        f["iteration_correction"] = f.p512 - f.mid
        f["iteration_delta_absolute"] = abs(f.p512-f.original_gt)-abs(f.mid-f.original_gt)
        f["mid_error"] = f.mid - f.original_gt
        f["final_error"] = f.p512 - f.original_gt
        for size in (512, 768, 1024):
            extra = list(sign_groups(f.final_error.to_numpy()))
            if size != 512:
                extra.extend(padding_groups(f, size))
                correlations.extend(geometry(ds, f, size))
            comparisons.extend(compare(ds, f, f"{size}-512", "p512", f"p{size}", intervals, extra))
        iterations.extend(compare(ds, f, "K4-K2", "mid", "p512", intervals, sign_groups(f.mid_error.to_numpy())))
        for first, last in (("BD", "BJ"), ("UD", "UJ"), ("UD", "BD"), ("UJ", "BJ"), ("UD", "BJ"), ("BD", "UJ")):
            comparisons.extend(compare(ds, f, f"{last}-{first}", first, last, intervals))
        if ds == "NWPU":
            comparisons.extend(compare(ds, f, "BD-R-BJ", "BJ", "BD-R", intervals))
            comparisons.extend(compare(ds, f, "BD-R-BD", "BD", "BD-R", intervals))
        else:
            seeds.extend(seed_rows(ds, f))
            for seed in (43, 44):
                comparisons.extend(compare(ds, f, f"BJ{seed}-UJ{seed}", f"UJ{seed}", f"BJ{seed}", intervals))
            for arm in ("BJ", "UJ"):
                for seed in (42, 43, 44):
                    f[f"{arm}{seed}_error"] = f[f"{arm}{seed}"] - f.original_gt
        images.append(f.assign(dataset=ds).reset_index())
    for name, records in (("error_contributions", comparisons), ("geometry_associations", correlations),
                          ("iteration_diagnostics", iterations), ("seed_bias", seeds), ("paired_bootstrap", intervals)):
        pd.DataFrame(records).to_csv(DEST / f"{name}.csv", index=False)
    pd.concat(images, ignore_index=True).to_csv(DEST / "diagnostic_per_image.csv", index=False)


if __name__ == "__main__":
    start, cpu = time.monotonic(), time.process_time()
    resource.setrlimit(resource.RLIMIT_CPU, (1800, 1800))
    analyze(verify_inputs())
    save_json("resources.json", {"wall_seconds": time.monotonic()-start, "cpu_seconds": time.process_time()-cpu,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "gpu_allocations": 0, "model_forwards": 0, "training_updates": 0, "downloads": 0, "hidden_test_accesses": 0})
