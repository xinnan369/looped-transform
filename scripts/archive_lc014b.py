"""Archive scaled runs and compare E40 ledgers with fixed historical A/B controls."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from loopcrowd.benchmark import aggregate
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import NAP_THRESHOLDS, image_matches
from scripts.archive_lc014a import GROUPS, METRICS, collect_arm, read, save_gzip, table
from scripts.lc008a2_metrics import bootstrap_ap
from scripts.prepare_lc014a import need


ORDER = ("S", "U", "A", "B")
CONTRASTS = {"S-U": (1, -1, 0, 0), "S-A": (1, 0, -1, 0), "U-B": (0, 1, 0, -1),
             "(S-A)-(U-B)": (1, -1, -1, 1)}
HISTORY = Path("reports/LC-014A/results")


def historic_source(arm):
    root = HISTORY / arm
    evidence = read(HISTORY / "evidence.json")["files"]
    with (root / "e40_per_image.csv").open(newline="") as stream:
        imgs = list(csv.DictReader(stream))
    with (root / "epoch_metrics.csv").open(newline="") as stream:
        epochs = list(csv.DictReader(stream))
    native = root / "native_e40"
    index = native / "images.jsonl"
    items = [json.loads(line) for line in index.read_text().splitlines()]
    for path in (root / "e40_per_image.csv", root / "epoch_metrics.csv", index, native / "progress.json"):
        need(evidence_ref(path) == evidence[path.relative_to(HISTORY).as_posix()], f"historical source changed: {path}")
    need(len(imgs) == len(items) == 30 and len(epochs) == 40, f"{arm}: historical cohort incomplete")
    ranks, rows = [], []
    integer_fields = ("gt", "predicted", "invalid_gt", "count_bias", "local_tp", "local_fp", "local_fn")
    for item, row in zip(items, imgs, strict=True):
        path = native / item["path"]
        need(item["image_id"] == row["image_id"] and item["density_group"] == row["density_group"]
             and evidence_ref(path) == evidence[path.relative_to(HISTORY).as_posix()]
             == {k: item[k] for k in ("sha256", "bytes")}, f"{path}: native digest or ID differs")
        with np.load(path, allow_pickle=False) as raw:
            points, candidates, owned = (raw[key] for key in ("points", "final_xy_score", "final_owned"))
            order, matches = image_matches(points, candidates, NAP_THRESHOLDS)
            need(len(points) == int(row["gt"]) and int((owned & (candidates[:, 2] > .30)).sum()) == int(row["predicted"]),
                 f"{path}: historical count parity failed")
        ranks.append(SimpleNamespace(scores=candidates[order, 2], matched=matches >= 0, gt=len(points)))
        rows.append(row | {k: int(row[k]) for k in integer_fields} | {f"game{i}": float(row[f"game{i}"]) for i in range(4)})
    return epochs, rows, ranks


def compare(data, output):
    result, differences = [], []
    for group in GROUPS:
        identity = None
        arm_draws = []
        for arm in ORDER:
            epochs, rows, ranks = data[arm]
            indices = [i for i, row in enumerate(rows) if group in ("all", row["density_group"])]
            bucket = [rows[i] for i in indices]
            keys = [(row["image_id"], row["density_group"], row["gt"]) for row in bucket]
            if identity is None:
                identity = keys
            need(keys == identity and len(keys) > 0, "paired A/B/S/U cohort differs")
            n = len(keys)
            samples = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
            error = np.asarray([r["count_bias"] for r in bucket])[samples]
            ap = bootstrap_ap([ranks[i] for i in indices], samples)[:, -1]
            draws = np.column_stack((np.abs(error).mean(axis=1), np.sqrt((error**2).mean(axis=1)),
                *[np.asarray([r[f"game{i}"] for r in bucket])[samples].mean(axis=1) for i in range(4)], ap))
            if group == "all":
                np.testing.assert_allclose(draws[0, [0, 1, -1]],
                    [float(epochs[-1][key]) for key in ("mae", "rmse", "local_nap")], rtol=0, atol=1e-12)
            arm_draws.append(draws)
            result.append({"arm": arm, "source": "current" if arm in "SU" else "historical", "group": group,
                           **aggregate(bucket), "local_nap": float(ap[0]), "count_bias": float(error[0].mean()),
                           **{key: sum(r[key] for r in bucket) for key in ("local_tp", "local_fp", "local_fn")}})
        for label, coefficients in CONTRASTS.items():
            values = np.einsum("a,abm->bm", coefficients, np.asarray(arm_draws))
            limits = np.quantile(values[1:], (.025, .975), axis=0)
            for i, key in enumerate(METRICS):
                differences.append({"group": group, "images": n, "contrast": label, "metric": key,
                                    "estimate": float(values[0, i]), "q025": float(limits[0, i]),
                                    "q975": float(limits[1, i]), "draws": 2000, "seed": 2000})
    table(output / "e40_metrics.csv", result)
    table(output / "paired_bootstrap.csv", differences)
    table(output / "e36_40_means.csv", [{"arm": arm, "source": "current" if arm in "SU" else "historical",
        **{key: np.mean([float(row[key]) for row in data[arm][0][-5:]]) for key in ("mae", "rmse", "local_nap")}}
        for arm in ORDER])
    ends = {row["arm"]: row for row in result if row["group"] == "all"}
    s, u, a = (ends[arm] for arm in ("S", "U", "A"))
    checks = {"S_improves_on_A": s["mae"] < a["mae"] and s["rmse"] < a["rmse"] and s["local_nap"] >= a["local_nap"],
              "S_beats_U": s["mae"] < u["mae"] and s["rmse"] < u["rmse"] and s["local_nap"] > u["local_nap"]}
    return {"point_estimates": ends, "checks": checks, "gate": "PASS" if all(checks.values()) else "FAIL / STOP"}


def archive(run, output, freeze_path):
    frozen = read(freeze_path)
    output.mkdir(parents=True, exist_ok=False)
    save_gzip(run / "training.log", output / "training.log.gz")
    for name in ("started_at.txt", "ended_at.txt", "exit.status"):
        copyfile(run / name, output / name)
    results = run / "results"
    for name in ("binding.json", "progress.json"):
        if (results / name).is_file():
            copyfile(results / name, output / name)
    if (results / "binding.json").is_file():
        binding = read(results / "binding.json")
        need(binding["freeze_sha256"] == file_sha(freeze_path) and binding["downloads"] == 0,
             "execution evidence differs from frozen protocol")
    adapted = frozen | {"arm": frozen["plans"], "augmentation": [{} for _ in frozen["exposure"]]}
    arms, exposure = {}, []
    for arm in ("S", "U"):
        case = results / arm
        if not case.is_dir():
            continue
        arms[arm] = collect_arm(case, output / arm, arm, adapted)
        if arms[arm] is None:
            continue
        for observed, expected in zip(read(case / "history.json"), frozen["exposure"], strict=True):
            need(all(observed[key] == expected[key] for key in ("scale_draw_sha256", "scale_exposure")),
                 f"{arm}: scaled exposure differs")
            exposure.extend({"arm": arm, "epoch": observed["epoch"], "native_side": side, "group": group,
                             "scale_draw_sha256": observed["scale_draw_sha256"], **values}
                            for side, groups in observed["scale_exposure"].items() for group, values in groups.items())
    if exposure:
        table(output / "scale_exposure.csv", exposure)
    complete = list(arms) == ["S", "U"] and all(arms.values()) and (run / "exit.status").read_text().strip() == "0"
    decision = compare(arms | {arm: historic_source(arm) for arm in "AB"}, output) if complete else {}
    progress = read(results / "progress.json") if (results / "progress.json").is_file() else {}
    start = datetime.fromisoformat((run / "started_at.txt").read_text().strip())
    end = datetime.fromisoformat((run / "ended_at.txt").read_text().strip())
    write_json(output / "evidence.json", {
        "status": "COMPLETE / READY_FOR_REVIEW" if complete else "PARTIAL / STOP", "decision": decision,
        "calendar_seconds": (end - start).total_seconds(), "timing": progress, "local_run": str(run),
        "files": {p.relative_to(output).as_posix(): evidence_ref(p) for p in output.rglob("*") if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=Path("reports/LC-014B/freeze.json"))
    args = parser.parse_args()
    archive(args.run, args.output, args.freeze)
