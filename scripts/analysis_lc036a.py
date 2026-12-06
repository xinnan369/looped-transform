"""Fixed high-count cohorts, archive bindings, and paired statistics for LC-036A."""

from pathlib import Path

import numpy as np

from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.eval_lc032a import GROUPS, aggregate
from scripts.eval_lc034a import controls as earlier_controls
from scripts.run_lc015b import read
from scripts.run_lc033a import read_csv


MDC = Path("reports/LC-035A")
PRIMARY = "BD-RC64"
ARM = "BD-RC64-GN"
COHORTS = ("all", "high", "low", *GROUPS)


def cohorts(rows):
    return {"all": rows, "high": [r for r in rows if r["original_gt"] > 500],
            "low": [r for r in rows if r["original_gt"] <= 500]} | {
        g: [r for r in rows if r["group"] == g] for g in GROUPS}


def controls(frozen, ids):
    archive = read(MDC / "evidence.json")
    assert archive["status"] == "READY_FOR_REVIEW"
    if "mdc_archive" in frozen:
        assert evidence_ref(MDC / "evidence.json") == frozen["mdc_archive"]
    path = "inference/per_image.csv"
    assert evidence_ref(MDC / path) == archive["files"][path]
    rows = read_csv(MDC / path)
    for r in rows:
        for key in ("original_gt", "cleaned_gt"):
            r[key] = int(r[key])
        for key in ("predicted", "game0", "game1", "game2", "game3"):
            r[key] = float(r[key])
    assert [(r["id"], r["original_gt"]) for r in rows] == ids
    return {PRIMARY: rows, **earlier_controls(frozen, ids)}


def measures(rows):
    groups = cohorts(rows)
    assert {g: len(items) for g, items in groups.items()} == dict(zip(COHORTS, (500, 90, 410, 35, 146, 229, 85, 5), strict=True))
    grouped = {}
    for group, items in groups.items():
        m = aggregate(items, len(rows))
        m["mass_ratio"] = m["pred_total"] / m["original_gt"] if m["original_gt"] else None
        grouped[group] = m
    assert grouped["high"]["original_gt"] == 137622
    for m in grouped.values():
        m["sse_share"] = m["sse"] / grouped["all"]["sse"]
    return grouped


def freeze_limits(models):
    all_metrics = {k: measures(rows) for k, rows in models.items()}
    m, r, b = (all_metrics[a] for a in (PRIMARY, "BD-R", "BJ"))
    expected = (
        (m["high"], "mae", 693.6532050290368), (m["high"], "rmse", 1676.4207058114812),
        (m["high"], "mass_ratio", .5568599482638394), (m["high"], "bias", -677.62022444),
        (m["501–5000"], "mae", 369.88137078373774), (m[">5000"], "mae", 6197.774387199121),
        (m["low"], "mae", 34.30287811972231), (m["0"], "zero_mean_pred", 27.953014652810833),
        (m["all"], "mae", 152.98593696339893), (m["all"], "rmse", 713.3645997477391),
        (r["high"], "mae", 459.3363208183148), (r["high"], "rmse", 1278.1891232647527),
        (r["high"], "mass_ratio", .82204812333), (r["low"], "mae", 38.997440266751475),
        (r["all"], "mae", 114.65843876603287), (r["all"], "rmse", 545.8713497857701),
        (b["high"], "mae", 429.91216255648965), (b["high"], "rmse", 1295.2905769765398),
        (b["high"], "mass_ratio", .7386000954724159), (b["low"], "mae", 37.19541034515339),
        (b["all"], "mae", 107.88442574319392),
    )
    for row, metric, registered in expected:
        assert np.isclose(row[metric], registered, atol=1e-8, rtol=1e-12), (metric, row[metric], registered)
    assert np.isclose(m["high"]["sse_share"], .994, atol=.0006, rtol=0)
    limits = {"high_mae": m["high"]["mae"], "high_rmse": m["high"]["rmse"],
              "mid_high_mae": m["501–5000"]["mae"], "extreme_mae": m[">5000"]["mae"],
              "high_mass_distance": abs(1 - m["high"]["mass_ratio"]), "low_mae": 1.05*m["low"]["mae"],
              "empty_mean": m["0"]["zero_mean_pred"], "mae": m["all"]["mae"], "rmse": m["all"]["rmse"],
              "e40_ratio": .60, "e80_ratio": .80}
    stronger = {"high_mae": r["high"]["mae"], "high_rmse": r["high"]["rmse"], "high_ratio_min": .80,
                "high_ratio_max": 1.20, "mae": r["all"]["mae"], "rmse": r["all"]["rmse"]}
    stretch = {"mae": b["all"]["mae"], "high_mae": b["high"]["mae"]}
    return limits, stronger, stretch, all_metrics


def bootstrap(models):
    grouped = {arm: cohorts(data) for arm, data in models.items()}
    output = []
    for cohort in COHORTS:
        rows = [grouped[arm][cohort] for arm in (ARM, PRIMARY, "BD-R", "BJ")]
        ids = [[(r["id"], r["original_gt"]) for r in selected] for selected in rows]
        assert all(x == ids[0] for x in ids) and ids[0]
        errors = np.array([[r["predicted"] - r["original_gt"] for r in selected] for selected in rows])
        n = errors.shape[1]
        idx = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
        draws = errors[:, idx]
        for name, value in (("MAE", abs(draws).mean(-1)), ("RMSE", (draws**2).mean(-1)**.5)):
            for i, reference in enumerate((PRIMARY, "BD-R", "BJ"), 1):
                samples = value[0] - value[i]
                low, high = np.quantile(samples[1:], [.025, .975])
                output.append({"contrast": f"{ARM} minus {reference}", "cohort": cohort, "metric": name, "n": n,
                               "draws": 2000, "seed": 2000, "delta": float(samples[0]),
                               "ci95_low": float(low), "ci95_high": float(high)})
    return output
