"""Bind only offline scalar records and approved point lists to reviewed Git objects."""
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path("reports")
DEST = ROOT / "LC-039B"
BASE = "ae94b14d9dcd63dbb4dc1045fa0268369c7b16b9"
COMMITS = {
    "039": BASE, "038": "d01e513dc8b8095192139418129b75ddd82deeba",
    "037": "ef1f66767d648ce8a893f826cb3efc9489c1e102",
    "030": "cc769b97e7a8b818fb9275050b5b6ce563a5160b",
    "032": "f5d647af56851831ba472b56c3163ed125604a5d",
    "033": "3f29bd189c8d28e1ce2aeebdf23f08837761a8a4",
}
DOMAINS = {"SHA": 182, "SHB": 316, "NWPU": 500}
ARMS = ("BD", "UD", "BJ", "UJ")
BANDS = ("0", "1–100", "101–500", "501–5000", ">5000")
GAMES = [f"game{i}" for i in range(4)]
KEYS = ["width", "height", "original_gt", "cleaned_gt"]
SOURCES = {
    "039": ["per_image.csv", "metrics.csv", "strata.csv", "scope.json", "binding.json", "freeze.json", "resources.csv"],
    "038": ["SHA/per_image.csv", "SHB/per_image.csv", "seed_metrics.csv", "paired_seed_deltas.csv"],
    "037": [f"inference/{ds}.csv" for ds in DOMAINS],
    "030": [f"{ds}/results/{name}.csv" for ds in ("SHA", "SHB") for name in ("per_image", "metrics")],
    "032": [f"inference/{a}/val/per_image.csv" for a in ARMS] + ["training/epochs.csv", "assets.json", "val_metrics.csv"],
    "033": ["mass_trajectory.csv", "training/recovery_updates.csv", "inference/per_image.csv", "validation.csv", "protocol.md"],
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def fingerprint(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def bind():
    git("merge-base", "--is-ancestor", BASE, "HEAD")
    records = {}
    for code, names in SOURCES.items():
        revision = COMMITS[code]
        git("merge-base", "--is-ancestor", revision, BASE)
        paths = [str(ROOT / f"LC-{code}A" / name) for name in names]
        if code == "037":
            paths.extend(["reports/LC-022A/sha_train299.jsonl", "reports/LC-021A/shb_train400.jsonl"])
        listing = git("ls-tree", "-r", revision, "--", *paths)
        blobs = {line.split("\t")[1]: line.split()[2] for line in listing.splitlines()}
        for p in paths:
            raw = Path(p).read_bytes()
            blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            require(blob == blobs[p], f"source bytes differ at {revision} {p}")
            records[p] = {"commit": revision, "blob": blob, **fingerprint(raw)}
    return records


def csv(code, name):
    return pd.read_csv(ROOT / f"LC-{code}A" / f"{name}.csv", dtype={"id": str}, float_precision="round_trip")


def align(base, data, columns=KEYS):
    require(base.index.is_unique and data.index.is_unique and set(base.index) == set(data.index), "duplicate or missing ID")
    data = data.loc[base.index]
    require(np.array_equal(base[columns].values, data[columns].values), "GT or geometry mismatch")
    return data


def spacing(points):
    if len(points) < 2:
        return np.nan
    return float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))


def point_spacing(ds, base):
    result = {}
    if ds == "NWPU":
        asset = json.loads((ROOT / "LC-032A/assets.json").read_text())
        archive = Path(asset["root"]) / "jsons.zip"
        if not archive.is_file():
            return np.full(len(base), np.nan)
        with ZipFile(archive) as source:
            for row in asset["records"]["val"]:
                key = row["id"]
                require(key in base.index and key not in result, "invalid public validation identifier")
                raw = source.read(key + ".json")
                require(fingerprint(raw) == row["annotation"], "public validation annotation digest mismatch")
                points = np.asarray(json.loads(raw)["points"], float).reshape(-1, 2)
                r = base.loc[key]
                require(len(points) == r.original_gt and np.isfinite(points).all(), "annotation count mismatch")
                clean = points[((points >= 0) & (points < [r.width, r.height])).all(1)]
                require(len(clean) == r.cleaned_gt, "cleaned count mismatch")
                result[key] = spacing(clean)
    else:
        path = ROOT / ("LC-022A/sha_train299.jsonl" if ds == "SHA" else "LC-021A/shb_train400.jsonl")
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["split"] == "test":
                key = row["image_id"]
                require(key not in result and len(row["points"]) == base.loc[key, "cleaned_gt"], "manifest mismatch")
                result[key] = spacing(row["points"])
    require(set(result) == set(base.index), "spacing coverage mismatch")
    return [result[i] for i in base.index]


def verify_counts(values):
    require(np.isfinite(values).all() and (values >= 0).all(), "nonfinite or negative prediction")


def domain(ds, native):
    data = native[native.dataset == ds]
    base = data[data["size"] == 512].set_index("id").sort_index()
    require(len(base) == DOMAINS[ds] and base.index.is_unique, "baseline size mismatch")
    frame = base[KEYS + ["density_group", "group"]].copy()
    verify_counts(frame[KEYS].to_numpy())
    gt = frame.original_gt.to_numpy()
    require(np.array_equal(np.array(BANDS)[np.searchsorted([0, 100, 500, 5000], gt)], frame.group), "count bands")
    frame["area_mp"] = frame.width * frame.height / 1e6
    frame["heads_mp"] = gt / frame.area_mp
    frame["spacing_px"] = point_spacing(ds, frame)
    cut = np.quantile(frame.area_mp, [1/3, 2/3])
    frame["area_band"] = np.array(["small", "middle", "large"])[np.searchsorted(cut, frame.area_mp, side="left")]
    for size in (512, 768, 1024):
        rows = align(base, data[data["size"] == size].set_index("id"))
        require((rows.pixels == rows.tiles * size**2).all() and (rows.valid_pixels <= rows.pixels).all()
                and (rows.valid_pixels >= rows.width * rows.height).all(), "invalid pixel accounting")
        np.testing.assert_allclose(rows.padding, 1 - rows.valid_pixels / rows.pixels, atol=1e-14)
        require(np.array_equal(rows.archived, base.predicted), "archived 512 differs")
        frame[f"p{size}"] = rows.predicted
        for key in ["tiles", "pixels", "valid_pixels", "padding", *GAMES]:
            frame[f"{key}_{size}"] = rows[key]
        frame[f"redundancy_{size}"] = rows.valid_pixels / (frame.width * frame.height) - 1
    old = align(base, csv("037", f"inference/{ds}").set_index("id"), KEYS + ["tiles"])
    for key in ("archived_final", "final_predicted"):
        require(np.array_equal(old[key], base.predicted), "fixed K4 replay differs")
    frame["mid"] = old.mid_predicted
    for k in GAMES:
        frame[f"mid_{k}"] = old[f"mid_{k}"]
    if ds != "NWPU":
        factorial = csv("030", f"{ds}/results/per_image").rename(columns={"image_id": "id", "official_gt": "original_gt", "gt": "cleaned_gt"})
        seeds = csv("038", f"{ds}/per_image").rename(columns={"image_id": "id"})
        require(len(factorial) == 4 * len(base) and len(seeds) == 6 * len(base), "factorial or seed rows differ")
        for arm in ("BJ", "UJ"):
            for seed in (42, 43, 44):
                rows = align(base, seeds[(seeds.seed == seed) & (seeds.arm == arm)].set_index("id"), KEYS + ["tiles"])
                frame[f"{arm}{seed}"] = rows.predicted
                for k in GAMES:
                    frame[f"{arm}{seed}_{k}"] = rows[k]
    for arm in ARMS:
        if ds == "NWPU":
            rows = csv("032", f"inference/{arm}/val/per_image")
        else:
            rows = factorial[factorial.arm == arm]
        matched = align(base, rows.set_index("id"), KEYS + ["tiles"])
        frame[arm] = matched.predicted
        if ds != "NWPU":
            require(np.array_equal(matched.group, frame.density_group), "historical density groups differ")
            if arm in ("BJ", "UJ"):
                require(np.array_equal(frame[arm], frame[f"{arm}42"]), "seed42 factorial mismatch")
        for k in GAMES:
            frame[f"{arm}_{k}"] = matched[k]
    require(np.array_equal(frame.BJ, base.predicted), "seed42 512 mismatch")
    if ds == "NWPU":
        recovered = align(base, csv("033", "inference/per_image").set_index("id"), KEYS + ["tiles"])
        frame["BD-R"] = recovered.predicted
        for k in GAMES:
            frame[f"BD-R_{k}"] = recovered[k]
    verify_counts(frame.drop(columns=["group", "density_group", "area_band", "spacing_px"]).to_numpy())
    return frame, cut.tolist()
