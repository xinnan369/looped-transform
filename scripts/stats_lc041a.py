"""Matched NWPU public development screen, conditional on seed 42."""
import numpy as np

from scripts.eval_lc032a import aggregate, layout, GROUPS
from scripts.lc039b_stats import bootstrap
from scripts.run_lc033a import PREV, DEST as REPAIR, read_csv
from scripts.run_lc015b import read

ARM = "BJ-R"
EXTREME = ("3146", "3234", "3353", "3408", "3587")
CONTROLS = {"BJ": PREV/"inference/BJ/val/per_image.csv", "BD": PREV/"inference/BD/val/per_image.csv",
            "BD-R": REPAIR/"inference/per_image.csv"}


def checked(records, assets):
    result = []
    for row, a in zip(records, assets, strict=True):
        r = {k: row[k] for k in ("id", "group")}
        r.update({k: int(row[k]) for k in ("width", "height", "tiles", "original_gt", "cleaned_gt")})
        r.update({k: float(row[k]) for k in ("predicted", "game0", "game1", "game2", "game3")})
        assert all(a[k] == r[k] for k in ("id", "width", "height", "original_gt", "cleaned_gt"))
        assert r["tiles"] == len(layout(r["width"], r["height"]))
        assert r["group"] == GROUPS[np.searchsorted([0, 100, 500, 5000], r["original_gt"])]
        assert all(np.isfinite(r[k]) and r[k] >= 0 for k in ("predicted", "game0", "game1", "game2", "game3"))
        result.append(r)
    assert len(set(r["id"] for r in result)) == len(result) == 500
    assert tuple(r["id"] for r in result if r["original_gt"] > 5000) == EXTREME
    return result


def controls():
    assets = read(PREV/"assets.json")["records"]["val"]
    return {arm: checked(read_csv(path), assets) for arm, path in CONTROLS.items()}


def groups(rows):
    yield "all", rows
    for band in GROUPS:
        yield band, [r for r in rows if r["group"] == band]
    yield ">500", [r for r in rows if r["original_gt"] > 500]
    yield "495", [r for r in rows if r["id"] not in EXTREME]
    for key in EXTREME:
        yield key, [r for r in rows if r["id"] == key]


def values(rows):
    scores = {g: aggregate(part, 500) for g, part in groups(rows)}
    all_rows = scores["all"]
    return dict(mae=all_rows["mae"], mae495=scores["495"]["mae"], mae_gt500=scores[">500"]["mae"],
                rmse=all_rows["rmse"], game3=all_rows["game3"], abs_bias=abs(all_rows["bias"]),
                empty=all_rows["zero_mean_pred"])


def limits(bj):
    v = values(bj)
    v["empty"] *= 1.10
    assert np.allclose(list(v.values()), [107.8844, 69.9321, 429.9122, 552.7411, 135.6060, 97.9639, 4.3597],
                       atol=.00006, rtol=0)
    return {k: {"operator": "<" if k in ("mae", "abs_bias") else "<=", "limit": val} for k, val in v.items()}


def compare(fresh, old):
    paired, intervals = [], []
    for arm, data in old.items():
        for new, ref in zip(fresh, data, strict=True):
            assert new["id"] == ref["id"]
            gt = new["original_gt"]
            a, b = ref["predicted"] - gt, new["predicted"] - gt
            paired.append(dict(id=new["id"], comparator=arm, original_gt=gt, group=new["group"],
                               bj_r=new["predicted"], control=ref["predicted"], delta_signed=b-a,
                               delta_absolute=abs(b)-abs(a), delta_squared=b*b-a*a,
                               **{f"delta_game{i}": new[f"game{i}"]-ref[f"game{i}"] for i in range(4)}))
        for (name, x), (_, y) in zip(groups(data), groups(fresh), strict=True):
            if len(x) < 2:
                continue
            a, b = [np.array([r["predicted"]-r["original_gt"] for r in part]) for part in (x, y)]
            intervals.extend(dict(comparator=arm, group=name, n=len(x), draws=2000, seed=2000, **s)
                             for s in bootstrap(a, b))
    return paired, intervals
