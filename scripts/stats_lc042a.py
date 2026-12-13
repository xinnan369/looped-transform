"""Seed-42 paired comparisons. Recompute nonlinear scores inside each draw."""
import numpy as np

from scripts.eval_lc032a import aggregate
from scripts.run_lc015b import read
from scripts.run_lc033a import read_csv, PREV
from scripts.run_lc041a import DEST as PARENT
from scripts.stats_lc041a import checked, controls, groups, values

ARMS = ("BJ-I", "BJ-L")
CELLS = ("BJ", *ARMS, "BJ-R")
UJ = PREV/"inference/UJ/val/per_image.csv"
CONTRASTS = {"I at L=0": (-1, 1, 0, 0), "I at L=1": (0, 0, -1, 1),
             "L at I=0": (-1, 0, 1, 0), "L at I=1": (0, -1, 0, 1),
             "interaction": (1, -1, -1, 1)}
PAIRS = {"BJ-I minus BJ": (-1, 1, 0, 0), "BJ-L minus BJ": (-1, 0, 1, 0),
         "BJ-I minus BJ-R": (0, 1, 0, -1), "BJ-L minus BJ-R": (0, 0, 1, -1)}


def references():
    data = controls()
    assets = read(PREV/"assets.json")["records"]["val"]
    previous = read_csv(PARENT/"per_image.csv")
    for arm in ("BJ", "BD", "BD-R", "BJ-R"):
        rows = checked([r for r in previous if r["arm"] == arm], assets)
        if arm in data:
            assert rows == data[arm]
        data[arm] = rows
    data["UJ"] = checked(read_csv(UJ), assets)
    assert len(previous) == 2000
    return data


def scores(rows):
    truth = np.array([r["original_gt"] for r in rows])
    pred = np.array([r["predicted"] for r in rows])
    empty = pred[truth == 0]
    assert len(empty) == 35
    return dict(**aggregate(rows, 500), positive_mae=np.abs(pred-truth)[truth > 0].mean(),
                empty_rmse=np.sqrt(np.mean(empty**2)), empty_median=np.median(empty), empty_max=empty.max(),
                **{k:v for k,v in values(rows).items() if k in ("mae495","mae_gt500","abs_bias")})


def sample_metrics(data, cells=CELLS):
    gt = np.array([r["original_gt"] for r in data["BJ"]])
    for arm in cells:
        assert [(r["id"], r["original_gt"]) for r in data[arm]] == [(r["id"], r["original_gt"]) for r in data["BJ"]]
    idx = np.vstack([np.arange(len(gt)), np.random.default_rng(2000).integers(len(gt), size=(2000, len(gt)))])
    t = gt[idx]
    zero = t == 0
    assert (zero.any(1) & (~zero).any(1)).all()
    result = []
    for arm in cells:
        rows = data[arm]
        p = np.array([r["predicted"] for r in rows])[idx]
        e = p-t
        bias = e.mean(1)
        result.append(dict(mae=abs(e).mean(1), rmse=np.sqrt((e**2).mean(1)), bias=bias, abs_bias=abs(bias),
                           game3=np.array([r["game3"] for r in rows])[idx].mean(1),
                           zero_mean_pred=p.mean(1, where=zero), positive_mae=abs(e).mean(1, where=~zero)))
    return {k:np.stack([r[k] for r in result]) for k in result[0]}


def intervals(samples, contrasts):
    for metric, x in samples.items():
        for label, coeff in contrasts.items():
            vals = np.array(coeff) @ x
            low, high = np.quantile(vals[1:], [.025,.975])
            yield dict(metric=metric, contrast=label, delta=vals[0], low=low, high=high, draws=2000, seed=2000)


def tables(data, frozen, *, arms=ARMS, cells=CELLS, controls=("BJ","BJ-R"), contrasts=CONTRASTS):
    metrics, strata, empty, gates, pairs = [], [], [], [], []
    for arm, rows in data.items():
        metrics.append(dict(arm=arm, **scores(rows)))
        strata.extend(dict(arm=arm, group=g, **aggregate(part,500)) for g,part in groups(rows))
        zeros = [r for r in rows if r["original_gt"] == 0]
        assert len(zeros) == 35 and any(r["id"] == "3348" for r in zeros)
        for r in zeros:
            empty.append(dict(arm=arm, id=r["id"], predicted=r["predicted"],
                              descriptive_mean_without_this_id=np.mean([q["predicted"] for q in zeros if q != r])))
        if arm not in arms:
            continue
        v = values(rows)
        for screen in ("gates", "secondary"):
            for key, rule in frozen[screen].items():
                score = v[key]
                passed = score < rule["limit"] if rule["operator"] == "<" else score <= rule["limit"]
                gates.append(dict(arm=arm, screen=screen, metric=key, value=score, **rule, passed=passed))
        for ref in controls:
            for a,b in zip(rows,data[ref],strict=True):
                gt = a["original_gt"]
                x, y = a["predicted"]-gt, b["predicted"]-gt
                pairs.append(dict(arm=arm, comparator=ref, id=a["id"], original_gt=gt, signed=x-y,
                                  absolute=abs(x)-abs(y), squared=x*x-y*y, game3=a["game3"]-b["game3"]))
    comparisons = {f"{arm} minus {ref}": tuple(int(cell == arm)-int(cell == ref) for cell in cells)
                   for ref in controls for arm in arms}
    samples = sample_metrics(data, cells)
    for m in metrics:
        if m["arm"] in cells:
            for k,x in samples.items():
                np.testing.assert_allclose(x[cells.index(m["arm"]),0],m[k],rtol=1e-12,atol=1e-10)
    return dict(metrics=metrics, strata=strata, empty_images=empty, gates=gates, paired_deltas=pairs,
                per_image=[dict(arm=a,**r) for a,rows in data.items() for r in rows],
                paired_bootstrap=list(intervals(samples, comparisons)), factorial_effects=list(intervals(samples, contrasts)))
