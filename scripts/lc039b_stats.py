"""Descriptive paired statistics. All arrays follow the same sorted dataset IDs."""
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from scripts.lc039b_inputs import BANDS, GAMES, require


def summary(pred, gt):
    err = pred - gt
    pos = gt > 0
    if not len(gt):
        return {"n": 0}
    return dict(n=len(gt), mae=abs(err).mean(), rmse=np.sqrt(np.mean(err**2)), bias=err.mean(),
                nae=np.mean(abs(err[pos])/gt[pos]) if pos.any() else np.nan, positive_n=pos.sum(),
                pred_total=pred.sum(), gt_total=gt.sum(), signed_sum=err.sum(), absolute_sum=abs(err).sum(),
                mass_ratio=pred[pos].sum()/gt[pos].sum() if pos.any() else np.nan,
                under=(err < 0).mean(), over=(err > 0).mean(), exact=(err == 0).mean())


def ranks(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = x[valid], y[valid]
    reason = ""
    if len(a) < 2:
        reason = "insufficient"
    elif np.ptp(a) == 0 or np.ptp(b) == 0:
        reason = "constant"
    rho = np.nan if reason else float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    return dict(n=len(a), missing=len(x)-len(a), rho=rho, reason=reason)


def bootstrap(a, b):
    # Recreate identical indices for all contrasts sharing the same ordered IDs.
    idx = np.random.default_rng(2000).integers(len(a), size=(2000, len(a)))
    left, right = a[idx], b[idx]
    for metric, observed, draws in (
        ("mae", abs(b).mean()-abs(a).mean(), (abs(right)-abs(left)).mean(1)),
        ("rmse", np.sqrt(np.mean(b*b))-np.sqrt(np.mean(a*a)),
         np.sqrt(np.mean(right**2, 1))-np.sqrt(np.mean(left**2, 1))),
        ("bias", (b-a).mean(), (right-left).mean(1)),
        ("under", (b < 0).mean()-(a < 0).mean(), (right < 0).mean(1)-(left < 0).mean(1)),
    ):
        lo, hi = np.quantile(draws, [.025, .975])
        yield dict(metric=metric, delta=observed, low=lo, high=hi)


def groups(ds, f):
    gt = f.original_gt.to_numpy()
    yield "all", "all", np.ones(len(gt), bool)
    for name in BANDS:
        yield "count", name, (f.group == name).to_numpy()
    yield "threshold", ">500", gt > 500
    if ds == "NWPU":
        yield "sensitivity", "excluding extremes", gt <= 5000
        for key in f.index[gt > 5000]:
            yield "extreme", key, np.asarray(f.index == key)
    else:
        for name in ("low", "mid", "high"):
            yield "historical", name, (f.density_group == name).to_numpy()
    for name in ("small", "middle", "large"):
        yield "area", name, (f.area_band == name).to_numpy()


def sign_groups(error):
    for name, mask in (("under", error < 0), ("over", error > 0), ("exact", error == 0)):
        yield "initial", name, mask


def transition(a, b):
    if not len(a):
        return {}
    result = {}
    for _, name, mask in sign_groups(a):
        for _, end, final in sign_groups(b):
            result[f"{name}_to_{end}"] = int((mask & final).sum())
        if name != "exact":
            result[f"{name}_overshoot"] = int((mask & (a*b < 0)).sum())
            result[f"{name}_toward"] = int((mask & (a*b >= 0) & (abs(b) < abs(a))).sum())
            result[f"{name}_away"] = int((mask & (a*b > 0) & (abs(b) > abs(a))).sum())
            result[f"{name}_unchanged"] = int((mask & (a == b)).sum())
    return result


def compare(ds, frame, name, first, last, intervals, extra=()):
    gt = frame.original_gt.to_numpy()
    a, b = frame[first].to_numpy()-gt, frame[last].to_numpy()-gt
    denom = np.sqrt(np.mean(a*a)) + np.sqrt(np.mean(b*b))
    records = []
    for kind, group, mask in [*groups(ds, frame), *extra]:
        x, y = a[mask], b[mask]
        meta = dict(dataset=ds, contrast=name, stratum=kind, group=group, n=len(x))
        row = dict(meta)
        if len(x):
            row.update(delta_mae=(abs(y)-abs(x)).mean(), correction=(y-x).mean(),
                       mae_contribution=(abs(y)-abs(x)).sum()/len(gt),
                       rmse_contribution=(y*y-x*x).sum()/len(gt)/denom if denom else 0.,
                       improved=(abs(y) < abs(x)).mean(), worse=(abs(y) > abs(x)).mean(),
                       tied=(abs(y) == abs(x)).mean(), baseline_mae=abs(x).mean(),
                       baseline_bias=x.mean(), **summary(frame[last].to_numpy()[mask], gt[mask]))
            if first == "mid":
                row.update(transition(x, y))
            for k in GAMES:
                col = lambda arm: f"{k}_{arm[1:]}" if arm.startswith("p") else f"{arm}_{k}"
                row[k] = frame[col(last)].to_numpy()[mask].mean()
                row[f"delta_{k}"] = row[k] - frame[col(first)].to_numpy()[mask].mean()
            if len(x) >= 2 and first != last:
                intervals.extend({**meta, **stat} for stat in bootstrap(x, y))
        records.append(row)
    for kind in ("count", "area", "historical", "padding", "initial"):
        parts = [r for r in records if r["stratum"] == kind]
        if parts:
            require(sum(r["n"] for r in parts) == len(gt), "group coverage differs")
            for key in ("mae_contribution", "rmse_contribution"):
                np.testing.assert_allclose(sum(r.get(key, 0) for r in parts), records[0][key], atol=1e-10)
    return records


def geometry(ds, f, size):
    old = f.p512.to_numpy()
    correction = f[f"p{size}"].to_numpy() - old
    delta = abs(f[f"p{size}"] - f.original_gt) - abs(f.p512 - f.original_gt)
    f[f"correction_{size}"] = correction
    f[f"delta_absolute_{size}"] = delta
    features = ["width", "height", "area_mp", "heads_mp", "spacing_px", "original_gt", "iteration_correction", "overlap"]
    for key in ("tiles", "pixels", "valid_pixels", "padding", "redundancy"):
        f[f"delta_{key}_{size}"] = f[f"{key}_{size}"] - f[f"{key}_512"]
        features.extend([f"{key}_512", f"{key}_{size}", f"delta_{key}_{size}"])
    for feature in features:
        for outcome, values in (("signed_error_change", correction), ("absolute_error_change", delta.to_numpy())):
            yield dict(dataset=ds, size=size, feature=feature, outcome=outcome, **ranks(f[feature].to_numpy(), values))


def seed_rows(ds, f):
    for kind, group, mask in groups(ds, f):
        if not mask.any():
            continue
        gt = f.original_gt.to_numpy()[mask]
        meta = dict(dataset=ds, stratum=kind, group=group, n=len(gt))
        values = {}
        for arm in ("BJ", "UJ"):
            errors = {}
            values[arm] = []
            for seed in (42, 43, 44):
                key = f"{arm}{seed}"
                pred = f[key].to_numpy()[mask]
                errors[seed] = pred - gt
                scores = summary(pred, gt) | {k: f[f"{key}_{k}"].to_numpy()[mask].mean() for k in GAMES}
                values[arm].append(scores)
                yield {**meta, "arm": arm, "row": "individual", "seed": seed, **scores}
            matrix = np.stack(list(errors.values()))
            yield {**meta, "arm": arm, "row": "persistence", "always_under": (matrix < 0).all(0).sum(),
                   "always_over": (matrix > 0).all(0).sum(), "under_fraction": (matrix < 0).all(0).mean(),
                   "same_sign": (np.ptp(np.sign(matrix), axis=0) == 0).mean()}
            for i, j in combinations(errors, 2):
                x, y = errors[i], errors[j]
                yield {**meta, "arm": arm, "row": "pair", "seed": f"{i}-{j}",
                       "same_sign": (np.sign(x) == np.sign(y)).mean(), **ranks(x, y)}
        keys = [k for k in values["BJ"][0] if k not in ("n", "positive_n", "gt_total")]
        values["BJ-UJ"] = [{k: a[k]-b[k] for k in keys} for a, b in zip(values["BJ"], values["UJ"], strict=True)]
        for seed, row in zip((42, 43, 44), values["BJ-UJ"], strict=True):
            yield {**meta, "arm": "BJ-UJ", "row": "individual", "seed": seed, **row}
        for arm, scores in values.items():
            for stat, fn in (("mean", np.mean), ("sample_sd", lambda x: np.std(x, ddof=1))):
                yield {**meta, "arm": arm, "row": stat, **{k: fn([v[k] for v in scores]) for k in keys}}
