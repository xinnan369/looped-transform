"""Freeze and run the two seed-42 BJ-P screens for Issue 137."""
import argparse
import csv
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import PROGRESSIVE_AUX, progressive_aux, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.training import auxiliary_weight, optimizer_for
from scripts.archive_lc014a import table
from scripts.eval_lc028a import POINT_KEYS, deploy, parity
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, check_headroom, run_arms, seal_checkpoint, weight_binding
from scripts.run_lc025a import memory_preflight
from scripts.run_lc030a import BY_TAG, LOCKED, dataset_assets
from scripts.run_lc038a import evaluate, init, stamp, trajectory

DEST = Path("reports/LC-040A")
FREEZE = DEST / "freeze.json"
BASE = "3f577869da6054a2a7de38c7b44d313d841dd708"
SOURCES = {"LC-039B": BASE, "LC-038A": "d01e513dc8b8095192139418129b75ddd82deeba",
           "LC-037A": "ef1f66767d648ce8a893f826cb3efc9489c1e102",
           "LC-030A": "cc769b97e7a8b818fb9275050b5b6ce563a5160b"}
DATASETS = (BY_TAG["SHB"], BY_TAG["SHA"])
ARM = "BJ-P"
CAP = 5400
FIELDS = ("lambda", "point_raw", "point_weighted", "density_total", "point_mid", "point_final", "hqr", "qp_lcu", "qpc")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def limits(ds):
    records = rows(ds.destination / "results/metrics.csv")
    def value(group, key):
        record, = [r for r in records if r["arm"] == "BJ" and r["group"] == group]
        return float(record[key])
    if ds.tag == "SHB":
        return [
            ["all", "mae", "<", value("all", "mae")], ["high", "mae", "<", value("high", "mae")],
            ["all", "rmse", "<=", value("all", "rmse")], ["all", "game3", "<=", value("all", "GAME3")],
            ["low", "mae", "<=", value("low", "mae")+.5], ["mid", "mae", "<=", value("mid", "mae")+.5]]
    return [["all", "mae", "<=", value("all", "mae")*1.01], ["all", "rmse", "<=", value("all", "rmse")*1.03],
            ["all", "game3", "<=", value("all", "GAME3")*1.03]]


def plan(ds, revision):
    prior = read(ds.prior / "freeze.json")
    old = prior["plans"]["J"]
    cfg = old["config"] | {PROGRESSIVE_AUX: True}
    ref = read(Path("reports/LC-037A/freeze.json"))
    origin = ref["checkpoints"][ds.tag]["BJ"]
    need(progressive_aux(cfg) and origin["recipe"] == old["config"] and origin["training_manifest"] == evidence_ref(ds.derived)
         and origin["config_sha256"] == old["config_sha256"] and origin["freeze"] == evidence_ref(ds.prior/"freeze.json"),
         "archived BJ binding differs")
    train = dataset_assets(ds, prior)
    cohort, assets = ds.verify(ds.source, prior)
    need(len(train) == ds.train_images and len(cohort) == ds.test_images and assets == prior["assets"]["test"],
         "cohort membership or assets differ")
    trace = trajectory(train, ds, old["config"])
    history = [r for r in rows(ds.prior / "training/epochs.csv") if r["arm"] == "J"]
    need(trace == prior["train_exposure"] and len(history) == len(trace) == 80, "historical trajectory differs")
    for r, e in zip(history, trace, strict=True):
        need((int(r["epoch"]), r["crop_sha"], r["image_sha"], r["learning_rates_sha256"],
              int(r["sampled_gt"]), int(r["updates"]), int(r["crops"])) ==
             (e["epoch"], e["crop_order_sha256"], e["image_order_sha256"], e["learning_rates_sha256"],
              e["sampled_gt"], ds.steps, ds.train_images), "archived epoch binding differs")
    legacy, rng = init(old["config"])
    joint, current = init(cfg)
    need(state_sha(joint) == state_sha(legacy) == old["initial_sha256"] and torch.equal(rng, current),
         "initial state or RNG mismatch")
    params = list(joint.parameters())
    opt = optimizer_for(joint, cfg)
    ids = [id(p) for group in opt.param_groups for p in group["params"]]
    need(len(ids) == len(set(ids)) == len(params) and set(ids) == {id(p) for p in params if p.requires_grad}
         and sum(p.numel() for p in params) == 1639451, "optimizer coverage mismatch")
    deploy_cfg = prior["plans"]["D"]["config"]
    single = deploy(joint, deploy_cfg)
    need(deploy_cfg == ref["deployments"][ds.tag]["BJ"]["config"] and PROGRESSIVE_AUX not in deploy_cfg
         and sum(p.numel() for p in single.parameters()) == 1637505 and len(POINT_KEYS) == 6
         and forward_costs(single, torch.zeros(1, 3, 512, 512))["dense_flops"] == 40364195840,
         "strict deployment mismatch")
    recipe = old | {"config": cfg, "config_sha256": json_digest(cfg), "deployment_config": deploy_cfg,
                    "rng_sha256": json_digest(current.tolist()), "synthetic": parity(joint, single, deploy_cfg),
                    "removed": sorted(POINT_KEYS), "optimizer_tensors": len(ids)}
    controls = rows(ds.destination / "results/per_image.csv")
    for arm in ("BD", "BJ", "UD", "UJ"):
        group = [r for r in controls if r["arm"] == arm]
        need(len(group) == ds.test_images and {(r["image_id"], int(r["official_gt"]), int(r["gt"])) for r in group}
             == {(r.image_id, len(original), len(r.points)) for r, original in cohort}, "control labels differ")
    return {key: prior[key] for key in ("derived_manifest", "historical_manifest", "density_tertiles", "weights",
                                        "assets", "train_exposure")} | {
        "plans": {ARM: recipe}, "implementation_commit": revision, "torch": torch.__version__, "gates": limits(ds),
        "train_images": ds.train_images, "updates": 80*ds.steps, "crops": 80*ds.train_images,
        "last_batch": (ds.train_images-1)%8+1, "test_images": ds.test_images}


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not git("status", "--porcelain") and not FREEZE.exists(), "clean preflight checkout required")
    for stage, commit in SOURCES.items():
        git("merge-base", "--is-ancestor", commit, BASE)
        need(not git("diff", "--name-only", commit, "--", f"reports/{stage}"), f"{stage} archive changed")
    need(not git("diff", "--name-only", BASE, "--", *LOCKED), "locked source changed")
    weights = weight_binding()
    memory = memory_preflight()
    need(memory["free_bytes"] >= 12 * 2**30, "GPU headroom below 12 GiB")
    paths = [Path(p) for p in git("ls-files", "src", "scripts").splitlines() if p.endswith(".py")]
    paths += [DEST/"protocol.md", Path("tests/test_lc040a.py"), Path("reports/LC-037A/freeze.json"),
              Path("reports/LC-038A/evidence.json"), Path("reports/LC-039B/evidence.json")]
    datasets = {}
    for ds in DATASETS:
        datasets[ds.tag] = plan(ds, revision)
        paths += [ds.source, ds.derived, ds.prior/"freeze.json", ds.prior/"training/epochs.csv",
                  ds.destination/"results/per_image.csv", ds.destination/"results/metrics.csv"]
        print(ds.tag, "PASS: assets, controls, optimizer, initialization, exposure and strict pruning", flush=True)
    copyfile(tests, DEST/"tests.txt")
    schedule = [{"epoch": epoch, "lambda": auxiliary_weight(epoch), "SHB_updates": 50, "SHA_updates": 38}
                for epoch in range(1, 81)]
    table(DEST/"schedule.csv", schedule)
    paths.extend([DEST/"tests.txt", DEST/"schedule.csv"])
    write_json(FREEZE, {"issue": 137, "base": BASE, "review": 6312385076, "implementation_commit": revision,
        "archives": SOURCES, "tests": evidence_ref(tests), "weights": weights, "memory": memory,
        "sources": {str(p): evidence_ref(p) for p in paths}, "datasets": datasets, "order": ["SHB", "SHA"],
        "gpu_cap_seconds": CAP, "min_free_gib": 12, "updates": 7040, "crops": 55920, "model_images": 498,
        "bootstrap": {"draws": 2000, "seed": 2000}, "schedule": schedule, "attempts": 1,
        "secondary_targets": {"SHB_mae_below": [11, 10], "SHB_BD_mae": 9.94620823998582,
                              "SHB_BD_high_mae": 18.77313954124811, "SHA_mae_below": 70}})


def audit_updates(case, ds, schedule):
    history = read(case/"training"/ARM/"history.json")
    need(len(history) == 80, "missing training epochs")
    for h, spec in zip(history, schedule, strict=True):
        terms = np.asarray(h["auxiliary_updates"])
        need(terms.shape == (ds.steps, len(FIELDS)) and np.isfinite(terms).all()
             and h["epoch"] == spec["epoch"] and np.all(terms[:, 0] == np.float32(spec["lambda"])),
             "progressive coefficient or trace mismatch")
        coef, raw, weighted, density, mid, final, hqr, qp, qpc = terms.T
        np.testing.assert_allclose(raw, final + .25*mid + .05*hqr + .02*qp + .05*qpc, rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(weighted, coef*raw, rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(weighted+density, np.asarray(h["full_shb_updates"])[:, 0], rtol=2e-6, atol=1e-6)


def execute(run):
    frozen = read(FREEZE)
    revision = git("rev-parse", "HEAD")
    need(all(evidence_ref(Path(p)) == ref for p, ref in frozen["sources"].items())
         and frozen["order"] == [d.tag for d in DATASETS] and frozen["gpu_cap_seconds"] == CAP,
         "frozen files or order changed")
    cohorts = {}
    for ds in DATASETS:
        f = frozen["datasets"][ds.tag]
        need(check_binding(f, derived=ds.derived) == revision and len(dataset_assets(ds, f)) == ds.train_images,
             "training cohort changed")
        cohorts[ds.tag], assets = ds.verify(ds.source, f)
        need(assets == f["assets"]["test"], "test assets changed")
    deadline = perf_counter() + CAP
    check_headroom(min_gib=12)
    for ds in DATASETS:
        case = run / ds.tag
        case.mkdir()
        stamp(case/"train.started_at")
        status = 1
        try:
            with (case/"train.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
                try:
                    run_arms(case, frozen["datasets"][ds.tag], revision, derived=ds.derived, arms=(ARM,),
                             train_images=ds.train_images, dataset=ds.name, min_gib=12,
                             freeze_path=FREEZE, shared_deadline=deadline)
                    audit_updates(case, ds, frozen["schedule"])
                    status = 0
                except Exception:
                    traceback.print_exc()
                    raise
        finally:
            (case/"train.exit").write_text(f"{status}\n")
            stamp(case/"train.ended_at")
    models, bindings = {}, {}
    for ds in DATASETS:
        f = frozen["datasets"][ds.tag]
        joint, facts = seal_checkpoint(run/ds.tag/"training"/ARM, f, ARM, revision, train_images=ds.train_images)
        cfg = f["plans"][ARM]["deployment_config"]
        single = deploy(joint, cfg)
        models[ds.tag] = single
        bindings[ds.tag] = {"trained": facts, "deployment_state_sha256": state_sha(single),
                            "config_sha256": json_digest(cfg), "removed": sorted(POINT_KEYS),
                            "synthetic": parity(joint, single, cfg)}
    write_json(run/"sealed_deployments.json", bindings)
    for ds in DATASETS:
        output = run/ds.tag/"official"
        output.mkdir()
        evaluate(ds, ARM, models[ds.tag], bindings[ds.tag], frozen["datasets"][ds.tag], cohorts[ds.tag], output, deadline)
    need(perf_counter() < deadline, "GPU budget expired")
    write_json(run/"scope.json", {"revision": revision, "gpu_seconds": CAP - (deadline-perf_counter()),
        "updates": 7040, "crops": 55920, "model_images": 498, "validation_sweeps": 0, "downloads": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("freeze", "execute", "archive"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "archive":
        from scripts.archive_lc040a import archive
        archive(args.path)
    elif args.phase == "freeze":
        freeze(args.path)
    else:
        execute(args.path)
