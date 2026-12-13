"""Freeze and run the two seed-42 UJ-P screens for Issue 149."""
import argparse
import csv
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import gzip
import hashlib
import json
from loopcrowd.accuracy_diagnosis import density, density_bin
from scripts.eval_lc032a import layout
from scripts.run_lc030a import block_hashes
from time import perf_counter

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import UJ_PROGRESSIVE, uj_dataset, state_sha, write_json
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

DEST = Path("reports/LC-046A")
FREEZE = DEST / "freeze.json"
REF = Path("reports/LC-040A")
LOG = Path("reports/LC-045A")
BASE = "c76d74229c4885cfbd2a1667247582d96e58e2ed"
DIAG = "3f577869da6054a2a7de38c7b44d313d841dd708"
SOURCES = {"LC-045A": BASE, "LC-039B": DIAG, "LC-040A":"1ae02b7783b0d11cfa23d7af08fe623dad3c031d",
           "LC-042A":"06cf336a6706817a3de9fae6afe316a9b0323393", "LC-038A": "d01e513dc8b8095192139418129b75ddd82deeba",
           "LC-037A": "ef1f66767d648ce8a893f826cb3efc9489c1e102",
           "LC-030A": "cc769b97e7a8b818fb9275050b5b6ce563a5160b"}
DATASETS = (BY_TAG["SHB"], BY_TAG["SHA"])
ARM = "UJ-P"
CAP = 5400
FIELDS = ("lambda", "point_raw", "point_weighted", "density_total", "point_mid", "point_final", "hqr", "qp_lcu", "qpc")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plan(ds, revision):
    prior = read(ds.prior / "freeze.json")
    archived = read(REF/"freeze.json")["datasets"][ds.tag]
    orig = read(ds.destination/"freeze.json")
    old = orig["plans"]["UJ"]
    cfg = old["config"] | {UJ_PROGRESSIVE: ds.name}
    ref = read(Path("reports/LC-037A/freeze.json"))
    origin = ref["checkpoints"][ds.tag]["UJ"]
    folder = ds.destination/"training"
    seal = read(folder/"sealed.json")["UJ"]
    need(uj_dataset(cfg) == ds.name and origin["recipe"] == old["config"] == prior["plans"]["J"]["config"] | {"variant":"unshared_4"}
         and origin["training_manifest"] == evidence_ref(ds.derived) == orig["derived_manifest"]
         and origin["config_sha256"] == old["config_sha256"] and origin["freeze"] == evidence_ref(ds.destination/"freeze.json")
         and origin["archive_seal"] == evidence_ref(folder/"sealed.json") and all(origin[k] == v for k,v in seal.items())
         and read(folder/"UJ/local_checkpoints.json")["last.pt"] == origin["checkpoint"], "archived UJ binding differs")
    for key in ("run_manifest", "history"):
        raw = gzip.decompress((folder/"UJ"/(key+".json.gz")).read_bytes())
        need(hashlib.sha256(raw).hexdigest() == origin[key]["sha256"], key+" differs")
    train = dataset_assets(ds, prior)
    cohort, assets = ds.verify(ds.source, prior)
    need(len(train) == ds.train_images and len(cohort) == ds.test_images and assets == prior["assets"]["test"],
         "cohort membership or assets differ")
    trace = trajectory(train, ds, old["config"])
    history = [r for r in rows(folder/"epochs.csv") if r["arm"] == "UJ"]
    need(trace == orig["train_exposure"] == archived["train_exposure"] == prior["train_exposure"] and len(history) == len(trace) == 80, "historical trajectory differs")
    for r, e in zip(history, trace, strict=True):
        need((int(r["epoch"]), r["crop_sha"], r["image_sha"], r["learning_rates_sha256"],
              int(r["sampled_gt"]), int(r["updates"]), int(r["crops"])) ==
             (e["epoch"], e["crop_order_sha256"], e["image_order_sha256"], e["learning_rates_sha256"],
              e["sampled_gt"], ds.steps, ds.train_images), "archived epoch binding differs")
    legacy, rng = init(old["config"])
    joint, current = init(cfg)
    need(state_sha(joint) == state_sha(legacy) == old["initial_sha256"] and torch.equal(rng, current),
         "initial state or RNG mismatch")
    need(block_hashes(joint) == old["block_core_sha256"] and len(set(block_hashes(joint))) == 4
         and old["seed_streams"] == [42,42002,42003,42004] and orig["weights"] == prior["weights"] == weight_binding(),
         "block initialization or backbone differs")
    params = list(joint.parameters())
    opt = optimizer_for(joint, cfg)
    ids = [id(p) for group in opt.param_groups for p in group["params"]]
    need(len(ids) == len(set(ids)) == len(params) and set(ids) == {id(p) for p in params if p.requires_grad}
         and sum(p.numel() for p in params) == 2971739, "optimizer coverage mismatch")
    deploy_cfg = prior["plans"]["D"]["config"] | {"variant":"unshared_4"}
    single = deploy(joint, deploy_cfg)
    need(deploy_cfg == ref["deployments"][ds.tag]["UJ"]["config"] and UJ_PROGRESSIVE not in deploy_cfg
         and sum(p.numel() for p in single.parameters()) == 2969793 and len(POINT_KEYS) == 6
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
    p = archived["plans"]["BJ-P"]
    shared, _ = init(p["config"])
    stripped = deploy(shared, p["deployment_config"])
    need(sum(x.numel() for x in shared.parameters()) == 1639451 and sum(x.numel() for x in stripped.parameters()) == 1637505
         and forward_costs(stripped, torch.zeros(1,3,512,512))["dense_flops"] == 40364195840, "BJ-P graph differs")
    recipe["uj_prefix"] = [[float(r["loss"]), float(r["density_final_predicted_mass"])] for r in history[:40]]
    for r,e in zip(history,trace,strict=True):
        assert (int(r["padding_pixels"]),int(r["overflow"]),int(r["valid_pixels"])) == (
            e["padding_pixels"],e["overflow_gt"],e["valid_crop_pixels"])
    if ds.tag == "SHA":
        assert "train/IMG_121" not in {r.image_id for r in train}
        assert "test/IMG_98" in {r.image_id for r,_ in cohort}
    ids = {r.image_id:(r.image_width,r.image_height,len(original),len(r.points),
           density_bin(density(r),prior["density_tertiles"]),len(layout(r.image_width,r.image_height)))
           for r,original in cohort}
    extra = [json.loads(line) for line in (REF/ds.tag/"predictions.jsonl").read_text().splitlines()]
    assert len(extra)==len(ids)==ds.test_images and len(controls)==4*ds.test_images
    for row in controls+extra+[json.loads(line) for line in (LOG/ds.tag/"predictions.jsonl").read_text().splitlines()]:
        assert ids[row["image_id"]] == (int(row["width"]),int(row["height"]),int(row["official_gt"]),
                                       int(row["gt"]),row["group"],int(row["tiles"]))
    old_scores = {r["arm"]:{k:float(r[k]) for k in ("mae","rmse","game3","nae","bias")}
                  for r in rows(REF/"metrics.csv") if r["dataset"] == ds.tag}
    return {key: prior[key] for key in ("derived_manifest", "historical_manifest", "density_tertiles", "weights",
                                        "assets", "train_exposure")} | {
        "plans": {ARM: recipe}, "implementation_commit": revision, "torch": torch.__version__, "controls": old_scores,
        "gates": [[k, op, old_scores["BJ-P"][k]] for k, op in (("mae","<"), ("rmse","<="), ("game3","<="))],
        "train_images": ds.train_images, "updates": 80*ds.steps, "crops": 80*ds.train_images,
        "last_batch": (ds.train_images-1)%8+1, "test_images": ds.test_images}


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    need(git("rev-parse","HEAD^") == BASE and "583 passed" in tests.read_text(), "base or CPU gate differs")
    need(not git("status", "--porcelain") and not FREEZE.exists(), "clean preflight checkout required")
    for stage, commit in SOURCES.items():
        git("merge-base", "--is-ancestor", commit, BASE)
        need(not git("diff", "--name-only", commit, "--", f"reports/{stage}"), f"{stage} archive changed")
    need(not git("diff", "--name-only", BASE, "--", *LOCKED), "locked source changed")
    weights = weight_binding()
    memory = memory_preflight()
    need(memory["free_bytes"] >= 12 * 2**30, "GPU headroom below 12 GiB")
    paths = [Path(p) for p in git("ls-files", "src", "scripts").splitlines() if p.endswith(".py")]
    paths += [DEST/"protocol.md", Path("tests/test_lc046a.py"), Path("reports/LC-037A/freeze.json"),
              Path("reports/LC-038A/evidence.json"), Path("reports/LC-039B/evidence.json")]
    paths += [REF/"freeze.json", REF/"metrics.csv", REF/"resources.csv", Path("scripts/worker_lc046a.sh")]
    datasets = {}
    for ds in DATASETS:
        datasets[ds.tag] = plan(ds, revision)
        paths += [REF/ds.tag/"predictions.jsonl", LOG/ds.tag/"predictions.jsonl", ds.destination/"freeze.json"]
        paths += [ds.destination/"training"/name for name in ("sealed.json","epochs.csv","updates.csv","density_updates.csv",
                  "UJ/run_manifest.json.gz","UJ/history.json.gz","UJ/local_checkpoints.json")]
        paths += [ds.source, ds.derived, ds.prior/"freeze.json", ds.prior/"training/epochs.csv",
                  ds.destination/"results/per_image.csv", ds.destination/"results/metrics.csv"]
        print(ds.tag, "PASS: assets, controls, optimizer, initialization, exposure and strict pruning", flush=True)

    schedule = [{"epoch": epoch, "lambda": auxiliary_weight(epoch), "SHB_updates": 50, "SHA_updates": 38}
                for epoch in range(1, 81)]
    table(DEST/"schedule.csv", schedule)
    paths.extend([DEST/"tests.txt", DEST/"schedule.csv"])
    write_json(FREEZE, {"issue": 149, "base": BASE, "review": 6319267718, "implementation_commit": revision,
        "archives": SOURCES, "tests": evidence_ref(tests), "weights": weights, "memory": memory,
        "sources": {str(p): evidence_ref(p) for p in paths}, "datasets": datasets, "order": ["SHB", "SHA"],
        "gpu_cap_seconds": CAP, "min_free_gib": 12, "updates": 7040, "crops": 55920, "model_images": 498,
        "bootstrap": {"draws": 2000, "seed": 2000}, "schedule": schedule, "attempts": 1,
        "primary": "BJ-P vs UJ-P by dataset", "prefix_rtol": .01, "prefix_atol": 1e-6})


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
        from scripts.archive_lc046a import archive
        archive(args.path)
    elif args.phase == "freeze":
        freeze(args.path)
    else:
        execute(args.path)
