"""Freeze BJ-R and execute one local NWPU arm followed by sealed public evaluation."""
from pathlib import Path
import sys

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.density_regression import RECOVERY
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.training import optimizer_for
from scripts.eval_lc028a import deploy, parity, POINT_KEYS
from scripts.eval_lc033a import infer
from scripts.prepare_lc007i import exposure
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import weight_binding
from scripts.run_lc025a import memory_preflight
from scripts.run_lc033a import prior_mass, train, read_csv, PREV
from scripts.stats_lc041a import ARM, CONTROLS, EXTREME, controls, limits, REPAIR, compare

DEST = Path("reports/LC-041A")
FREEZE = DEST / "freeze.json"
CAP = 10800
BASE = "1ae02b7783b0d11cfa23d7af08fe623dad3c031d"
ARCHIVES = {"032A": "f5d647af56851831ba472b56c3163ed125604a5d", "033A": "3f29bd189c8d28e1ce2aeebdf23f08837761a8a4",
            "037A": "ef1f66767d648ce8a893f826cb3efc9489c1e102", "039B": "3f577869da6054a2a7de38c7b44d313d841dd708"}


def deployment(model, plan):
    cfg = plan["deployment_config"]
    single = deploy(model, cfg)
    flops = forward_costs(single, torch.zeros(1, 3, 512, 512))["dense_flops"]
    count = sum(p.numel() for p in single.parameters())
    assert (count, flops) == (1637505, 40364195840)
    proof = dict(source_state=state_sha(model), deployed_state=state_sha(single), removed=sorted(POINT_KEYS),
                 parameters=count, flops=flops, parity=parity(model, single, cfg), config=cfg)
    return single, proof


def prune(run, model, plan):
    single, proof = deployment(model, plan)
    path = run/"BJ-R-density.pt"
    torch.save(single.state_dict(), path)
    write_json(run/"deployment.json", proof | {"export": evidence_ref(path)})
    return single, plan["deployment_config"]


def prepare(*, metadata_only=False):
    old, repair = (read(p/"freeze.json") for p in (PREV, REPAIR))
    assert weight_binding() == old["weights"] == repair["weights"]
    manifest = Path(old["inputs"])/"train.jsonl"
    assert evidence_ref(manifest) == old["derived_manifest"] == repair["derived_manifest"]
    if metadata_only:
        import json
        from loopcrowd.manifest import Record
        records = [Record(**json.loads(line)) for line in manifest.read_text().splitlines()]
    else:
        records = read_manifest(manifest, preserve_order=True)
    original = old["plans"]["BJ"]
    cfg = original["config"]
    # LC-032A used BD for the shared exposure calculation. Constructing point
    # scenes here would allocate full-image bins instead of NWPU crop bins.
    geometry = old["plans"]["BD"]["config"]
    assert all(geometry[k] == cfg[k] for k in ("seed", "train_crop_size", "crop_mode", "slots", "batch_size",
               "epochs", "lr", "min_lr", "lr_schedule", "warmup_fraction", "weight_decay"))
    prior = prior_mass(records, geometry, manifest.parent)
    assert all(v == repair["prior"][k] for k, v in prior.items())
    config = cfg | {"density_recovery": RECOVERY, "density_initial_bias": prior["initial_bias"]}
    assert json_digest(cfg) == original["config_sha256"]
    seed_all(42)
    legacy = make_model(cfg, initialize=True).eval()
    rng = torch.get_rng_state()
    seed_all(42)
    joint = make_model(config, initialize=True).eval()
    assert state_sha(legacy) == original["initial_sha256"] and torch.equal(rng, torch.get_rng_state())
    assert legacy.state_dict().keys() == joint.state_dict().keys()
    assert [k for k, v in legacy.state_dict().items() if not torch.equal(v, joint.state_dict()[k])] == ["density.bias"]
    assert not joint.density.weight.count_nonzero() and torch.equal(
        joint.density.bias, joint.density.bias.new_tensor([prior["initial_bias"]]))
    assert sum(p.numel() for p in joint.parameters() if p.requires_grad) == 1639451
    opt = optimizer_for(joint, config)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in joint.parameters()}
    plan = original | dict(config=config, config_sha256=json_digest(config), initial_sha256=state_sha(joint),
                           density_sha256=state_sha(joint, prefixes=("density.",)), deployment_config=old["plans"]["BD"]["config"])
    _, plan["pruning"] = deployment(joint, plan)
    data = controls()
    gates = limits(data["BJ"])
    _, null = compare(data["BJ"], {"BJ": data["BJ"]})
    assert all(s["delta"] == s["low"] == s["high"] == 0 for s in null)
    print("Initializer, optimizer, deployment, synthetic parity, baseline and paired null validated", gates)
    trace = list(exposure(records, manifest.parent, geometry, expected_steps=389, expected_warmup=1556))
    assert trace == old["train_exposure"] == repair["train_exposure"] and len(trace) == 80
    history = [r for r in read_csv(PREV/"training/epochs.csv") if r["arm"] == "BJ"]
    for e, r in zip(trace, history, strict=True):
        assert (e["crop_order_sha256"], e["image_order_sha256"], e["sampled_gt"], e["learning_rates_sha256"]) == (
            r["crop_sha"], r["image_sha"], int(r["sampled_gt"]), r["learning_rates_sha256"])
    assert (prior["heads"], prior["pixels"]) == (trace[0]["sampled_gt"], trace[0]["valid_crop_pixels"])
    print("Matched 80 crop/GT/LR trajectories and E1 prior", prior)
    return {k: old[k] for k in ("inputs", "assets", "derived_manifest", "weights", "density_tertiles", "train_exposure")} | dict(
        plans={ARM: plan}, order=[ARM], gates=gates, prior=prior, original_bj=original["initial_sha256"])


def freeze():
    revision = git("rev-parse", "HEAD")
    assert git("rev-parse", "HEAD^") == BASE and not git("status", "--porcelain") and not FREEZE.exists()
    for stage, sha in ARCHIVES.items():
        git("merge-base", "--is-ancestor", sha, BASE)
        assert not git("diff", "--name-only", sha, "--", "reports/LC-"+stage)
    tests = DEST/"tests.txt"
    log = tests.read_text()
    assert "33 passed" in log and all(f"{s} {n} IDs/images/annotations/GT verified" in log for s,n in (("train",3109),("val",500)))
    info = prepare()
    assert log.count(info["assets"]["sha256"]) == 2
    memory = memory_preflight()
    assert memory["free_bytes"] >= 12*2**30
    paths = [Path(n) for n in git("ls-files", "src", "scripts").splitlines() if n.endswith(".py")]
    paths += [DEST/"protocol.md", tests, Path("tests/test_lc041a.py"), Path("scripts/worker_lc041a.sh"), *CONTROLS.values(),
              Path("reports/LC-037A/evidence.json"), Path("reports/LC-039B/next_stage_plan.md")]
    for folder in (PREV, REPAIR):
        paths.extend(folder/n for n in ("freeze.json", "training/epochs.csv", "training/density_updates.csv"))
    write_json(FREEZE, info | dict(base=BASE, implementation_commit=revision, archives=ARCHIVES, issue=139,
               sources={str(p): evidence_ref(p) for p in paths}, tests=evidence_ref(tests), torch=torch.__version__,
               budget_seconds=CAP, attempts=1, max_updates=31120, memory=memory, min_gib=12, validation_model_images=500,
               hidden_test_model_images=0, excluded_ids=EXTREME, bootstrap=dict(draws=2000, seed=2000)))


if __name__ == "__main__":
    torch.set_num_threads(2)
    phase = sys.argv[1]
    if phase == "freeze":
        freeze()
    elif phase == "train":
        train(Path(sys.argv[2]), freeze_path=FREEZE, arm=ARM, cap=CAP)
    elif phase == "eval":
        infer(Path(sys.argv[2]), freeze_path=FREEZE, arm=ARM, cap=CAP, prune=prune)
    elif phase == "check":
        print("Metadata-only diagnostic, cannot authorize a run")
        prepare(metadata_only=True)
    else:
        raise ValueError(phase)
