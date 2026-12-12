"""Two serial training arms, both sealed before either public sweep."""
from pathlib import Path
from shutil import copyfile
import re
import sys
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import ABLATION, PRIOR_BIAS, seed_all, state_sha, make_model, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.training import optimizer_for
from scripts.eval_lc033a import infer
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import run_arms
from scripts.run_lc025a import memory_preflight
from scripts.run_lc032a import bound
from scripts.run_lc033a import PREV
from scripts.run_lc041a import ARCHIVES, prepare, deployment
from scripts.stats_lc041a import CONTROLS, EXTREME, values
from scripts.stats_lc042a import ARMS, PARENT, UJ, references, tables

BASE = "51e3d733905dd6d9b775dd67ac2d67d4f06ee7ee"
DEST = Path("reports/LC-042A")
FREEZE = DEST/"freeze.json"
CAP = 21600


def plans(info):
    old = read(PREV/"freeze.json")["plans"]["BJ"]
    parent = read(PARENT/"freeze.json")
    assert parent["plans"]["BJ-R"] == info["plans"]["BJ-R"]
    assert info["gates"] == parent["gates"] and info["train_exposure"] == parent["train_exposure"]
    assert info["prior"]["initial_bias"] == PRIOR_BIAS
    seed_all(42)
    model = make_model(old["config"], initialize=True)
    rng = torch.get_rng_state()
    base = model.state_dict()
    assert state_sha(model) == old["initial_sha256"]
    result = {}
    for arm in ARMS:
        cfg = old["config"] | {ABLATION:arm}
        seed_all(42)
        joint = make_model(cfg, initialize=True).eval()
        assert torch.equal(torch.get_rng_state(), rng)
        state = joint.state_dict()
        assert base.keys() == state.keys() and joint.density.weight.count_nonzero() == 0
        changed = [k for k in base if not torch.equal(state[k],base[k])]
        assert changed == (["density.bias"] if arm == "BJ-I" else [])
        expected = parent["plans"]["BJ-R"] if arm == "BJ-I" else old
        assert state_sha(joint) == expected["initial_sha256"]
        opt = optimizer_for(joint,cfg)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in joint.parameters() if p.requires_grad}
        assert sum(p.numel() for p in joint.parameters() if p.requires_grad) == 1639451
        plan = old | dict(config=cfg, config_sha256=json_digest(cfg), initial_sha256=state_sha(joint),
                          density_sha256=state_sha(joint, prefixes=("density.",)), rng_sha256=json_digest(rng.tolist()),
                          deployment_config=parent["plans"]["BJ-R"]["deployment_config"], optimizer_tensors=len(ids),
                          count_residual="relative" if arm == "BJ-I" else "log1p", bias=float(joint.density.bias.detach()))
        _, plan["pruning"] = deployment(joint, plan)
        assert len(plan["pruning"]["removed"]) == 6 and ABLATION not in plan["deployment_config"]
        result[arm] = plan
        print(arm, changed, plan["initial_sha256"], plan["count_residual"], "pruning parity passed")
    return result


def freeze():
    rev = git("rev-parse","HEAD")
    assert git("rev-parse","HEAD^") == BASE and not git("status","--porcelain") and not FREEZE.exists()
    archives = ARCHIVES | {"041A":BASE}
    for stage, sha in archives.items():
        git("merge-base","--is-ancestor",sha,BASE)
        assert not git("diff","--name-only",sha,"--","reports/LC-"+stage)
    tests = DEST/"tests.txt"
    log = tests.read_text()
    assert re.search(r"\b5[5-9]\d passed",log) and "Legacy model/loss/target/gradient fingerprints are byte identical" in log
    assert all(f"{s} {n} IDs/images/annotations/GT verified" in log for s,n in (("train",3109),("val",500)))
    info = prepare()
    assert log.count(info["assets"]["sha256"]) == 2
    info["plans"] = plans(info)
    info["order"] = list(ARMS)
    data = references()
    r = values(data["BJ-R"])
    assert r["mae"] == 77.74684043590538
    info["secondary"] = {k:dict(operator="<=",limit=v) for k,v in dict(
        mae=1.05*r["mae"],empty=info["gates"]["empty"]["limit"],rmse=r["rmse"],game3=r["game3"]).items()}
    test = tables(data | {"BJ-I":data["BJ"], "BJ-L":data["BJ-R"]}, info)
    assert all(abs(row["delta"]) < 1e-10 and abs(row["low"]) < 1e-10 and abs(row["high"]) < 1e-10
               for row in test["factorial_effects"] if row["contrast"] == "interaction")
    paths = [Path(p) for p in git("ls-files","src","scripts").splitlines() if p.endswith(".py")]
    paths += [tests, DEST/"protocol.md", Path("scripts/worker_lc042a.sh"),Path("tests/test_lc042a.py"),
              UJ,*CONTROLS.values(),PARENT/"per_image.csv",PARENT/"freeze.json",PARENT/"evidence.json",
              PREV/"freeze.json",PREV/"training/epochs.csv",Path("reports/LC-033A/freeze.json")]
    memory = memory_preflight()
    assert memory["free_bytes"] >= 12*2**30
    write_json(FREEZE, info | dict(base=BASE, issue=141, implementation_commit=rev, archives=archives,
        tests=evidence_ref(tests), sources={str(p):evidence_ref(p) for p in paths}, torch=torch.__version__,
        budget_seconds=CAP, max_updates=62240, crops=497440, attempts_per_arm=1, memory=memory, min_gib=12,
        validation_model_images=1000, hidden_test_model_images=0, excluded_ids=EXTREME, bootstrap=dict(draws=2000,seed=2000)))


def execute(run):
    frozen = read(FREEZE)
    assert frozen["order"] == list(ARMS)
    manifest,rev,_ = bound(frozen,("train",))
    start = perf_counter()
    (run/"budget.start").write_text(str(start))
    run_arms(run,frozen,rev,derived=manifest,arms=ARMS,train_images=3109,dataset="nwpu_crowd",
             min_gib=12,freeze_path=FREEZE,budget_seconds=CAP,shared_deadline=start+CAP)


def evaluate(run,arm):
    sealed = read(run/"training/sealed.json")
    assert list(sealed) == list(ARMS) and read(run/"training/progress.json")["status"] == "completed"
    for s in sealed.values():
        assert (s["epoch"],s["ema_step"]) == (80,31120) and evidence_ref(Path(s["checkpoint_path"])) == s["checkpoint"]
    case = run/arm
    (case/"training").mkdir(parents=True)
    for name in ("training/sealed.json","training/progress.json","budget.start"):
        copyfile(run/name,case/name)

    def prune(folder,model,plan):
        single,proof = deployment(model,plan)
        path = folder/f"{arm}-density.pt"
        torch.save(single.state_dict(),path)
        write_json(folder/"deployment.json",proof | {"export":evidence_ref(path)})
        return single,plan["deployment_config"]

    infer(case,freeze_path=FREEZE,arm=arm,cap=CAP,prune=prune)


if __name__ == "__main__":
    torch.set_num_threads(2)
    phase = sys.argv[1]
    if phase == "freeze":
        freeze()
    elif phase == "train":
        execute(Path(sys.argv[2]))
    elif phase in ARMS:
        evaluate(Path(sys.argv[2]),phase)
    else:
        raise ValueError(phase)
