"""LC-044A single BJ-LS training and sealed public sweep."""
from pathlib import Path
import re
import sys

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import ABLATION, make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.training import empty_alpha, optimizer_for
from scripts.archive_lc014a import table
from scripts.eval_lc033a import infer
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc025a import memory_preflight
from scripts.run_lc033a import PREV, read_csv, train
from scripts.run_lc041a import ARCHIVES, deployment, prepare
from scripts.run_lc042a import BASE as ACCEPTED_41, DEST as PARENT
from scripts.stats_lc041a import CONTROLS, EXTREME, checked
from scripts.stats_lc042a import UJ, references, tables

LAST = Path("reports/LC-043A")
BASE = "3e823a7059840bbcf57579531826740b5872d5d6"
ACCEPTED_42 = "06cf336a6706817a3de9fae6afe316a9b0323393"
ARM = "BJ-LS"
CAP = 10800
DEST = Path("reports/LC-044A")
FREEZE = DEST/"freeze.json"
COMPARATORS = ("BJ-L","BJ-LH","BJ-R","BJ")


def controls():
    data = references()
    assets = read(PREV/"assets.json")["records"]["val"]
    rows = read_csv(PARENT/"per_image.csv")
    assert len(rows) == 3500
    for arm in ("BJ-L","BJ-I"):
        data[arm] = checked(read_csv(PARENT/arm/"per_image.csv"),assets)
    for arm,group in data.items():
        assert checked([r for r in rows if r["arm"] == arm],assets) == group
    prior = read_csv(LAST/"per_image.csv")
    assert len(prior) == 4000
    data["BJ-LH"] = checked(read_csv(LAST/"native_per_image.csv"),assets)
    for arm,group in data.items():
        assert checked([r for r in prior if r["arm"] == arm],assets) == group
    return data


def comparisons(data, frozen):
    result = tables(data,frozen,arms=(ARM,),cells=(ARM,*COMPARATORS),controls=COMPARATORS,contrasts={})
    del result["factorial_effects"]
    assert len(result["paired_bootstrap"]) == 28 and len(result["paired_deltas"]) == 2000
    return result


def plan(info):
    parent = read(PARENT/"freeze.json")
    assert info["train_exposure"] == parent["train_exposure"] and info["gates"] == parent["gates"]
    actual = [r for r in read_csv(PARENT/"training/epochs.csv") if r["arm"]=="BJ-L"]
    fields = {"padding_pixels":"padding_pixels","overflow":"overflow_gt","sampled_gt":"sampled_gt",
              "valid_pixels":"valid_crop_pixels","epoch":"epoch","image_sha":"image_order_sha256",
              "crop_sha":"crop_order_sha256","learning_rates_sha256":"learning_rates_sha256"}
    for e,r in zip(info["train_exposure"],actual,strict=True):
        assert all(str(e[v]) == r[k] for k,v in fields.items())
    original = parent["plans"]["BJ-L"]
    cfg = original["config"] | {ABLATION:ARM}
    assert cfg == read(PREV/"freeze.json")["plans"]["BJ"]["config"] | {ABLATION:ARM}
    seed_all(42)
    joint = make_model(cfg,initialize=True).eval()
    assert state_sha(joint) == original["initial_sha256"] == info["original_bj"]
    assert json_digest(torch.get_rng_state().tolist()) == original["rng_sha256"]
    assert not joint.density.weight.count_nonzero()
    opt = optimizer_for(joint,cfg)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == original["optimizer_tensors"]
    assert set(ids) == {id(p) for p in joint.parameters() if p.requires_grad}
    assert sum(p.numel() for p in joint.parameters() if p.requires_grad) == 1639451
    recipe = original | dict(config=cfg,config_sha256=json_digest(cfg),count_residual="scheduled_empty_log_positive")
    motion = [r for r in read_csv(PARENT/"mass_trajectory.csv") if r["arm"]=="BJ-L"]
    assert [int(r["epoch"]) for r in motion] == list(range(1,81))
    recipe["bj_l_prefix"] = [[float(r["loss"]),float(m["predicted"])/3109]
                              for r,m in zip(actual[:40],motion[:40],strict=True)]
    info["alpha"] = [empty_alpha(e) for e in range(1,81)]
    info["prefix_guard"] = dict(rtol=.01,atol=1e-6,epochs=40)
    _, proof = deployment(joint,recipe)
    assert proof == original["pruning"] and len(proof["removed"]) == 6 and ABLATION not in proof["config"]
    info.update(plans={ARM:recipe}, order=[ARM], secondary=parent["secondary"], aspirational_mae_below=80)
    data = controls()
    null = comparisons(data | {ARM:data["BJ-L"]},info)
    assert all(r["low"] == r["high"] == r["delta"] == 0 for r in null["paired_bootstrap"] if r["contrast"].endswith("BJ-L"))
    print("BJ-LS initialization, RNG, optimizer, deployment, 80 exposure traces and historical contrasts verified")
    return info


def freeze():
    rev = git("rev-parse","HEAD")
    assert git("rev-parse","HEAD^") == BASE and not git("status","--porcelain") and not FREEZE.exists()
    archives = ARCHIVES | {"041A":ACCEPTED_41,"042A":ACCEPTED_42,"043A":BASE}
    for stage,sha in archives.items():
        git("merge-base","--is-ancestor",sha,BASE)
        assert not git("diff","--name-only",sha,"--","reports/LC-"+stage)
    tests = DEST/"tests.txt"
    log = tests.read_text()
    assert re.search(r"\b573 passed",log) and "fingerprints are byte identical" in log
    assert all(f"{s} {n} IDs/images/annotations/GT verified" in log for s,n in (("train",3109),("val",500)))
    info = plan(prepare())
    assert log.count(info["assets"]["sha256"]) == 2
    paths = [Path(n) for n in git("ls-files","src","scripts").splitlines() if n.endswith(".py")]
    paths += [tests,DEST/"protocol.md",Path("tests/test_lc044a.py"),Path("scripts/worker_lc044a.sh"),
              *CONTROLS.values(),UJ,PREV/"training/epochs.csv",Path("reports/LC-041A/per_image.csv")]
    paths += [Path("reports/LC-"+stage)/"freeze.json" for stage in archives]
    paths += [PARENT/n for n in ("per_image.csv","BJ-I/per_image.csv","BJ-L/per_image.csv","evidence.json",
              "training/epochs.csv","step_components.csv.gz","mass_trajectory.csv")]
    paths += [LAST/n for n in ("per_image.csv","native_per_image.csv","evidence.json","mass_trajectory.csv")]
    paths += [PARENT/"training/updates.csv",PARENT/"training/density_updates.csv"]
    table(DEST/"schedule.csv",[dict(epoch=e,alpha=a,first_step=389*(e-1)+1,last_step=389*e)
                               for e,a in enumerate(info["alpha"],1)])
    paths.append(DEST/"schedule.csv")
    memory = memory_preflight()
    assert memory["free_bytes"] >= 12*2**30
    write_json(FREEZE, info | dict(base=BASE,issue=145,implementation_commit=rev,archives=archives,
        tests=evidence_ref(tests), sources={str(p):evidence_ref(p) for p in paths}, torch=torch.__version__,
        budget_seconds=CAP,max_updates=31120,crops=248720,attempts=1,memory=memory,min_gib=12,
        validation_model_images=500,hidden_test_model_images=0,excluded_ids=EXTREME,bootstrap=dict(draws=2000,seed=2000)))


def prune(run,model,recipe):
    single,proof = deployment(model,recipe)
    path = run/"BJ-LS-density.pt"
    torch.save(single.state_dict(),path)
    write_json(run/"deployment.json",proof | {"export":evidence_ref(path)})
    return single,recipe["deployment_config"]


if __name__ == "__main__":
    torch.set_num_threads(2)
    phase = sys.argv[1]
    if phase == "freeze":
        freeze()
    elif phase == "train":
        train(Path(sys.argv[2]),freeze_path=FREEZE,arm=ARM,cap=CAP)
    elif phase == "eval":
        infer(Path(sys.argv[2]),freeze_path=FREEZE,arm=ARM,cap=CAP,prune=prune)
    else:
        raise ValueError(phase)
