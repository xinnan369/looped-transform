"""R2 immutable CPU registration. Input selection is never a function of validation/test results."""
from pathlib import Path
import argparse, json,hashlib
import torch
from loopcrowd.calibration import json_digest
from loopcrowd.experiment import state_sha
from loopcrowd.lc056a import KEY,ARMS,PARENT,recipe,DATASETS
from loopcrowd.training import optimizer_for
from scripts.prepare_lc054a import DS,TRIG,SIZES,bind_data,git,ref,load,csvrows,need,write
from scripts.prepare_lc055a import historical, manifest, newplan as parent_plan, controls, STEPS,N,DOM,weight_binding
from scripts.prepare_lc047a import nw_assets,read_manifest,PREV
from scripts.run_lc030a import dataset_assets,BY_TAG
from scripts.run_lc038a import init
from scripts.eval_lc028a import deploy,parity,POINT_KEYS
from scripts.lc056a_trace import replay
from loopcrowd.lc055a_loss import KEY as OLDKEY
BASE="acab7cfd0dbf5bb6c83f6305ec898b8376998a13"
BRANCH="codex/lc056a-scale-sampling-adaptive-count"
DEST=Path("reports/LC-056A")
FREEZE=DEST/"freeze.json"
INPUT=Path.home()/"loopcrowd-lc056a-cpu-binding.json"
ROOT=Path.home()/"loopcrowd-lc056a-run-01"
ORDER=tuple((d,a) for d in DS for a in ARMS)
CAP=64800
BOUNDS={"shanghai":21600,"NWPU_each":10800,"aggregate":CAP}
def files():
    return sorted([*Path("src/loopcrowd").glob("lc056a*.py"),*Path("scripts").glob("*lc056a*.py"),*Path("scripts").glob("*lc056a*.sh"),*Path("tests").glob("test_lc056a*.py"),DEST/"protocol.md",DEST/"tests.txt"])
def newplan(ds,arm):
    p=parent_plan(ds,PARENT[arm]);c={k:v for k,v in p["config"].items() if k!=OLDKEY}
    c[KEY]={"arm":arm,"dataset":DOM[ds]};recipe(c)
    return p|dict(config=c,config_sha256=json_digest(c))
def training_cell(ds,arm):
    h=historical(ds);p=newplan(ds,arm)
    k=arm[-1];p["train_exposure"]=load(FREEZE)["exposures"][ds][k]["trace"]
    return {k:h[k] for k in ("train_exposure","derived_manifest","density_tertiles","weights")}|{"plans":{arm:p}}
def anchors():
    return {str(p):ref(p) for p in [Path("reports")/("LC-"+s+"A")/n for s,n in
        (("054","per_image.csv"),("054","freeze.json"),("055","per_image.csv"),("055","resources.csv"),("055","evidence.json"),("055","freeze.json"),("055","publication.json"),("040","freeze.json"),("047","freeze.json"))]}
def bind_cpu():
    need(not torch.cuda.is_initialized(),"CPU only")
    f=load("reports/LC-055A/freeze.json"); ev=load("reports/LC-055A/evidence.json")
    for p in ("per_image.csv","resources.csv"):need(ref(Path("reports/LC-055A")/p)==ev["files"][p],"inherited controls changed")
    need(len(csvrows("reports/LC-055A/per_image.csv"))==5988 and len(controls())==12,"parent comparison coverage")
    weight=weight_binding();need(weight==f["weights"],"cached weight changed")
    states={};training={};exposures={};_,evdata=bind_data();need(evdata==f["evaluation"],"public evaluation binding changed")
    for ds in DS:
        h=historical(ds);m=manifest(ds);need(ref(m)==h["derived_manifest"]==f["training"][ds]["manifest"],"train manifest")
        if ds=="NWPU":
            nw_assets(load(PREV/"freeze.json"))
            recs=read_manifest(m,splits=("train",),preserve_order=True)
        else:
            bind=dataset_assets(BY_TAG[ds],load(BY_TAG[ds].prior/"freeze.json"))
            recs=read_manifest(m,splits=("train",))
            need([r.image_id for r in recs]==[r.image_id for r in bind],"bound records/order mismatch")
        need(len(recs)==N[ds] and all(r.split=="train" for r in recs),"training cohort")
        if ds=="SHA":need("train/IMG_121" not in {r.image_id for r in recs},"excluded duplicate reintroduced")
        training[ds]=f["training"][ds]
        cfg=newplan(ds,ARMS[0])["config"];exposures[ds]={}
        for kind in ("S","D","A"):
            result=replay(recs,cfg,h["train_exposure"],kind);exposures[ds][kind]=result
            print("PASS",ds,kind,"E80 exposure; changed exposures",sum(v["changed"] for v in result["interventions"]),flush=True)
        core=h["plans"]["BJ-P"];bm,br=init(core["config"])
        for arm in ARMS:
            p=newplan(ds,arm);cfg=p["config"];m2,rng=init(cfg)
            need(state_sha(m2)==state_sha(bm)==core["initial_sha256"] and torch.equal(rng,br),"initial model/RNG")
            opt=optimizer_for(m2,cfg);ids=[id(x) for group in opt.param_groups for x in group["params"]]
            need(len(ids)==len(set(ids)) and set(ids)=={id(v) for v in m2.parameters() if v.requires_grad},"optimizer")
            dm=deploy(m2,p["deployment_config"]);parity(m2,dm,p["deployment_config"])
            need(sum(v.numel() for v in m2.parameters())==1639451 and sum(v.numel() for v in dm.parameters())==1637505,"parameter or graph change")
            states[ds+"/"+arm]=dict(config=cfg,config_sha256=p["config_sha256"],initial_sha256=state_sha(m2),initial_deployment_sha256=state_sha(dm),
                rng_sha256=json_digest(rng.tolist()),parent=PARENT[arm],removed=sorted(POINT_KEYS))
        print("PASS CPU",ds,len(recs),4*80*STEPS[ds],flush=True)
    need(len(states)==12 and sum(80*STEPS[d] for d,_ in ORDER)==152640 and not torch.cuda.is_initialized(),"scope")
    return dict(training=training,evaluation=evdata,init=states,exposures=exposures,weights=weight,anchors=anchors(),cpu_only=True)
def emit():
    data=load(INPUT);need(data["anchors"]==anchors() and len(data["init"])==12 and data["cpu_only"],"stale binding")
    git("merge-base","--is-ancestor",BASE,"HEAD");need(git("branch","--show-current")==BRANCH and git("rev-parse","HEAD^")==BASE,"stack")
    need(not git("status","--porcelain","--untracked-files=no") and not FREEZE.exists(),"dirty tree or existing freeze")
    need(set(git("diff","--name-only",BASE,"HEAD").splitlines())==set(map(str,files())),"only R2 source and dossier permitted")
    need("passed" in (DEST/"tests.txt").read_text(),"missing test evidence")
    for d,a in ORDER:need(newplan(d,a)["config_sha256"]==data["init"][d+"/"+a]["config_sha256"],"stale config")
    write(FREEZE,dict(status="PASS_CPU_FREEZE",version="R2",issue=169,prior_review=6510908890,base=BASE,
        first_state="No LC-056A worktree, local or remote branch, matching WSL runtime, active worker or PR before R2; no prior freeze.",
        amendment="Owner 2026-12-26 07:43:49 +08:00: SHA E80 x4 once, same fixed test protocols. If no full native512 MAE <70 hold SHB/NWPU; no tuning or repeat.",
        implementation_commit=git("rev-parse","HEAD"),cpu_receipt_sha256=ref(INPUT)["sha256"],torch=torch.__version__,cuda_build=torch.version.cuda,
        order=[d+"/"+a for d,a in ORDER],budgets_seconds=BOUNDS,scheduled_epochs=960,scheduled_updates=152640,
        source_hashes={str(p):ref(p) for p in files()},inference_counts=dict(native512=3992,adaptive=3992,actual1024=2016,exact_reuse=1976),
        bootstrap_replicates=2000,bootstrap_seed=2000,seed=42,**data))
if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    if sys.argv[1:]==["bind"]:write(INPUT,bind_cpu());print("PASS COMPLETE TWELVE-WAY CPU BIND",flush=True)
    elif sys.argv[1:]==["freeze"]:emit()
    else:raise ValueError("use bind or freeze")
