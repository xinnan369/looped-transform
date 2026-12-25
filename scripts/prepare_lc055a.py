"""One CPU-only pre-registration of all nine groups; never reads a hidden split."""
from pathlib import Path
import argparse
import json
import torch
from loopcrowd.calibration import json_digest
from loopcrowd.experiment import PROGRESSIVE_AUX, MATRIX, state_sha
from loopcrowd.training import optimizer_for
from loopcrowd.lc055a_loss import KEY,ARMS,DATASETS,recipe
from scripts.prepare_lc054a import DS,TRIG,SIZES,COMPARE,bind_data,history,git,ref,load,csvrows,need,write
from scripts.run_lc054a import check_replay
from scripts.prepare_lc047a import nw_assets,exposure,read_manifest,PREV
from scripts.run_lc030a import dataset_assets,BY_TAG
from scripts.run_lc038a import init,trajectory
from scripts.run_lc021a import weight_binding
from scripts.eval_lc028a import deploy,parity,POINT_KEYS
BASE="8f877ecaf9856d7500eebbe080363c2c563e4c5e"
BRANCH="codex/lc055a-count-region-factorial"
DEST=Path("reports/LC-055A")
FREEZE=DEST/"freeze.json"
INPUT=Path.home()/"loopcrowd-lc055a-cpu-binding.json"
ROOT=Path.home()/"loopcrowd-lc055a-run-01"
ORDER=tuple((ds,arm) for ds in DS for arm in ARMS)
DOM=dict(zip(DS,DATASETS))
STEPS={"SHA":38,"SHB":50,"NWPU":389}
N={"SHA":299,"SHB":400,"NWPU":3109}
CAP=48600
DUE="2026-12-25T22:00:00+08:00"
BOUNDS={"shanghai":16200,"NWPU_each":10800,"aggregate":CAP}
ANCHORS=[Path("reports")/("LC-"+s+"A")/p for s,p in (("054","freeze.json"),("054","per_image.csv"),("054","resources.csv"),("054","evidence.json"),("053","freeze.json"),("053","per_image.csv"),("047","freeze.json"),("047","per_image.csv"),("040","freeze.json"),("032","freeze.json"),("032","assets.json"))]
def files():
    return sorted([*Path("src/loopcrowd").glob("lc055a*.py"),*Path("scripts").glob("*lc055a*.py"),*Path("scripts").glob("*lc055a*.sh"),*Path("tests").glob("test_lc055a*.py"),DEST/"protocol.md",DEST/"tests.txt"])
def historical(ds):
    return load(Path("reports")/("LC-047A" if ds=="NWPU" else "LC-040A")/"freeze.json")["datasets"][ds]
def manifest(ds):
    return Path(historical(ds)["manifest"]) if ds=="NWPU" else BY_TAG[ds].derived
def newplan(ds,arm):
    h=historical(ds);p=h["plans"]["BJ-P"]
    cfg={k:v for k,v in p["config"].items() if k not in (PROGRESSIVE_AUX,MATRIX)}
    cfg[KEY]={"dataset":DOM[ds],"arm":arm}
    need(recipe(cfg) is not None and cfg["seed"]==42 and not cfg.get("photometric"),"unfrozen recipe")
    return {k:v for k,v in p.items() if k not in ("uj_prefix","bj_l_prefix","origin")} | dict(config=cfg,config_sha256=json_digest(cfg))
def training_cell(ds,arm):
    h=historical(ds)
    return {k:h[k] for k in ("train_exposure","derived_manifest","density_tertiles","weights")} | {"plans":{arm:newplan(ds,arm)}}
def controls():
    archive=Path("reports/LC-054A");ev=load(archive/"evidence.json")
    need(ref(archive/"per_image.csv")==ev["files"]["per_image.csv"],"054 controls not sealed")
    old=history(); rows=[r for r in csvrows(archive/"per_image.csv") if r["seed"]=="42" and r["arm"] in ("BJ-P","UJ-P")]
    need(len(rows)==3992,"control coverage")
    maeret={}
    for ds in DS:
        for arm in ("BJ-P","UJ-P"):
            for proto in ("native512","adaptive"):
                rr=[r for r in rows if (r["dataset"],r["arm"],r["protocol"])==(ds,arm,proto)]
                need(len(rr)==len(set(r["id"] for r in rr))==SIZES[ds],"control IDs")
                need(set(r["id"] for r in rr)==set(old[(ds,arm,42)]),"missing original IDs")
                if proto=="native512":
                    for r in rr:
                        val={k:int(r[k]) for k in ("width","height","original_gt","cleaned_gt","tiles")}
                        val.update({k:float(r[k]) for k in COMPARE}); val["id"]=r["id"]
                        _,err=check_replay(val,old[(ds,arm,42)][r["id"]]);need(err<=0.001,"archived GAME drift")
                maeret["/".join((ds,arm,proto))]=sum(abs(float(r["predicted"])-int(r["original_gt"])) for r in rr)/len(rr)
    for ds,expected in zip(DS,((72.7735,71.0332),(10.5338,8.8465),(100.0355,100.0324))):
        for p,x in zip(("native512","adaptive"),expected):
            need(abs(maeret[ds+"/BJ-P/"+p]-x)<=.00005001,"displayed control mismatch")
    return maeret
def bind_cpu():
    need(not torch.cuda.is_initialized(),"CPU only")
    weight=weight_binding();states={};train={}; _,evals=bind_data()
    need(evals==load("reports/LC-054A/freeze.json")["datasets"],"previous geometry")
    ctrl=controls()
    for ds in DS:
        h=historical(ds);m=manifest(ds)
        need(ref(m)==h["derived_manifest"] and h["weights"]==weight,"train manifest or cached weight")
        if ds=="NWPU":
            nw_assets(load(PREV/"freeze.json"))
            recs=read_manifest(m,preserve_order=True)
            trace=list(exposure(recs,m.parent,newplan(ds,ARMS[0])["config"]|{"qp_lcu":False,"hqr":False},expected_steps=389,expected_warmup=1556))
        else:
            descriptor=BY_TAG[ds];old=load(descriptor.prior/"freeze.json")
            recs=dataset_assets(descriptor,old);trace=trajectory(recs,descriptor,newplan(ds,ARMS[0])["config"])
        need(len(recs)==N[ds] and len(trace)==80 and trace==h["train_exposure"],"crop/LR SHA mismatch "+ds)
        need("train/IMG_121" not in {r.image_id for r in recs} if ds=="SHA" else True,"duplicate SHA train")
        train[ds]=dict(manifest=ref(m),images=len(recs),epochs=80,updates=80*STEPS[ds],last_batch=len(recs)%8 or 8,
            crop_and_lr_trajectory_sha256=json_digest(trace),archived_source="LC-047A" if ds=="NWPU" else "LC-040A")
        base=h["plans"]["BJ-P"];am,arng=init(base["config"]);initial=state_sha(am)
        for arm in ARMS:
            p=newplan(ds,arm);cfg=p["config"];m2,rng=init(cfg);need(state_sha(m2)==base["initial_sha256"]==initial and torch.equal(rng,arng),"initial model/RNG")
            opt=optimizer_for(m2,cfg);ids=[id(v) for g in opt.param_groups for v in g["params"]]
            need(len(ids)==len(set(ids)) and set(ids)=={id(v) for v in m2.parameters() if v.requires_grad},"optimizer tensors")
            dp=deploy(m2,p["deployment_config"])
            need(sum(v.numel() for v in m2.parameters())==1639451 and sum(v.numel() for v in dp.parameters())==1637505,"joint or deployment dimensions")
            # All variants have byte-identical joint+deployment initializations, nevertheless verify each.
            parity(m2,dp,p["deployment_config"])
            states[ds+"/"+arm]=dict(config=cfg,config_sha256=p["config_sha256"],initial_sha256=initial,
                rng_sha256=json_digest(rng.tolist()),density_sha256=state_sha(m2,prefixes=("density.",)),optimizer_tensors=len(ids),
                training_parameters=1639451,deployment_parameters=1637505,initial_deployment_sha256=state_sha(dp),removed=sorted(POINT_KEYS))
            print("PASS CPU",ds,arm,N[ds],80*STEPS[ds],initial[:12],flush=True)
    need(len(states)==9 and sum(80*STEPS[d] for d,a in ORDER)==114480 and not torch.cuda.is_initialized(),"scope")
    return dict(training=train,evaluation=evals,init=states,baseline_seed42_mae=ctrl,weights=weight,anchors={str(p):ref(p) for p in ANCHORS},cpu_only=True)
def emit(input_path):
    data=load(input_path)
    for ds,arm in ORDER:
        entry=data["init"][ds+"/"+arm];c=newplan(ds,arm)["config"]
        need(c==entry["config"] and entry["config_sha256"]==json_digest(c) and recipe(c)=={"arm":arm,"dataset":DOM[ds]},"CPU registration became stale")
        entry["paired_training_manifest"]=data["training"][ds]["manifest"]["sha256"]
        entry["paired_crop_and_lr_trajectory"]=data["training"][ds]["crop_and_lr_trajectory_sha256"]
    need(data["anchors"]=={str(p):ref(p) for p in ANCHORS} and len(data["init"])==9,"CPU evidence")
    git("merge-base","--is-ancestor",BASE,"HEAD");need(git("branch","--show-current")==BRANCH,"stack")
    need(not git("status","--porcelain","--untracked-files=no"),"commit implementation before freezing")
    need(git("rev-parse","HEAD^")==BASE,"implementation must be single stacked child of the accepted archive")
    need(set(git("diff","--name-only",BASE,"HEAD").splitlines())==set(map(str,files())),"only new prescribed LC-055A source/test/protocol may change")
    for p in files(): git("ls-files","--error-unmatch",p)
    need(len(files())>=7 and "passed" in (DEST/"tests.txt").read_text(),"missing tests")
    need(not FREEZE.exists(),"refusing to overwrite a previously emitted freeze")
    write(FREEZE,dict(status="PASS_CPU_FREEZE",base=BASE,issue=167,prior_review=6506451522,not_before=DUE,
        implementation_commit=git("rev-parse","HEAD"),cpu_receipt_sha256=ref(input_path)["sha256"],torch=torch.__version__,cuda_build=torch.version.cuda,
        order=[d+"/"+a for d,a in ORDER],budgets_seconds=BOUNDS,scheduled_epochs=720,scheduled_updates=114480,
        source_hashes={str(p):ref(p) for p in files()},inference_counts=dict(native512=2994,adaptive=2994,actual1024=1512,exact_reuse=1482),
        bootstrap_replicates=2000,bootstrap_seed=2000,seed=42,**data))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=("bind","freeze"));ap.add_argument("--input",type=Path,default=INPUT);a=ap.parse_args()
    torch.set_num_threads(2)
    if a.mode=="bind":
        data=bind_cpu();write(a.input,data);print("PASS COMPLETE NINE-WAY CPU BIND",flush=True)
    else:emit(a.input)
