"""LC-054A CPU binding. Reopen only official Shanghai test and public NWPU val files."""
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from loopcrowd.benchmark import in_frame
from loopcrowd.calibration import json_digest
from loopcrowd.datasets import _shanghai_points
from loopcrowd.experiment import state_sha
from scripts.eval_lc028a import POINT_KEYS, deploy
from scripts.eval_lc039a import layout
from scripts.nwpu_lc032a import points_for
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc030a import block_hashes

BASE = "6b8f94771fa288bdf336499836875acdfba66766"
DEST = Path("reports/LC-054A")
SOURCES = {"LC-039A": "ae94b14d9dcd63dbb4dc1045fa0268369c7b16b9",
           "LC-040A": "1ae02b7783b0d11cfa23d7af08fe623dad3c031d",
           "LC-046A": "2ab491b2c772319150b5738c318a9be453792bf2",
           "LC-047A": "62306f3b62a82e7420738d35897bb5c600257a6b",
           "LC-052A": "609064df3bb0b2d637fdab54682368e20d2f1330",
           "LC-053A": BASE}
DS = ("SHA","SHB","NWPU")
ARMS = ("BJ-P","UJ-P")
SIZES = {"SHA":182,"SHB":316,"NWPU":500}
TRIG = {"SHA":182,"SHB":316,"NWPU":6}
CELLS = [(d,a,s) for d in DS for s in ((42,) if d=="NWPU" else (42,43,44)) for a in ARMS]
EXPECTED = {"SHA":(73.13476,72.72632),"SHB":(11.01399,11.51860),"NWPU":(100.03553,85.85895)}
PARAMS = {"BJ-P":1637505,"UJ-P":2969793}
WARMUP = 5
CAP = 5400
COMPARE = ("predicted","game0","game1","game2","game3")

def need(x,msg):
    if not x: raise ValueError(msg)

@lru_cache(maxsize=32)
def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def write(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def ref(p):
    p=Path(p)
    with p.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    return {"bytes":p.stat().st_size,"sha256":digest}

def csvrows(p):
    with Path(p).open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))

def writecsv(p, rows, fields=None):
    if not rows and not fields: raise ValueError("empty untyped table")
    with Path(p).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)

def git(*args):
    return subprocess.check_output(["git",*map(str,args)],text=True).strip()

def adaptive(w,h):
    need(type(w) is int and type(h) is int and min(w,h)>0,"invalid source dimensions")
    return 1024 if max(w,h)<=1024 else 512

def source_for(ds,arm,seed):
    if ds=="NWPU": code="047"; label=arm
    elif seed==42: code="040" if arm=="BJ-P" else "046"; label=arm
    else: code="052" if arm=="BJ-P" else "053"; label=arm+str(seed)
    stage=Path("reports/LC-"+code+"A")
    plan=load(stage/"freeze.json")["datasets"][ds]
    name=ds+"-"+label
    if code in ("040","046"):
        d=load(stage/"sealed_deployments.json")[ds]; subset=stage/ds
    elif code=="047":
        d=load(stage/"sealed_deployments.json")[name]; subset=stage/name
    else:
        d=load(stage/name/"deployment.json"); subset=stage/name
    seal=load(subset/"training/sealed.json")[label]
    need(set(seal)-set(d["trained"])=={"seconds","free_bytes_before_arm"} and
         all(k in seal and seal[k]==v for k,v in d["trained"].items()),"archive seal mismatch "+name)
    return code,label,plan,d,seal

def restore(ds,arm,seed):
    code,label,plan,d,seal=source_for(ds,arm,seed)
    recipe=plan["plans"][label]; cfg=recipe["config"]; dc=recipe["deployment_config"]
    s={"epoch":80,"ema_step":{"SHA":3040,"SHB":4000,"NWPU":31120}[ds]}
    need(seal["epoch"]==s["epoch"] and seal["ema_step"]==s["ema_step"] and cfg["epochs"]==80 and
         cfg["seed"]==seed and cfg["precision"]=="bf16" and cfg["tile_overlap"]==128 and cfg["tile_size"]==512,"E80 config mismatch")
    need(seal["config_sha256"]==json_digest(cfg) and d["config_sha256"]==json_digest(dc),"config digest")
    source=Path(seal["checkpoint_path"])
    need(source.is_file(),"required checkpoint is absent: "+str(source))
    full,_=reconstruct({"path":str(source),"config_sha256":seal["config_sha256"],**s,**seal["checkpoint"]},
                       cfg,plan["derived_manifest"]["sha256"],seal["training_commit"],s,require_validation=False)
    need(state_sha(full)==seal["model_state_sha256"],"EMA/live BN source state")
    model=deploy(full,dc).eval()
    need(state_sha(model)==d["deployment_state_sha256"] and sorted(POINT_KEYS)==sorted(d["removed"]),"pruned deployment")
    n=sum(v.numel() for v in model.parameters())
    need(n==PARAMS[arm] and model.loops==4 and model.shared==(arm=="BJ-P"),"deployed architecture")
    core=block_hashes(model)
    if arm=="UJ-P":
        need(len(core)==len(set(core))==4 and len({id(x) for x in model.blocks})==4,"UJ cores not independent")
        if "trained_ema_core_sha256" in d: need(d["trained_ema_core_sha256"]==core,"independent core archive differs")
    fact=dict(stage="LC-"+code+"A",label=label,checkpoint=seal["checkpoint"],file=source.name,
              training_manifest=plan["derived_manifest"],training_commit=seal["training_commit"],epoch=80,
              ema_step=s["ema_step"],ema_live_bn_sha256=seal["model_state_sha256"],deployment_sha256=state_sha(model),
              config_sha256=seal["config_sha256"],deployment_config_sha256=json_digest(dc),removed=sorted(POINT_KEYS),
              core_sha256=core,deployment_parameters=n)
    return model,fact

def history():
    store={}
    for tag in ("047","053"):
        stage=Path("reports/LC-"+tag+"A"); path=stage/"per_image.csv"
        need(ref(path)==load(stage/"evidence.json")["files"]["per_image.csv"],"archived historical rows")
        for r in csvrows(path):
            ds,arm=r["dataset"],r["arm"]
            if arm not in ARMS or (ds=="NWPU")!=(tag=="047"): continue
            cell=(ds,arm,int(r.get("seed",42)))
            if cell not in CELLS: continue
            key=r["image_id"]; by=store.setdefault(cell,{})
            need(key not in by,"duplicate historical ID")
            by[key]={k:int(r[k]) for k in ("width","height","tiles","original_gt","cleaned_gt")}
            by[key].update({k:float(r[k]) for k in COMPARE})
    need(set(store)==set(CELLS) and sum(map(len,store.values()))==3988,"historical coverage")
    for ds in DS:
        for i,arm in enumerate(ARMS):
            maes=[]
            for (d,a,sd),rows in store.items():
                if (d,a)!=(ds,arm):continue
                need(len(rows)==SIZES[ds],"subcohort mismatch")
                maes.append(np.mean([abs(v["predicted"]-v["original_gt"]) for v in rows.values()]))
            need(abs(float(np.mean(maes))-EXPECTED[ds][i])<=0.000005000001,"archived means")
    return store

def geometry_only():
    ledger=load(Path("reports/LC-037A/freeze.json"))["cohort"]
    out={}
    for ds in DS:
        items=[]; ids=set()
        for key,path,w,h,*_ in ledger[ds]:
            need(key not in ids, "duplicate native ID"); ids.add(key)
            p=Path(path)
            if ds=="NWPU" and os.environ.get("LC054A_NWPU_VAL_ROOT"):
                p=Path(os.environ["LC054A_NWPU_VAL_ROOT"])/p.parent.name/p.name
            with Image.open(p) as im: need(im.size==(w,h),"native header mismatch "+key)
            items.append((key,p,w,h))
        need(len(items)==SIZES[ds] and sum(adaptive(w,h)==1024 for _,_,w,h in items)==TRIG[ds],"unexpected trigger counts "+ds)
        out[ds]=items
        print("PASS headers",ds,len(items),"trigger",TRIG[ds],flush=True)
    need("test/IMG_98" in {r[0] for r in out["SHA"]},"SHA test duplicate retained")
    return out

def bind_data():
    # Complete all three geometry checks before opening the first annotation or computing any GT stratum.
    geometry=geometry_only(); nw=load(Path("reports/LC-032A/assets.json"))
    legacy=load(Path("reports/LC-040A/freeze.json"))["datasets"]
    training=legacy["SHA"]["assets"]["train"]; official=legacy["SHA"]["assets"]["test"]
    held=next(r for r in official if r["id"]=="test/IMG_98")["image_sha256"]
    need(legacy["SHA"]["train_images"]==len(training)==299 and not any(r["image_sha256"]==held for r in training),"duplicate SHA training image is not excluded")
    frozen={}; out={}
    for ds in DS:
        group={}; seq=[]; data=geometry[ds]
        if ds=="NWPU":
            root=data[0][1].parent.parent
            need(ref(root/"val.txt")==nw["splits"]["val"],"public val split checksum")
            assets={r["id"]:r for r in nw["records"]["val"]}
            z=ZipFile(root/"jsons.zip")
        else:
            assets={r["id"]:r for r in legacy[ds]["assets"]["test"]}
            z=None
        try:
            need(set(assets)=={r[0] for r in data},"public identity ledger mismatch")
            for key,ip,w,h in data:
                r=assets[key]; rawhash=ref(ip)
                if z:
                    need(ip.parent.name+"/"+ip.name==r["path"] and rawhash==r["image"],"NWPU val image digest")
                    bs=z.read(key+".json"); ann={"bytes":len(bs),"sha256":hashlib.sha256(bs).hexdigest()}
                    need(ann==r["annotation"],"public val annotation digest")
                    pts=points_for(bs,key)
                else:
                    ap=ip.parent.parent/"ground_truth"/("GT_"+ip.stem+".mat")
                    ann=ref(ap); need(rawhash["sha256"]==r["image_sha256"] and ann["sha256"]==r["annotation_sha256"],"Shanghai image/annotation digests "+key)
                    pts=_shanghai_points(ap)
                pts=np.asarray(pts,dtype=np.float64).reshape(-1,2)
                clean=pts[in_frame(pts,w,h)]
                need(len(pts)==r["original_gt"] and len(clean)==r["cleaned_gt"] and (w,h)==(r["width"],r["height"]),"annotation audit "+key)
                seq.append((key,ip,w,h,len(pts),clean))
                group[key]=[w,h,adaptive(w,h),rawhash,ann,len(pts),len(clean),hashlib.sha256(clean.astype("<f8").tobytes()).hexdigest()]
        finally:
            if z:z.close()
        frozen[ds]={"identities":len(group),"image_and_annot_ledger_sha256":json_digest(group),
                    "trigger":sum(v[2]==1024 for v in group.values()),"tiles512":sum(len(layout(w,h,512)) for _,_,w,h in data),
                    "trigger_ids_sha256":json_digest(sorted(k for k,v in group.items() if v[2]==1024))}
        out[ds]=seq
        print("PASS input byte bindings",ds,len(seq),flush=True)
    return out,frozen

def cpu_probe(model,ds,arm,seed):
    with torch.inference_mode():
        x=torch.zeros(1,3,1024,1024)
        y=model(x)
        need(set(y)=={"density"} and y["density"].shape==(1,1,256,256) and torch.isfinite(y["density"]).all() and (y["density"]>=0).all(),"1024 CPU final output")
        return {"cell":f"{ds}/{arm}/{seed}","device":"cpu","dtype":"fp32","input":[1,3,1024,1024],"output":[1,1,256,256]}

def prepare():
    git("merge-base","--is-ancestor",BASE,"HEAD")
    need(git("branch","--show-current")=="codex/lc054a-adaptive-tiling","wrong worktree")
    versions={}
    for stage,sha in SOURCES.items():
        git("merge-base","--is-ancestor",sha,BASE)
        need(not git("diff","--name-only",sha,BASE,"--","reports/"+stage),"ancestor report was changed "+stage)
        versions[stage]=sha
    data,assets=bind_data(); historical=history()
    trained={}; probes=[]
    for ds,arm,seed in CELLS:
        m,proof=restore(ds,arm,seed)
        if ds=="SHA" and seed==42:probes.append(cpu_probe(m,ds,arm,seed))
        trained["/".join((ds,arm,str(seed)))]=proof
        for row in data[ds]:
            k,_,w,h,gt,pts=row; hrow=historical[(ds,arm,seed)][k]
            need([w,h,gt,len(pts),len(layout(w,h,512))]==[hrow[n] for n in ("width","height","original_gt","cleaned_gt","tiles")],"reference binding "+k)
        print("PASS",ds,arm,seed,proof["checkpoint"]["sha256"][:12],flush=True)
    sch=sum(SIZES[d] for d,_,_ in CELLS); trig=sum(TRIG[d] for d,_,_ in CELLS)
    need((sch,trig,sch-trig)==(3988,3000,988),"coverage")
    paths=[str(p) for p in (Path(__file__).parent).glob("*lc054a*.py")]
    paths=[str(Path("scripts")/Path(p).name) for p in paths]+["tests/test_lc054a.py","reports/LC-054A/protocol.md","reports/LC-054A/tests.txt"]
    src={p:ref(p) for p in sorted(paths)}
    return dict(status="PASS_CPU_FREEZE",issue=165,base=BASE,implementation_commit=git("rev-parse","HEAD"),
        torch=torch.__version__,cuda_build=torch.version.cuda,numpy=np.__version__,seeds=[42,43,44],datasets=assets,
        sources=versions,source_file_hashes=src,states=trained,synthetic_cpu_1024=probes,baseline_images=sch,
        triggered_1024=trig,exact_reuses=sch-trig,forward_tiles512=sum(assets[d]["tiles512"] for d,_,_ in CELLS),
        forward_tiles1024=trig,order=[list(c) for c in CELLS],warmup_forwards_per_size_cell=WARMUP,
        wall_seconds_cap=CAP,min_free_gib=12,bootstrap_seed=2000,bootstrap_draws=2000,replay_atol=1e-4)

if __name__=="__main__":
    torch.set_num_threads(2)
    write(DEST/"freeze.json",prepare())
