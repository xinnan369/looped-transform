"""Bind LC-038A seeds and replay ShanghaiTech controls without GPU evaluation."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from loopcrowd.calibration import json_digest
from loopcrowd.experiment import BJ_REPLICA, PROGRESSIVE_AUX, state_sha, write_json, read_config
from loopcrowd.training import optimizer_for
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.density_regression import FIELDS
from scripts.eval_lc028a import deploy, parity, POINT_KEYS
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc021a import EXPOSURE
from scripts.run_lc038a import init, trajectory, METRICS
from scripts.run_lc040a import DATASETS, rows
from scripts.prepare_lc048a import verify
from scripts.stats_lc047a import panels, historical, density_bin
from scripts.eval_lc032a import aggregate

DEST=Path("reports/LC-052A")
FREEZE=DEST/"freeze.json"
OLD=Path("reports/LC-038A")
REF=Path("reports/LC-040A")
ARMS=("BJ-P43","BJ-P44")
ORDER=[ds.tag+"-"+a for ds in DATASETS for a in ARMS]


def aligned(tag,bounds,fresh):
    prior=historical(tag)
    data={a+"42":prior[a] for a in ("BJ-P","UJ-P","BJ","UJ")}
    old=rows(OLD/tag/"per_image.csv")
    assert len(old)==6*len(prior["BJ"])
    for r in old:
        if r["seed"]=="42":
            continue
        x=r|dict(official_gt=r["original_gt"],gt=r["cleaned_gt"],
                 group=density_bin(int(r["cleaned_gt"])*1e6/(int(r["width"])*int(r["height"])),bounds))
        data.setdefault(r["arm"]+r["seed"],[]).append(x)
    result=panels(tag,data|fresh,bounds)
    for r in old:
        k=r["arm"]+r["seed"]
        if k.endswith("42"):
            x=next(t for t in result[k] if t["image_id"]==r["image_id"])
            assert all(float(r[m])==x[m] for m in ("width","height","tiles","original_gt","cleaned_gt","predicted","game0","game1","game2","game3"))
    return result


def history(ds,arm,p,f):
    root=OLD/ds.tag/"training"
    seal=read(root/"sealed.json")[arm]
    def unpack(name):
        raw=gzip.decompress((root/arm/(name+".json.gz")).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==seal[name]["sha256"]
        return json.loads(raw)
    m=unpack("run_manifest")
    assert m["data"]["sha256"]==f["derived_manifest"]["sha256"]
    assert m["initial_state_sha256"]==p["initial_sha256"] and m["config"]==p["config"]
    assert m["config_sha256"]==seal["config_sha256"]==json_digest(p["config"])
    assert m["weight_initialization"]["sha256"]==f["weights"]["sha256"]
    assert m["completed_epochs"]==seal["epoch"]==80 and m["global_step"]==80*ds.steps
    h=unpack("history")
    prefix=[]
    for item,e in zip(h,p["train_exposure"],strict=True):
        assert all(item[k]==e[k] for k in EXPOSURE) and item["epoch"]==e["epoch"]
        assert json_digest(item["learning_rates"])==e["learning_rates_sha256"]
        assert item["crops"]==ds.train_images and item["optimizer_updates"]==ds.steps
        mass=np.asarray(item["density_updates"])[:,FIELDS.index("density_final_predicted_mass")].mean()
        prefix.append([item["loss"],float(mass)])
    assert len(h)==80 and np.isfinite(prefix).all()
    return prefix[:40]


def build(ds,old,p,base,train,f):
    cfg=p["config"]|{BJ_REPLICA:ds.name}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"recipe.json"
        write_json(path,cfg)
        assert read_config(path)==cfg
    original={k:v for k,v in base["config"].items() if k!=PROGRESSIVE_AUX}
    assert original|dict(seed=cfg["seed"],density_seed_replication=True)==p["config"]
    model,rng=init(cfg)
    assert state_sha(model)==p["initial_sha256"] and json_digest(rng.tolist())==p["rng_sha256"]
    assert len(model.blocks)==1 and model.shared and model.loops==4 and not model.shifted
    assert trajectory(train,ds,cfg)==p["train_exposure"]
    prefix=history(ds,old,p,f)
    ids=[id(x) for g in optimizer_for(model,cfg).param_groups for x in g["params"]]
    assert len(ids)==len(set(ids)) and set(ids)=={id(x) for x in model.parameters() if x.requires_grad}
    dc=p["deployment_config"]
    assert dc==base["deployment_config"]|dict(seed=cfg["seed"])
    single=deploy(model,dc)
    assert sum(x.numel() for x in model.parameters())==1639451
    assert sum(x.numel() for x in single.parameters())==1637505
    assert forward_costs(single,torch.zeros(1,3,512,512))["dense_flops"]==40364195840
    print(ds.tag,old,"initial state, RNG, 80 exposures, 40 prefix references and optimizer PASS",flush=True)
    # run_arms forwards matched loss/mass pairs via the existing uj_prefix field.
    return p|dict(config=cfg,config_sha256=json_digest(cfg),uj_prefix=prefix,prefix_source=old,
        deployment_initial_sha256=state_sha(single),deployment_config_sha256=json_digest(dc),
        optimizer_tensors=len(ids),removed=sorted(POINT_KEYS),synthetic=parity(model,single,dc),
        deployment_flops=40364195840,core=state_sha(model.blocks[0]))


def prepare():
    result={}
    for n in ("037","038","040","046","047","051"):
        root=Path("reports/LC-"+n+"A")
        files=read(root/"evidence.json")["files"]
        assert all(evidence_ref(root/k)==v for k,v in files.items())
        print(n,len(files),"archive files verified",flush=True)
    for ds in DATASETS:
        tag=ds.tag
        f=read(REF/"freeze.json")["datasets"][tag]
        prior=read(OLD/"freeze.json")["datasets"][tag]
        assert f["derived_manifest"]==prior["derived_manifest"] and f["assets"]==prior["assets"]
        assert f["density_tertiles"]==prior["density_tertiles"]
        if tag=="SHA":
            assert f["derived_manifest"]["sha256"]=="2164e89204b8d76d724ff87921d342a1b1ce0a1b6d5633ea00a9e76c7c122d3b"
        train,cohort=verify(ds,f)
        base=f["plans"]["BJ-P"]
        model,rng=init(base["config"])
        assert state_sha(model)==base["initial_sha256"]==prior["legacy_initialization"]["BJ"]["initial_sha256"]
        assert json_digest(rng.tolist())==base["rng_sha256"]==prior["legacy_initialization"]["BJ"]["rng_sha256"]
        assert trajectory(train,ds,base["config"])==f["train_exposure"]==prior["train_exposure"]
        plans={}
        for a in ARMS:
            k=a.replace("-P","")
            p=prior["plans"][k]
            assert p["train_exposure"]==prior["plans"]["U"+k[1:]]["train_exposure"]
            plans[a]=build(ds,k,p,base,train,f)
        assert len({state_sha(model.blocks[0]),*(p["core"] for p in plans.values())})==3
        data=aligned(tag,f["density_tertiles"],{})
        assert {x["image_id"]:(x["width"],x["height"],x["original_gt"],x["cleaned_gt"]) for x in data["BJ42"]}=={
            r.image_id:(r.image_width,r.image_height,len(gt),len(r.points)) for r,gt in cohort}
        metrics={k:aggregate(v,len(v)) for k,v in data.items()}
        for r in rows(OLD/"seed_metrics.csv"):
            if r["dataset"]==tag and r["group"]=="all":
                assert all(abs(float(r[m])-metrics[r["arm"]+r["seed"]][m])<1e-10 for m in METRICS)
        gates={r["metric"]:float(r["mean"]) for r in rows(OLD/"seed_summary.csv")
               if r["dataset"]==tag and r["group"]=="all" and r["series"]=="BJ" and r["metric"] in ("mae","rmse","game3")}
        assert len(gates)==3
        print(tag,gates,"controls verified",flush=True)
        result[tag]=f|dict(plans=plans,controls=metrics,gates=gates,control_digest=json_digest(data),
                           original_init=base["initial_sha256"])
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    plans=prepare()
    write_json(Path("../lc052a-plans.json"),plans)
    print("Plan digest",json_digest(plans))
