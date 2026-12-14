"""Bind LC-038A seeds and replay ShanghaiTech controls without GPU evaluation."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from loopcrowd.calibration import json_digest
from loopcrowd.experiment import UJ_REPLICA, UJ_PROGRESSIVE, state_sha, write_json, read_config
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

DEST=Path("reports/LC-053A")
FREEZE=DEST/"freeze.json"
OLD=Path("reports/LC-038A")
REF=Path("reports/LC-046A")
SHARED=Path("reports/LC-052A")
from scripts.run_lc030a import block_hashes
from scripts.prepare_lc052a import aligned as baseline, history
ARMS=("UJ-P43","UJ-P44")
ORDER=[ds.tag+"-"+a for ds in DATASETS for a in ARMS]


def aligned(tag,bounds,fresh):
    extra={k:[json.loads(line) for line in (SHARED/(tag+"-"+k)/"predictions.jsonl").read_text().splitlines()]
           for k in ("BJ-P43","BJ-P44")}
    return baseline(tag,bounds,extra|fresh)


def build(ds,old,p,base,train,f):
    cfg=p["config"]|{UJ_REPLICA:ds.name}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"recipe.json"
        write_json(path,cfg)
        assert read_config(path)==cfg
    original={k:v for k,v in base["config"].items() if k!=UJ_PROGRESSIVE}
    assert original|dict(seed=cfg["seed"],density_seed_replication=True)==p["config"]
    model,rng=init(cfg)
    assert state_sha(model)==p["initial_sha256"] and json_digest(rng.tolist())==p["rng_sha256"]
    assert len(model.blocks)==4 and not model.shared and model.loops==4 and not model.shifted
    shared=read(SHARED/"freeze.json")["datasets"][ds.tag]["plans"]["BJ-P"+old[-2:]]
    peer,stream=init(shared["config"])
    assert state_sha(peer)==shared["initial_sha256"] and torch.equal(rng,stream)
    assert shared["train_exposure"]==p["train_exposure"]
    assert shared["parameters"]==1639451 and shared["deployment_parameters"]==1637505 and shared["deployment_flops"]==40364195840
    assert {k:v for k,v in shared["config"].items() if k!="lc052a_bjp_dataset"}|{"variant":"unshared_4"}==p["config"]
    common=peer.state_dict()
    state=model.state_dict()
    assert all(torch.equal(v,state[k]) for k,v in common.items())
    assert all(k.startswith(("blocks.1.","blocks.2.","blocks.3.")) for k in state.keys()-common.keys())
    assert block_hashes(model)==p["block_core_sha256"] and block_hashes(peer)==block_hashes(model)[:1]
    assert len({v.untyped_storage().data_ptr() for v in model.parameters()})==len(list(model.parameters()))
    assert p["seed_streams"]==[cfg["seed"]]+[1000*cfg["seed"]+i for i in (2,3,4)]
    assert trajectory(train,ds,cfg)==p["train_exposure"]
    prefix=history(ds,old,p,f)
    ids=[id(x) for g in optimizer_for(model,cfg).param_groups for x in g["params"]]
    assert len(ids)==len(set(ids)) and set(ids)=={id(x) for x in model.parameters() if x.requires_grad}
    dc=p["deployment_config"]
    assert dc==base["deployment_config"]|dict(seed=cfg["seed"])
    single=deploy(model,dc)
    assert sum(x.numel() for x in model.parameters())==2971739
    assert sum(x.numel() for x in single.parameters())==2969793
    assert forward_costs(single,torch.zeros(1,3,512,512))["dense_flops"]==40364195840
    print(ds.tag,old,"initial state, RNG, 80 exposures, 40 prefix references and optimizer PASS",flush=True)

    return p|dict(config=cfg,config_sha256=json_digest(cfg),uj_prefix=prefix,prefix_source=old,
        deployment_initial_sha256=state_sha(single),deployment_config_sha256=json_digest(dc),
        optimizer_tensors=len(ids),removed=sorted(POINT_KEYS),synthetic=parity(model,single,dc),
        deployment_flops=40364195840,matched_common=len(common),shared_initial_sha256=state_sha(peer))


def prepare():
    result={}
    for n in ("037","038","040","046","047","052"):
        root=Path("reports/LC-"+n+"A")
        files=read(root/"evidence.json")["files"]
        assert all(evidence_ref(root/k)==v for k,v in files.items())
        print(n,len(files),"archive files verified",flush=True)
    for ds in DATASETS:
        tag=ds.tag
        f=read(Path("reports/LC-040A/freeze.json"))["datasets"][tag]
        prior=read(OLD/"freeze.json")["datasets"][tag]
        assert f["derived_manifest"]==prior["derived_manifest"] and f["assets"]==prior["assets"]
        assert f["density_tertiles"]==prior["density_tertiles"]
        if tag=="SHA":
            assert f["derived_manifest"]["sha256"]=="2164e89204b8d76d724ff87921d342a1b1ce0a1b6d5633ea00a9e76c7c122d3b"
        train,cohort=verify(ds,f)
        base=read(REF/"freeze.json")["datasets"][tag]["plans"]["UJ-P"]
        model,rng=init(base["config"])
        assert state_sha(model)==base["initial_sha256"]==prior["legacy_initialization"]["UJ"]["initial_sha256"]
        assert json_digest(rng.tolist())==base["rng_sha256"]==prior["legacy_initialization"]["UJ"]["rng_sha256"]
        assert trajectory(train,ds,base["config"])==f["train_exposure"]==prior["train_exposure"]
        plans={}
        for a in ARMS:
            k=a.replace("-P","")
            p=prior["plans"][k]
            assert p["train_exposure"]==prior["plans"]["B"+k[1:]]["train_exposure"]
            plans[a]=build(ds,k,p,base,train,f)
        assert len(set(block_hashes(model)+[v for p in plans.values() for v in p["block_core_sha256"]]))==12
        data=aligned(tag,f["density_tertiles"],{})
        assert {x["image_id"]:(x["width"],x["height"],x["original_gt"],x["cleaned_gt"]) for x in data["BJ42"]}=={
            r.image_id:(r.image_width,r.image_height,len(gt),len(r.points)) for r,gt in cohort}
        metrics={k:aggregate(v,len(v)) for k,v in data.items()}
        for r in rows(OLD/"seed_metrics.csv"):
            if r["dataset"]==tag and r["group"]=="all":
                assert all(abs(float(r[m])-metrics[r["arm"]+r["seed"]][m])<1e-10 for m in METRICS)
        gates={r["metric"]:float(r["mean"]) for r in rows(SHARED/"seed_summary.csv")
               if r["dataset"]==tag and r["group"]=="all" and r["series"]=="BJ-P" and r["metric"] in ("mae","rmse","game3")}
        assert len(gates)==3
        for k,v in gates.items():
            assert abs(np.mean([metrics["BJ-P"+str(i)][k] for i in (42,43,44)])-v)<1e-10
        print(tag,gates,"controls verified",flush=True)
        result[tag]=f|dict(plans=plans,controls=metrics,gates=gates,control_digest=json_digest(data),
                           original_init=base["initial_sha256"])
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    plans=prepare()
    write_json(Path("../lc053a-plans.json"),plans)
    print("Plan digest",json_digest(plans))
