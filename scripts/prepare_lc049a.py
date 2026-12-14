"""LC-049A bounded architecture and matched ShanghaiTech data audit."""
import json
from pathlib import Path
import torch

from loopcrowd.experiment import CAPACITY, FUSION, state_sha, write_json
from loopcrowd.calibration import json_digest
from loopcrowd.training import optimizer_for
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.run_lc015b import read
from scripts.run_lc021a import weight_binding
from scripts.run_lc030a import dataset_assets
from scripts.run_lc038a import init, trajectory
from scripts.run_lc046a import DATASETS, REF, rows
from scripts.eval_lc028a import deploy, parity, POINT_KEYS
from scripts.profile import forward_costs
from scripts.stats_lc047a import panels, historical

from scripts.prepare_lc048a import DEST as OLD, PREV, verify, controls as old_controls
from scripts.gate_lc049a import ARM, A, B, KEYS, LIMITS
from scripts.stats_lc041a import checked
from scripts.run_lc033a import PREV as NW

DEST=Path("reports/LC-049A")
FREEZE=DEST/"freeze.json"
ORDER=A+[B]
NW_GATES={"mae":100.0355265521098,"rmse":481.09224752880976,"game3":128.58668699932542,
          "mae495":64.8224846641963,"mae_gt500":403.58944056900685,"abs_bias":85.8984512219313,"empty":8.47847396024613}


def controls(tag):
    if tag=="NWPU":
        assets=read(NW/"assets.json")["records"]["val"]
        prior=historical(tag)
        for a in ("BJ-P","UJ-P"):
            prior[a]=checked(rows(PREV/(tag+"-"+a)/"per_image.csv"),assets)
        return prior
    ds=next(d for d in DATASETS if d.tag==tag)
    data=old_controls(ds)
    data["UJ"]=historical(tag)["UJ"]
    for a in ("BJ-P-B","BJ-P-W"):
        data[a]=[json.loads(line) for line in (OLD/(tag+"-"+a)/"predictions.jsonl").read_text().splitlines()]
    return data


def capacity(role,parents):
    deep,wide=(parents[k] for k in ("BJ-P-B","BJ-P-W"))
    b,_=init(deep["config"])
    legacy,rng=init(wide["config"])
    assert state_sha(b)==deep["initial_sha256"] and state_sha(legacy)==wide["initial_sha256"]
    cfg={k:v for k,v in wide["config"].items() if not k.startswith("lc048a_")} | {FUSION:role}
    dc={k:v for k,v in wide["deployment_config"].items() if k!=CAPACITY} | {FUSION:"deploy"}
    model,current=init(cfg)
    backbone=("p2.","p3.0.","p3.1.")
    assert torch.equal(rng,current) and json_digest(current.tolist())==wide["rng_sha256"]
    assert all(torch.equal(x,model.state_dict()[k]) for k,x in legacy.state_dict().items())
    assert state_sha(b,prefixes=("p3.2.","p3.3."))==state_sha(model,prefixes=("p3.2.","p3.3."))
    assert len(model.p3)==4 and model.project.out_channels==240
    with torch.no_grad():
        x=torch.randn((2,3,64,96),generator=torch.Generator().manual_seed(42))
        probe=float((legacy.p3(legacy.p2(x))-model.p3(model.p2(x))).abs().max())
        assert probe==0
    opt=optimizer_for(model,cfg)
    ids=[id(p) for group in opt.param_groups for p in group["params"]]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
    single=deploy(model,dc)
    proof=parity(model,single,dc)
    image=torch.zeros(1,3,512,512)
    count=sum(p.numel() for p in model.parameters())
    params=sum(p.numel() for p in single.parameters())
    costs=forward_costs(single,image)
    print(role,ARM,"train",count,"deploy",params,"FLOPs",costs["dense_flops"],"identity",probe,flush=True)
    assert (count,params,costs["dense_flops"])==(2710779,2708353,60624330752)
    assert params<=3000000 and costs["dense_flops"]<=65000000000
    return dict(config=cfg,config_sha256=json_digest(cfg),initial_sha256=state_sha(model),
        backbone_sha256=state_sha(model,prefixes=backbone),rng_sha256=json_digest(current.tolist()),
        identity_max_abs=probe,parameters=count,trainable_parameters=count,optimizer_tensors=len(ids),
        deployment_config=dc,deployment_config_sha256=json_digest(dc),deployment_initial_sha256=state_sha(single),
        deployment_parameters=params,deployment_flops=costs["dense_flops"],removed=sorted(POINT_KEYS),
        synthetic=proof,final_only=forward_costs(model,image),all_four_readouts=forward_costs(model,image,depth_staged=True),
        training_midpoint_final=forward_costs(model,image,depth_midpoint=True))



def prepare():
    result={}
    old=read(OLD/"freeze.json")["datasets"]
    parent=read(PREV/"freeze.json")["datasets"]
    for tag in ("SHB","SHA","NWPU"):
        nw=tag=="NWPU"
        f=parent[tag] if nw else old[tag]
        if nw:
            source=read(NW/"freeze.json")
            assert evidence_ref(Path(f["manifest"]))==source["derived_manifest"]==f["derived_manifest"]
            assert evidence_ref(NW/"assets.json")==f["assets"] and f["train_exposure"]==source["train_exposure"]
            role="nwpu_crowd"
        else:
            ds=next(d for d in DATASETS if d.tag==tag)
            train,_=verify(ds,f)
            role=ds.name
            assert trajectory(train,ds,f["plans"]["BJ-P-W"]["config"])==f["train_exposure"]==parent[tag]["train_exposure"]
        assert weight_binding()==f["weights"]
        p=capacity(role,old["SHB" if nw else tag]["plans"])
        data=panels(tag,controls(tag),f["density_tertiles"])
        from scripts.eval_lc032a import aggregate
        archives={a:aggregate(v,len(v)) for a,v in data.items()}
        if not nw:
            assert [min(r[k] for r in archives.values()) for k in KEYS]==LIMITS[tag]
        else:
            assert [archives["BJ-P"][k] for k in KEYS]==[NW_GATES[k] for k in KEYS]
        keep=("manifest","assets","derived_manifest","density_tertiles","train_exposure","weights","train_images")
        entry={k:f[k] for k in keep}
        if not nw:
            entry["historical_manifest"]=f["historical_manifest"]
        result[tag]=entry|dict(plans={ARM:p},controls=archives,control_sha256=json_digest(data),
                               gates=NW_GATES if nw else LIMITS[tag])
        print(tag,len(data["BJ"]),len(f["train_exposure"]),"verified",flush=True)
    assert len({f["plans"][ARM]["initial_sha256"] for f in result.values()})==1
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    plans=prepare()
    write_json(Path("../lc049a-plans.json"),plans)
    print("Plan digest",json_digest(plans))
