"""LC-048A bounded architecture and matched ShanghaiTech data audit."""
import json
from pathlib import Path
import torch

from loopcrowd.experiment import CAPACITY, CAPACITY_DATA, PROGRESSIVE_AUX, state_sha, write_json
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

DEST=Path("reports/LC-048A")
FREEZE=DEST/"freeze.json"
PREV=Path("reports/LC-047A")
ARMS=("BJ-P-B","BJ-P-W")
ORDER=[ds.tag+"-"+a for a in ARMS for ds in DATASETS]
CONTROL=("BJ-P","BJ","UJ-P","BD","UD","BJ-R","BJ-L")
GATES={"SHA":[72.77352509310042,119.47843035759472,124.9917318581525],
       "SHB":[10.533779316303722,20.426712641102355,33.149165347986276]}


def controls(ds):
    data=historical(ds.tag)
    data["BJ-R"]=[json.loads(line) for line in (PREV/(ds.tag+"-BJ-R")/"predictions.jsonl").read_text().splitlines()]
    return {k:data[k] for k in CONTROL}


def capacity(ds,base,arm):
    legacy,rng=init(base["config"])
    assert state_sha(legacy)==base["initial_sha256"] and json_digest(rng.tolist())==base["rng_sha256"]
    cfg=dict(base["config"])
    assert cfg.pop(PROGRESSIVE_AUX) is True
    cfg.update({CAPACITY:arm[-1],CAPACITY_DATA:ds.name})
    dc=base["deployment_config"] | {CAPACITY:arm[-1]}
    model,current=init(cfg)
    backbone=("p2.","p3.0.","p3.1.")
    assert state_sha(model,prefixes=backbone)==state_sha(legacy,prefixes=backbone)
    assert not model.density.weight.count_nonzero() and torch.equal(model.density.bias,legacy.density.bias)
    probe=None
    if arm.endswith("B"):
        assert torch.equal(rng,current)
        assert all(torch.equal(x,model.state_dict()[k]) for k,x in legacy.state_dict().items())
        with torch.no_grad():
            x=torch.randn((2,3,64,96),generator=torch.Generator().manual_seed(42))
            a,b=legacy.p3(legacy.p2(x)),model.p3(model.p2(x))
            probe=float((a-b).abs().max())
            assert probe==0 and all(not m.bn2.weight.count_nonzero() and m.downsample is None for m in model.p3[2:])
    else:
        assert model.project.out_channels==240 and model.coordinate_update.in_channels==244
    opt=optimizer_for(model,cfg)
    ids=[id(p) for group in opt.param_groups for p in group["params"]]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
    single=deploy(model,dc)
    proof=parity(model,single,dc)
    image=torch.zeros(1,3,512,512)
    count=sum(p.numel() for p in model.parameters())
    params=sum(p.numel() for p in single.parameters())
    costs=forward_costs(single,image)
    print(ds.tag,arm,"train",count,"deploy",params,"FLOPs",costs["dense_flops"],"identity",probe,flush=True)
    assert params<=3000000 and costs["dense_flops"]<=65000000000
    return dict(config=cfg,config_sha256=json_digest(cfg),initial_sha256=state_sha(model),
        backbone_sha256=state_sha(model,prefixes=backbone),rng_sha256=json_digest(current.tolist()),
        identity_max_abs=probe,parameters=count,trainable_parameters=count,optimizer_tensors=len(ids),
        deployment_config=dc,deployment_config_sha256=json_digest(dc),deployment_initial_sha256=state_sha(single),
        deployment_parameters=params,deployment_flops=costs["dense_flops"],removed=sorted(POINT_KEYS),
        synthetic=proof,final_only=forward_costs(model,image),all_four_readouts=forward_costs(model,image,depth_staged=True),
        training_midpoint_final=forward_costs(model,image,depth_midpoint=True))


def verify(ds,f):
    assert evidence_ref(ds.derived)==f["derived_manifest"] and evidence_ref(ds.source)==f["historical_manifest"]
    assert weight_binding()==f["weights"] and f["weights"]["sha256"]=="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    train=dataset_assets(ds,f)
    cohort,assets=ds.verify(ds.source,f)
    assert len(train)==ds.train_images and len(cohort)==ds.test_images and assets==f["assets"]["test"]
    if ds.tag=="SHA":
        assert "train/IMG_121" not in {r.image_id for r in train} and "test/IMG_98" in {r.image_id for r,_ in cohort}
    return train,cohort


def prepare():
    result={}
    for ds in DATASETS:
        f=read(REF/"freeze.json")["datasets"][ds.tag]
        base=f["plans"]["BJ-P"]
        plans={arm:capacity(ds,base,arm) for arm in ARMS}
        train,cohort=verify(ds,f)
        trace=trajectory(train,ds,base["config"])
        assert trace==f["train_exposure"]==read(PREV/"freeze.json")["datasets"][ds.tag]["train_exposure"]
        assert trace==read(Path("reports/LC-046A/freeze.json"))["datasets"][ds.tag]["train_exposure"]
        data=panels(ds.tag,controls(ds),f["density_tertiles"])
        assert {r["image_id"]:(r["width"],r["height"],r["original_gt"],r["cleaned_gt"]) for r in data["BJ-P"]}=={
            r.image_id:(r.image_width,r.image_height,len(gt),len(r.points)) for r,gt in cohort}
        parent=[r for r in rows(PREV/"per_image.csv") if r["dataset"]==ds.tag and r["arm"] in CONTROL]
        assert len(parent)==len(CONTROL)*ds.test_images
        for arm,records in data.items():
            old={r["image_id"]:r for r in parent if r["arm"]==arm}
            for row in records:
                assert all(str(v)==old[row["image_id"]][k] for k,v in row.items())
        numeric={r["arm"]:{k:float(r[k]) for k in ("mae","rmse","game3","bias","nae")}
                 for r in rows(PREV/"metrics.csv") if r["dataset"]==ds.tag and r["arm"] in CONTROL}
        assert [numeric["BJ-P"][k] for k in ("mae","rmse","game3")]==GATES[ds.tag]
        result[ds.tag]=f | dict(plans=plans,controls=numeric,gates=GATES[ds.tag],baseline_init=base["initial_sha256"])
        print(ds.tag,len(train),len(cohort),"80 epochs, controls and assets verified",flush=True)
    return result


if __name__=="__main__":
    torch.set_num_threads(2)
    plans=prepare()
    write_json(Path("../lc048a-plans.json"),plans)
    print("Plan digest",json_digest(plans))
