"""LC-051A bounded architecture and matched ShanghaiTech data audit."""
import json
from pathlib import Path
import torch

from loopcrowd.experiment import L3, L3S, state_sha, write_json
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
from scripts.stats_lc047a import panels
from scripts.prepare_lc050a import controls as previous, verify
from loopcrowd.model import pretrained_path
from torch import nn

DEST=Path("reports/LC-051A")
FREEZE=DEST/"freeze.json"
PREV=Path("reports/LC-050A")
ARMS=("BJ-P-L3S",)
ORDER=[ds.tag+"-"+a for a in ARMS for ds in DATASETS]
CONTROL=("BJ-P","BJ","UJ-P","BD","UD","BJ-R","BJ-L","UJ","BJ-P-B","BJ-P-W","BJ-P-BW","BJ-P-L3")
GATES={"SHA":[72.77352509310042,119.47843035759472,124.9917318581525],
       "SHB":[10.533779316303722,20.426712641102355,33.149165347986276]}


def controls(ds):
    data=previous(ds)
    data["BJ-P-L3"]=[json.loads(line) for line in (PREV/(ds.tag+"-BJ-P-L3")/"predictions.jsonl").read_text().splitlines()]
    return {k:data[k] for k in CONTROL}


def capacity(ds,base,arm):
    legacy,rng=init(base["config"])
    assert state_sha(legacy)==base["initial_sha256"] and json_digest(rng.tolist())==base["rng_sha256"]
    cfg=dict(base["config"])
    assert base["initial_sha256"]=="9dfe70a0936f43cfbe73682a2dccecef7299b75115d0deccbc5ec7837e0194da"
    assert cfg.pop(L3)==ds.name
    cfg[L3S]=ds.name
    dc=dict(base["deployment_config"])
    assert dc.pop(L3)=="deploy"
    dc[L3S]="deploy"
    model,current=init(cfg)
    backbone=("p2.","p3.0.","p3.1.")
    assert state_sha(model,prefixes=backbone)==state_sha(legacy,prefixes=backbone)
    assert not model.density.weight.count_nonzero() and torch.equal(model.density.bias,legacy.density.bias)
    assert torch.equal(rng,current)
    old,new=legacy.state_dict(),model.state_dict()
    same=sorted(k for k in old if torch.equal(old[k],new[k]))
    assert sorted(old)==same and new.keys()-old.keys()=={"lateral8.weight"}
    assert not model.lateral8.weight.count_nonzero() and all(p.requires_grad for p in model.parameters())
    assert state_sha(model.layer3)=="7fa7d1d45eab8e6c22ce19eadd2113b9a2bf57934e67471bedfe48eedaca8607"
    print("L3 tensors and RNG matched",len(same))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        assert state_sha(nn.Conv2d(256,192,1))==state_sha(model.project)
    raw=torch.load(pretrained_path(),weights_only=True,map_location="cpu")
    keys=sorted(k for k in new if k.startswith("layer3."))
    counters=sorted(set(keys)-raw.keys())
    assert len(counters)==5 and all(k.endswith(".num_batches_tracked") and new[k].item()==0 for k in counters)
    assert len(keys)==30 and {k for k in raw if k.startswith("layer3.")}==set(keys)-set(counters)
    assert all(torch.equal(raw[k],new[k]) for k in keys if k in raw)
    from torchvision.models import resnet18
    reference=resnet18(weights=None)
    reference.load_state_dict(raw,strict=True)
    assert state_sha(reference.layer3)==state_sha(model.layer3)
    print("Layer3 strict load: 25 stored tensors + 5 legacy zero counters",state_sha(model.layer3))
    assert len(model.p3)==len(model.layer3)==2 and not model.shifted and model.blocks[0].window_size==8
    grids={}
    with torch.no_grad():
        for h,w in ((512,512),(768,768),(79,101),(80,112)):
            sizes={}
            hooks=[getattr(model,k).register_forward_hook(lambda m,x,y,name=k:sizes.update({name:list(y.shape[2:])}))
                   for k in ("p2","p3","layer3","project")]
            out=model(torch.zeros(1,3,h,w))
            for hook in hooks:
                hook.remove()
            for k,d in zip(("p2","p3","layer3","project"),(4,8,16,16)):
                assert sizes[k]==[(h+d-1)//d,(w+d-1)//d]
            assert all(list(out[k].shape[-2:])==sizes["p2"] for k in ("density","offsets","logits"))
            grids[str((h,w))]=sizes
    opt=optimizer_for(model,cfg)
    ids=[id(p) for group in opt.param_groups for p in group["params"]]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
    single=deploy(model,dc)
    assert torch.equal(single.lateral8.weight,model.lateral8.weight)
    proof=parity(model,single,dc)
    image=torch.zeros(1,3,512,512)
    count=sum(p.numel() for p in model.parameters())
    params=sum(p.numel() for p in single.parameters())
    costs=forward_costs(single,image)
    print(ds.tag,arm,"train",count,"deploy",params,"FLOPs",costs["dense_flops"],"Layer3",len(keys),flush=True)
    assert (count,params,costs["dense_flops"])==(3788315,3786369,33284210688)
    assert params<=4000000 and costs["dense_flops"]<40364195840
    return dict(config=cfg,config_sha256=json_digest(cfg),initial_sha256=state_sha(model),
        backbone_sha256=state_sha(model,prefixes=backbone),rng_sha256=json_digest(current.tolist()),legacy_zero_counters=counters,
        matched=same,added=["lateral8.weight"],fork_seed=42051,grids=grids,layer3_sha256=state_sha(model.layer3),layer3_keys=keys,parameters=count,trainable_parameters=count,optimizer_tensors=len(ids),
        deployment_config=dc,deployment_config_sha256=json_digest(dc),deployment_initial_sha256=state_sha(single),
        deployment_parameters=params,deployment_flops=costs["dense_flops"],removed=sorted(POINT_KEYS),
        synthetic=proof,final_only=forward_costs(model,image),all_four_readouts=forward_costs(model,image,depth_staged=True),
        training_midpoint_final=forward_costs(model,image,depth_midpoint=True))


@torch.no_grad()
def profiles(plans):
    records=[]
    configs={"BJ-P":read(REF/"freeze.json")["datasets"]["SHB"]["plans"]["BJ-P"]}
    for n in ("048","049","050"):
        configs.update(read(Path("reports/LC-"+n+"A/freeze.json"))["datasets"]["SHB"]["plans"])
    configs.update(plans)
    for arm,p in configs.items():
        model=deploy(init(p["config"])[0],p["deployment_config"])
        costs={}
        def counter(name):
            def hook(module,args,y):
                if isinstance(module,nn.Conv2d):
                    n=2*y.numel()*module.weight[0].numel()
                elif isinstance(module,nn.Linear):
                    n=2*y.numel()*module.in_features
                else:
                    b,t,d=args[0].shape
                    n=b*t*(8*d*d+4*t*d)
                costs[name]=costs.get(name,0)+n
            return hook
        hooks=[m.register_forward_hook(counter(k)) for k,m in model.named_modules()
               if isinstance(m,(nn.Conv2d,nn.Linear,nn.MultiheadAttention))]
        total=forward_costs(model,torch.zeros(1,3,512,512))["dense_flops"]
        for hook in hooks:
            hook.remove()
        assert sum(costs.values())==total==p.get("deployment_flops",40364195840)
        print(arm,total,flush=True)
        for k,v in costs.items():
            records.append(dict(arm=arm,layer=k,stage=k.split(".")[0],flops=v,total=total,
                                tokens=1024 if arm.startswith("BJ-P-L3") else 4096,params=sum(x.numel() for x in model.parameters())))
    return records


def prepare():
    result={}
    for n in ("040","046","047","048","049","050"):
        root=Path("reports/LC-"+n+"A")
        evidence=read(root/"evidence.json")["files"]
        assert all(evidence_ref(root/k)==v for k,v in evidence.items())
        print(n,len(evidence),"archive files verified")
    for ds in DATASETS:
        f=read(REF/"freeze.json")["datasets"][ds.tag]
        base=read(PREV/"freeze.json")["datasets"][ds.tag]["plans"]["BJ-P-L3"]
        plans={arm:capacity(ds,base,arm) for arm in ARMS}
        if ds.tag=="SHB":
            plans[ARMS[0]]["profiles"]=profiles(plans)
        train,cohort=verify(ds,f)
        trace=trajectory(train,ds,base["config"])
        assert trace==f["train_exposure"]==read(PREV/"freeze.json")["datasets"][ds.tag]["train_exposure"]
        assert trace==read(Path("reports/LC-046A/freeze.json"))["datasets"][ds.tag]["train_exposure"]
        assert trace==read(Path("reports/LC-048A/freeze.json"))["datasets"][ds.tag]["train_exposure"]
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
    write_json(Path("../lc051a-plans.json"),plans)
    print("Plan digest",json_digest(plans))
