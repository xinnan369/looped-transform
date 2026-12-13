"""LC-047A CPU-only archive replay, public data and initialization checks."""
from pathlib import Path
import gzip
import hashlib
from concurrent.futures import ThreadPoolExecutor

import torch

from loopcrowd.experiment import MATRIX, MATRIX_BIAS, matrix_arm, state_sha, write_json
from loopcrowd.calibration import json_digest
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.training import optimizer_for
from scripts.eval_lc028a import POINT_KEYS, deploy, parity
from scripts.eval_lc032a import labels
from scripts.prepare_lc007i import exposure
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc021a import weight_binding
from scripts.run_lc030a import block_hashes, dataset_assets, BY_TAG
from scripts.run_lc032a import ROOT, INITIAL
from scripts.run_lc033a import PREV, prior_mass, read_csv
from scripts.run_lc038a import init, trajectory

DEST = Path("reports/LC-047A")
ORDER = ("NWPU-BJ-P","NWPU-UJ-P","SHB-BJ-R","SHA-BJ-R")
FREEZE = DEST/"freeze.json"


def nw_assets(old):
    folder = Path(old["inputs"])
    assert evidence_ref(folder/"assets.json") == old["assets"] == evidence_ref(PREV/"assets.json")
    assert evidence_ref(folder/"train.jsonl") == old["derived_manifest"]
    ledger = read(folder/"assets.json")
    def check(row):
        assert evidence_ref(ROOT/row["path"]) == row["image"], row["id"]
    for split,n in (("train",3109),("val",500)):
        assert evidence_ref(ROOT/(split+".txt")) == ledger["splits"][split]
        records = ledger["records"][split]
        assert len(records) == len(set(r["id"] for r in records)) == n
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check,records))
        labels(records)
        print("NWPU verified",split,n,flush=True)


def recipe(tag,arm,old,folder,train,trace,manifest):
    ref = read(Path("reports/LC-037A/freeze.json"))
    key = arm[:2]
    hist = key if tag=="NWPU" else "J"
    origin = ref["checkpoints"][tag][key]
    original = old["plans"][hist]
    saved = folder/"training"
    seal = read(saved/"sealed.json")[hist]
    assert all(origin[k]==v for k,v in seal.items())
    assert origin["archive_seal"]==evidence_ref(saved/"sealed.json") and origin["freeze"]==evidence_ref(folder/"freeze.json")
    assert origin["training_manifest"]==evidence_ref(manifest)==old["derived_manifest"]
    assert origin["recipe"]==original["config"] and origin["config_sha256"]==json_digest(original["config"])
    for k in ("run_manifest","history"):
        raw = gzip.decompress((saved/hist/(k+".json.gz")).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==origin[k]["sha256"]
    fields = {"padding_pixels":"padding_pixels","overflow":"overflow_gt","sampled_gt":"sampled_gt",
              "valid_pixels":"valid_crop_pixels","epoch":"epoch","image_sha":"image_order_sha256",
              "crop_sha":"crop_order_sha256","learning_rates_sha256":"learning_rates_sha256"}
    history = [r for r in read_csv(saved/"epochs.csv") if r["arm"]==hist]
    assert len(trace)==80 and trace==old["train_exposure"]
    for e,r in zip(trace,history,strict=True):
        assert all(str(e[v])==r[k] for k,v in fields.items())
    name = "nwpu_crowd" if tag=="NWPU" else BY_TAG[tag].name
    cfg = original["config"] | {MATRIX:name}
    assert matrix_arm(cfg)==arm and old["weights"]==weight_binding()
    legacy,rng = init(original["config"])
    model,current = init(cfg)
    assert state_sha(legacy)==INITIAL[key]==original["initial_sha256"] and torch.equal(current,rng)
    changed = [k for k,v in legacy.state_dict().items() if not torch.equal(v,model.state_dict()[k])]
    plan = original | dict(config=cfg,config_sha256=json_digest(cfg),initial_sha256=state_sha(model),
        density_sha256=state_sha(model,prefixes=("density.",)),rng_sha256=json_digest(current.tolist()),
        changed=changed,origin=origin)
    if arm=="BJ-R":
        p = prior_mass(train,old["plans"]["D"]["config"],manifest.parent)
        assert (p["heads"],p["pixels"])==((38061,235929600) if tag=="SHB" else (135658,129030551))
        assert p["heads"]==trace[0]["sampled_gt"] and p["pixels"]==trace[0]["valid_crop_pixels"]
        assert p["initial_bias"]==MATRIX_BIAS[name] and changed==["density.bias"]
        assert not model.density.weight.count_nonzero() and model.density.bias.item()==torch.tensor(p["initial_bias"]).item()
        plan["prior"]=p | dict(crop_sha256=trace[0]["crop_order_sha256"],prior_sha256=json_digest(p))
    else:
        assert not changed and state_sha(model)==INITIAL[key]
        if key=="UJ":
            assert block_hashes(model)==original["block_core_sha256"] and len(set(block_hashes(model)))==4
            assert original["seed_streams"]==[42,42002,42003,42004]
        plan["uj_prefix"]=[[float(r["loss"]),float(r["density_final_predicted_mass"])] for r in history[:40]]
    opt = optimizer_for(model,cfg)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
    assert sum(p.numel() for p in model.parameters())==original["parameters"]==(2971739 if key=="UJ" else 1639451)
    dc = ref["deployments"][tag][key]["config"]
    assert MATRIX not in dc and dc==old["plans"][key[0]+"D" if tag=="NWPU" else "D"]["config"]
    single = deploy(model,dc)
    count = sum(p.numel() for p in single.parameters())
    assert count==(2969793 if key=="UJ" else 1637505) and len(POINT_KEYS)==6
    assert forward_costs(single,torch.zeros(1,3,512,512))["dense_flops"]==40364195840
    print(tag,arm,len(train),len(trace),plan["initial_sha256"],plan.get("prior",""),flush=True)
    return plan | dict(deployment_config=dc,parameters_deploy=count,synthetic=parity(model,single,dc),
                       optimizer_tensors=len(ids),removed=sorted(POINT_KEYS))


def prepare():
    result={}
    for tag in ("NWPU","SHB","SHA"):
        folder = PREV if tag=="NWPU" else BY_TAG[tag].prior
        old = read(folder/"freeze.json")
        if tag=="NWPU":
            manifest=Path(old["inputs"])/"train.jsonl"
            train=read_manifest(manifest,preserve_order=True)
            trace=list(exposure(train,manifest.parent,old["plans"]["BD"]["config"],expected_steps=389,expected_warmup=1556))
            arms=("BJ-P","UJ-P")
        else:
            ds=BY_TAG[tag]
            manifest=ds.derived
            train=dataset_assets(ds,old)
            cohort,assets=ds.verify(ds.source,old)
            assert len(train)==ds.train_images and len(cohort)==ds.test_images and assets==old["assets"]["test"]
            if tag=="SHA":
                assert "train/IMG_121" not in {r.image_id for r in train} and "test/IMG_98" in {r.image_id for r,_ in cohort}
            trace=trajectory(train,ds,old["plans"]["J"]["config"])
            arms=("BJ-R",)
        result[tag]={k:old[k] for k in ("derived_manifest","weights","assets","density_tertiles","train_exposure")}
        result[tag].update(manifest=str(manifest),train_images=len(train),plans={
            arm:recipe(tag,arm,old,folder,train,trace,manifest) for arm in arms})
    return result


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    if sys.argv[1]=="assets":
        nw_assets(read(PREV/"freeze.json"))
    else:
        write_json(Path(sys.argv[1]),prepare())
