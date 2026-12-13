"""Unified LC-047A freeze, sequential training and post-seal scoring."""
import sys
import signal
from contextlib import contextmanager
from PIL import Image
from loopcrowd.inference import predict_image
from scripts.eval_lc032a import calculate, layout, labels, aggregate
from scripts.prepare_lc047a import DEST, ORDER, FREEZE, PREV, ROOT
from scripts.stats_lc047a import historical, panels, rules
from scripts.run_lc046a import SOURCES as PRIOR, FIELDS
from scripts.run_lc045a import FIELDS as EXTRA, DENSITY_FIELDS
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import json


from time import perf_counter

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.training import auxiliary_weight
from scripts.archive_lc014a import table
from scripts.eval_lc028a import POINT_KEYS, deploy, parity
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, check_headroom, run_arms, seal_checkpoint, weight_binding
from scripts.run_lc025a import memory_preflight
from scripts.run_lc030a import BY_TAG, LOCKED, dataset_assets
from scripts.run_lc038a import evaluate, stamp


BASE="2ab491b2c772319150b5738c318a9be453792bf2"
SOURCES=PRIOR | {"LC-046A":BASE,"LC-032A":"f5d647af56851831ba472b56c3163ed125604a5d",
    "LC-033A":"3f29bd189c8d28e1ce2aeebdf23f08837761a8a4","LC-041A":"51e3d733905dd6d9b775dd67ac2d67d4f06ee7ee",
    "LC-044A":"aff5ad95281bc275b8e569de7a4125643c03f05d"}
CAPS={"NWPU-BJ-P":10800,"NWPU-UJ-P":10800,"Shanghai":5400}


def bind_official_sources(plans, paths):
    for tag in ("SHB", "SHA"):
        ds = BY_TAG[tag]
        archive = ds.prior / "freeze.json"
        prior = read(archive)
        entry = plans[tag]
        assert evidence_ref(archive) == entry["plans"]["BJ-R"]["origin"]["freeze"]
        assert prior["derived_manifest"] == entry["derived_manifest"]
        assert evidence_ref(ds.source) == prior["historical_manifest"]
        entry["historical_manifest"] = prior["historical_manifest"]
        paths.extend((archive, ds.source))


def freeze(tests):
    revision=git("rev-parse","HEAD")
    assert git("rev-parse","HEAD^")==BASE and not git("status","--porcelain") and not FREEZE.exists()
    for stage,sha in SOURCES.items():
        git("merge-base","--is-ancestor",sha,BASE)
        assert not git("diff","--name-only",sha,"--","reports/"+stage),stage
    assert not git("diff","--name-only",BASE,"--",*LOCKED)
    for required in ("593 passed","fingerprints are byte identical","NWPU verified train 3109","NWPU verified val 500",
                     "historical-only paired replay PASS"):
        assert required in tests.read_text(),required
    memory=memory_preflight()
    assert memory["free_bytes"]>=12*2**30
    paths=[Path(p) for p in git("ls-files","src","scripts").splitlines() if p.endswith(".py")]
    paths += [PREV/"assets.json",PREV/"training/epochs.csv",PREV/"freeze.json",PREV/"training/sealed.json"]
    paths += [Path("reports/LC-"+n+"A/freeze.json") for n in ("037","040","041","042","044","045","046")]
    paths+=[DEST/"protocol.md",tests,Path("tests/test_lc047a.py"),Path("scripts/worker_lc047a.sh")]
    plans=read(Path("../lc047a-plans.json"))
    assert list(plans)==["NWPU","SHB","SHA"]
    assert [tag+"-"+arm for tag,f in plans.items() for arm in f["plans"]]==list(ORDER)
    assert json_digest(plans)==(DEST/"plans.digest").read_text().strip()
    bind_official_sources(plans, paths)
    schedule=[dict(epoch=e,point_multiplier_P=auxiliary_weight(e),point_multiplier_R=1.) for e in range(1,81)]
    table(DEST/"schedule.csv",schedule)
    table(DEST/"prior.csv",[dict(dataset=t,**plans[t]["plans"]["BJ-R"]["prior"]) for t in ("SHB","SHA")])
    paths.extend([DEST/"prior.csv",DEST/"schedule.csv",DEST/"plans.digest"])
    for tag,f in plans.items():
        f["implementation_commit"]=revision
        f["torch"]=torch.__version__
        paths.append(Path(f["manifest"]))
        data=panels(tag,historical(tag),f["density_tertiles"])
        f["controls"]={a:aggregate(v,len(v)) for a,v in data.items()}
        assert f["weights"]==weight_binding()
        print(tag,"controls and initialization frozen",flush=True)
    gates=rules(historical("NWPU"))
    assert gates["NWPU"]==read(Path("reports/LC-041A/freeze.json"))["gates"]
    write_json(FREEZE,dict(issue=151,base=BASE,implementation_commit=revision,archives=SOURCES,
        order=ORDER,datasets=plans,gates=gates,caps=CAPS,seconds=27000,minimum_free_gib=12,memory=memory,
        attempts=1,updates=69280,crops=553360,model_images=1498,bootstrap=dict(seed=2000,draws=2000),
        schedule=schedule,prefix_guard=dict(rtol=.01,atol=1e-6),tests=evidence_ref(tests),
        sources={str(p):evidence_ref(p) for p in paths}))


def nw_eval(run,arm,model,cfg,revision,meta,deadline):
    rows=read(PREV/"assets.json")["records"]["val"]
    gt=labels(rows)
    before=state_sha(model)
    def check():
        assert perf_counter()<deadline
    check()
    device = torch.device("cuda:0")
    case = run / "official"
    case.mkdir()
    write_json(case / "binding.json", {"commit": revision, "freeze": evidence_ref(FREEZE),
               "source_checkpoint": meta["checkpoint"], "source_state": before, "device": torch.cuda.get_device_name(0)})
    model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    scores, times = [], []
    begin = perf_counter()
    with (case / "native_index.jsonl").open("x") as index:
        for i, row in enumerate(rows, 1):
            check()
            geometry = layout(row["width"], row["height"])
            maps = np.empty((len(geometry), 128, 128), dtype=np.float32)
            boxes, windows = [], []

            def capture(tile, mass):
                check()
                maps[len(boxes)] = mass
                boxes.append(tile["image_xyxy"])
                windows.append(tile["ownership_xyxy"])

            t = perf_counter()
            with Image.open(ROOT / row["path"]) as image:
                assert image.size == (row["width"], row["height"])
                with image.convert("RGB") as rgb:
                    out = predict_image(model, rgb, cfg, device, require_finite=True, density_observer=capture)
            torch.cuda.synchronize(device)
            times.append((perf_counter() - t) * 1000)
            assert out is None and len(boxes) == len(geometry)
            score = calculate(row, maps, boxes, windows, gt[row["id"]])
            file = case / f"{row['id']}.npz"
            np.savez(file, maps=maps, tile_bounds=boxes, ownership=windows)
            index.write(json.dumps({"id": row["id"], "file": file.name, **evidence_ref(file)}) + "\n")
            index.flush()
            scores.append(score | {"batch1_ms": times[-1]})
            if i % 50 == 0:
                print(f"{arm} public validation {i}/500", flush=True)
    check()
    table(case / "per_image.csv", scores)
    model.cpu()
    assert before == state_sha(model)
    write_json(case / "resources.json", {"images": len(scores), "tiles": sum(r["tiles"] for r in scores),
               "seconds": perf_counter() - begin, "median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "state_before": before, "state_after": state_sha(model)})


def audit(case,arm,steps,train_images):
    history=read(case/"training"/arm/"history.json")
    assert len(history)==80
    for e,h in enumerate(history,1):
        assert e==h["epoch"]
        x=np.asarray(h["density_recovery_updates"])
        d=np.asarray(h["density_updates"])
        assert x.shape==(steps,len(EXTRA)) and d.shape==(steps,len(DENSITY_FIELDS))
        assert np.isfinite(x).all() and np.isfinite(d).all()
        raw=x[:,EXTRA.index("point_objective")]
        if arm.endswith("-P"):
            terms=np.asarray(h["auxiliary_updates"])
            assert terms.shape==(steps,len(FIELDS)) and np.isfinite(terms).all()
            coef,point,weighted,density,mid,final,hqr,qp,qpc=terms.T
            assert np.all(coef==np.float32(auxiliary_weight(e))) and np.array_equal(point,raw)
            np.testing.assert_allclose(point,final+.25*mid+.05*hqr+.02*qp+.05*qpc,rtol=2e-6,atol=1e-6)
            np.testing.assert_allclose(weighted,coef*raw,rtol=2e-6,atol=1e-6)
        point=raw*(auxiliary_weight(e) if arm.endswith("-P") else 1)
        spatial_count = sum(w*(d[:,DENSITY_FIELDS.index(f"density_{stage}_map")] +
            .1*d[:,DENSITY_FIELDS.index(f"density_{stage}_count")]) for stage,w in (("early",.25),("final",1.)))
        np.testing.assert_allclose(point+spatial_count,np.asarray(h["full_shb_updates"])[:,0],rtol=3e-6,atol=2e-6)
        for stage in ("early","final"):
            crops = sum(x[:,EXTRA.index(f"{stage}_{g}_crops")] for g in ("empty","1_58","59_500","over_500"))
            assert np.array_equal(crops,[8]*(steps-1)+[train_images-8*(steps-1)])



@contextmanager
def charge(run,key,spent,case,phase):
    remaining=CAPS[key]-spent[key]
    assert remaining>0
    def expire(*_):
        raise TimeoutError(key+" subcap")
    signal.signal(signal.SIGALRM,expire)
    start=perf_counter()
    signal.setitimer(signal.ITIMER_REAL,remaining)
    stamp(case/(phase+".started_at"))
    status=1
    try:
        with (case/(phase+".log")).open("x",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
            try:
                yield start+remaining
                assert perf_counter()-start<remaining
                status=0
            except BaseException:
                traceback.print_exc()
                raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        spent[key]+=perf_counter()-start
        write_json(run/"charged.json",spent)
        stamp(case/(phase+".ended_at"))
        (case/(phase+".exit")).write_text(str(status)+"\n")


def preflight():
    frozen=read(FREEZE)
    rev=git("rev-parse","HEAD")
    assert frozen["order"]==list(ORDER) and all(evidence_ref(Path(p))==v for p,v in frozen["sources"].items())
    cohorts={}
    for tag,f in frozen["datasets"].items():
        assert check_binding(f,derived=Path(f["manifest"]))==rev
        if tag!="NWPU":
            ds=BY_TAG[tag]
            cohorts[tag],assets=ds.verify(ds.source,f)
            assert assets==f["assets"]["test"] and len(dataset_assets(ds,f))==ds.train_images
        else:
            assert evidence_ref(PREV/"assets.json")==f["assets"]
    return frozen,rev,cohorts


def execute(run):
    frozen,rev,cohorts=preflight()
    spent=dict.fromkeys(CAPS,0.)
    bindings,models={},{}
    check_headroom(min_gib=12)
    for name in ORDER:
        tag,arm=name.split("-",1)
        key=name if tag=="NWPU" else "Shanghai"
        case=run/name
        case.mkdir()
        f=frozen["datasets"][tag]
        n=f["train_images"]
        with charge(run,key,spent,case,"train") as deadline:
            run_arms(case,f,rev,derived=Path(f["manifest"]),arms=(arm,),train_images=n,
                     dataset="nwpu_crowd" if tag=="NWPU" else BY_TAG[tag].name,min_gib=12,
                     freeze_path=FREEZE,shared_deadline=deadline)
            audit(case,arm,(n+7)//8,n)
            joint,facts=seal_checkpoint(case/"training"/arm,f,arm,rev,train_images=n)
            cfg=f["plans"][arm]["deployment_config"]
            model=deploy(joint,cfg)
            bindings[name]=dict(trained=facts,deployment_state_sha256=state_sha(model),config_sha256=json_digest(cfg),
                                removed=sorted(POINT_KEYS),synthetic=parity(joint,model,cfg))
            models[name]=model
            write_json(case/"deployment.json",bindings[name])
    write_json(run/"sealed_deployments.json",bindings)
    for name in ORDER:
        tag,arm=name.split("-",1)
        assert state_sha(models[name])==bindings[name]["deployment_state_sha256"]
        case=run/name
        f=frozen["datasets"][tag]
        with charge(run,name if tag=="NWPU" else "Shanghai",spent,case,"eval") as deadline:
            check_headroom(allow_self=True,min_gib=12)
            if tag=="NWPU":
                nw_eval(case,arm,models[name],f["plans"][arm]["deployment_config"],rev,bindings[name]["trained"],deadline)
            else:
                (case/"official").mkdir()
                evaluate(BY_TAG[tag],arm,models[name],bindings[name],f,cohorts[tag],case/"official",deadline)
    assert all(spent[k]<=v for k,v in CAPS.items())
    write_json(run/"scope.json",dict(revision=rev,charged=spent,updates=69280,crops=553360,model_images=1498,
               validation_sweeps_during_training=0,hidden_test_images=0,downloads=0))


if __name__=="__main__":
    torch.set_num_threads(2)
    action,path=sys.argv[1],Path(sys.argv[2])
    if action=="archive":
        from scripts.archive_lc047a import archive
        archive(path)
    elif action=="execute":
        execute(path)
    elif action=="preflight":
        frozen,revision,cohorts=preflight()
        assert {k:len(v) for k,v in cohorts.items()} == {"SHB":316,"SHA":182}
        print("Startup checks passed", revision, frozen["order"], flush=True)
    elif action=="freeze":
        freeze(path)
