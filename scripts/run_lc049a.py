"""One serial LC-049A attempt. Charge each stage independently."""
import sys
import traceback
import signal
from contextlib import contextmanager,redirect_stdout,redirect_stderr
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from loopcrowd.experiment import write_json, state_sha, capacity_arm, FUSION
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.calibration import json_digest
from loopcrowd.training import auxiliary_weight
from scripts.archive_lc014a import table
from scripts.eval_lc028a import deploy, parity, POINT_KEYS
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, check_headroom, run_arms, seal_checkpoint
from scripts.run_lc030a import BY_TAG, LOCKED
from scripts.run_lc038a import stamp, evaluate, init
from scripts.run_lc046a import FIELDS, REF
import json
from types import SimpleNamespace
from PIL import Image
from loopcrowd.inference import predict_image
from scripts.eval_lc032a import labels,calculate,layout,aggregate
from scripts.run_lc032a import ROOT
from scripts.stats_lc047a import panels
from scripts.prepare_lc049a import DEST,FREEZE,ORDER,PREV,OLD,NW,DATASETS,read,verify,controls,NW_GATES
from scripts.gate_lc049a import ARM,A,B,LIMITS,decisions,allowed
from scripts.run_lc048a import audit_updates
from scripts.prepare_lc014a import need

BASE="1b42a300a9405c5befb18a617eec89c0fefa44bc"
SOURCES={"LC-048A":BASE,"LC-032A":"f5d647af56851831ba472b56c3163ed125604a5d","LC-047A":"62306f3b62a82e7420738d35897bb5c600257a6b","LC-046A":"2ab491b2c772319150b5738c318a9be453792bf2",
         "LC-040A":"1ae02b7783b0d11cfa23d7af08fe623dad3c031d"}
CAPS={"A":5400,"B":10800}


def capacity_rows(plans):
    out=[]
    for tag,f in plans.items():
        for arm,p in f["plans"].items():
            size=p["deployment_parameters"]
            flops=p["deployment_flops"]
            assert size<=3000000 and flops<=65000000000
            out.append(dict(dataset=tag,arm=arm,train=p["parameters"],deploy=size,flops=flops,
                delta_parameters=size-1637505,delta_flops=flops-40364195840,
                width=240,extra_blocks=2))
    return out



def validate(plans):
    assert list(plans)==["SHB","SHA","NWPU"]
    for tag,f in plans.items():
        nw=tag=="NWPU"
        assert f["gates"]==(NW_GATES if nw else LIMITS[tag]) and list(f["plans"])==[ARM]
        assert f["train_images"]==(3109 if nw else BY_TAG[tag].train_images)
        p=f["plans"][ARM]
        cfg=p["config"]
        assert capacity_arm(cfg)==capacity_arm(p["deployment_config"])=="BW"
        assert cfg[FUSION]==("nwpu_crowd" if nw else BY_TAG[tag].name) and json_digest(cfg)==p["config_sha256"]
        assert json_digest(p["deployment_config"])==p["deployment_config_sha256"]
        assert state_sha(init(cfg)[0])==p["initial_sha256"] and len(f["train_exposure"])==80
        assert json_digest(panels(tag,controls(tag),f["density_tertiles"]))==f["control_sha256"]
        assert (p["parameters"],p["deployment_parameters"],p["deployment_flops"])==(2710779,2708353,60624330752)


def freeze(tests):
    rev=git("rev-parse","HEAD")
    assert git("rev-parse","HEAD^")==BASE and not git("status","--porcelain") and not FREEZE.exists()
    for stage,sha in SOURCES.items():
        git("merge-base","--is-ancestor",sha,BASE)
        assert not git("diff","--name-only",sha,"--","reports/"+stage)
    assert not git("diff","--name-only",BASE,"--",*LOCKED)
    plans=read(Path("../lc049a-plans.json"))
    for required in ("603 passed","fingerprints are byte identical","NWPU verified val 500","NWPU 80 epochs exposure PASS","archive and paired null PASS","Plan digest "+json_digest(plans)):
        assert required in tests.read_text(),required
    validate(plans)
    paths=[Path(p) for p in git("ls-files","src","scripts").splitlines() if p.endswith(".py")]
    paths+=[tests,DEST/"protocol.md",Path("tests/test_lc049a.py"),Path("scripts/worker_lc049a.sh"),
            PREV/"per_image.csv",PREV/"metrics.csv",PREV/"freeze.json",REF/"freeze.json",REF/"resources.csv",
            Path("reports/LC-046A/freeze.json")]
    paths+=[OLD/"freeze.json",OLD/"metrics.csv",OLD/"gates.csv",NW/"assets.json",NW/"freeze.json",
            Path("reports/LC-041A/freeze.json"),Path(plans["NWPU"]["manifest"])]
    plans["NWPU"].update(implementation_commit=rev,torch=torch.__version__)
    for ds in DATASETS:
        paths.extend(OLD/(ds.tag+"-BJ-P-"+kind)/"predictions.jsonl" for kind in ("B","W"))
        f=plans[ds.tag]
        f.update(implementation_commit=rev,torch=torch.__version__,manifest=str(ds.derived))
        paths+=[ds.source,ds.derived,ds.destination/"results/per_image.csv",PREV/(ds.tag+"-BJ-R")/"predictions.jsonl"]
        paths.extend(Path("reports/LC-"+n+"A")/ds.tag/"predictions.jsonl" for n in ("040","045","046"))
    capacity=capacity_rows(plans)
    table(DEST/"capacity.csv",capacity)
    paths.append(DEST/"capacity.csv")
    write_json(FREEZE,dict(issue=155,limits=LIMITS,original_nwpu=read(Path("reports/LC-041A/freeze.json"))["gates"],base=BASE,archives=SOURCES,implementation_commit=rev,tests=evidence_ref(tests),
        datasets=plans,plan_digest=json_digest(plans),order=ORDER,capacity=capacity,caps=CAPS,seconds=16200,min_free_gib=12,
        stage_a=[7040,55920,498],conditional_total=[38160,304640,998],bootstrap=dict(seed=2000,draws=2000),
        schedule=[{"epoch":e,"lambda":auxiliary_weight(e)} for e in range(1,81)],
        sources={str(p):evidence_ref(p) for p in paths}))


def preflight():
    frozen=read(FREEZE)
    rev=git("rev-parse","HEAD")
    assert git("rev-parse","HEAD^")==frozen["implementation_commit"]
    assert frozen["order"]==ORDER and frozen["caps"]==CAPS
    assert frozen["limits"]==LIMITS and frozen["stage_a"]==[7040,55920,498]
    assert all(evidence_ref(Path(p))==v for p,v in frozen["sources"].items())
    plans=frozen["datasets"]
    assert json_digest(plans)==frozen["plan_digest"]
    assert frozen["capacity"]==capacity_rows(plans)
    validate(plans)
    cohorts={}
    for tag,f in plans.items():
        assert check_binding(f,derived=Path(f["manifest"]))==rev
        if tag=="NWPU":
            assert evidence_ref(NW/"assets.json")==f["assets"]
        else:
            _,cohorts[tag]=verify(BY_TAG[tag],f)
    return frozen,rev,cohorts


def nw_eval(run,arm,model,cfg,revision,meta,deadline):
    rows=read(NW/"assets.json")["records"]["val"]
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



def receipt(run,frozen,rev):
    assert frozen["limits"]==LIMITS and frozen["plan_digest"]==json_digest(frozen["datasets"])
    assert frozen["capacity"]==capacity_rows(frozen["datasets"])
    assert read(run/"stage_a_scope.json")==dict(revision=rev,updates=7040,crops=55920,model_images=498,
        seconds=read(run/"charged.json")["A"],validation=0,downloads=0)
    assert 0<read(run/"charged.json")["A"]<=5400
    seals=read(run/"stage_a_seals.json")
    assert list(seals)==A
    evidence={}
    scores={}
    for name in A:
        tag=name[:3]
        ds=BY_TAG[tag]
        case=run/name
        f=frozen["datasets"][tag]
        plan=f["plans"][ARM]
        assert f["gates"]==LIMITS[tag]
        for phase in ("train","eval"):
            assert (case/(phase+".exit")).read_text().strip()=="0"
        trained=seals[name]["trained"]
        saved=read(case/"training/sealed.json")[ARM]
        assert all(saved[k]==v for k,v in trained.items()) and read(case/"deployment.json")==seals[name]
        assert trained["training_commit"]==rev and trained["config_sha256"]==plan["config_sha256"]
        assert trained["epoch"]==80 and trained["ema_step"]==ds.steps*80
        root=case/"training"/ARM
        assert evidence_ref(root/"last.pt")==trained["checkpoint"] and evidence_ref(root/"history.json")==trained["history"]
        assert evidence_ref(root/"run_manifest.json")==trained["run_manifest"]
        assert read(root/"run_manifest.json")["validation_sweeps"]==0
        for h,e in zip(read(root/"history.json"),f["train_exposure"],strict=True):
            assert h["crop_order_sha256"]==e["crop_order_sha256"] and h["image_order_sha256"]==e["image_order_sha256"]
            assert h["optimizer_updates"]==ds.steps and json_digest(h["learning_rates"])==e["learning_rates_sha256"]
        path=case/"official"/(ARM+".jsonl")
        raw=[json.loads(line) for line in path.read_text().splitlines()]
        refs=controls(tag)
        assert json_digest(panels(tag,refs,f["density_tertiles"]))==f["control_sha256"]
        grouped=panels(tag,refs|{ARM:raw},f["density_tertiles"])
        scores[tag]=aggregate(grouped[ARM],ds.test_images)
        assert scores[tag]["n"]==ds.test_images
        evidence[tag]=dict(predictions=evidence_ref(path),controls=f["control_sha256"],seal=evidence_ref(case/"deployment.json"),
                           history=trained["history"],checkpoint=trained["checkpoint"])
    obj=dict(revision=rev,freeze=evidence_ref(FREEZE),complete=True,limits=LIMITS,scope=[7040,55920,498],
             caps_ok=True,scores=scores,checks=decisions(scores),evidence=evidence,capacity=frozen["capacity"])
    obj["decision"]="PASS" if allowed(obj,ARM) else "STOP"
    return obj


def execute(run):
    frozen,rev,cohorts=preflight()
    spent=dict.fromkeys(CAPS,0.)
    bindings,models={},{}
    check_headroom(min_gib=12)
    for key,names in (("A",A),("B",[B])):
        if key=="B":
            record=read(run/"stage_a_decision.json")
            if not allowed(record,ARM):
                break
            assert record==receipt(run,frozen,rev)
        for name in names:
            tag,arm=name.split("-",1)
            case=run/name
            case.mkdir()
            f=frozen["datasets"][tag]
            n=f["train_images"]
            ds=BY_TAG[tag] if key=="A" else SimpleNamespace(name="nwpu_crowd",steps=389)
            with charge(run,key,spent,case,"train") as deadline:
                run_arms(case,f,rev,derived=Path(f["manifest"]),arms=(arm,),train_images=n,dataset=ds.name,
                         min_gib=12,freeze_path=FREEZE,shared_deadline=deadline)
                audit_updates(case,ds,frozen["schedule"],arm)
                joint,facts=seal_checkpoint(case/"training"/arm,f,arm,rev,train_images=n)
                cfg=f["plans"][arm]["deployment_config"]
                model=deploy(joint,cfg)
                bindings[name]=dict(trained=facts,deployment_state_sha256=state_sha(model),config_sha256=json_digest(cfg),
                                    removed=sorted(POINT_KEYS),synthetic=parity(joint,model,cfg))
                models[name]=model
                write_json(case/"deployment.json",bindings[name])
        write_json(run/"sealed_deployments.json",bindings)
        if key=="A":
            write_json(run/"stage_a_seals.json",bindings)
        for name in names:
            tag,arm=name.split("-",1)
            case=run/name
            f=frozen["datasets"][tag]
            assert state_sha(models[name])==bindings[name]["deployment_state_sha256"]
            with charge(run,key,spent,case,"eval") as deadline:
                check_headroom(allow_self=True,min_gib=12)
                if key=="A":
                    (case/"official").mkdir()
                    evaluate(BY_TAG[tag],arm,models[name],bindings[name],f,cohorts[tag],case/"official",deadline)
                else:
                    nw_eval(case,arm,models[name],f["plans"][arm]["deployment_config"],rev,bindings[name]["trained"],deadline)
        if key=="A":
            write_json(run/"stage_a_scope.json",dict(revision=rev,updates=7040,crops=55920,model_images=498,
                       seconds=spent[key],validation=0,downloads=0))
            record=receipt(run,frozen,rev)
            write_json(run/"stage_a_decision.json",record)
            from scripts.archive_lc049a import snapshot
            snapshot(run,frozen,record)
            if not allowed(record,ARM):
                break
    assert all(spent[k]<=v for k,v in CAPS.items())
    extra=B in bindings
    write_json(run/"scope.json",dict(revision=rev,charged=spent,updates=38160 if extra else 7040,
            crops=304640 if extra else 55920,model_images=998 if extra else 498,epochs=240 if extra else 160,
            NWPU_BJ_P_BW="COMPLETE" if extra else "NOT_RUN",NWPU_BJ_P_B="NOT_RUN",
            validation_sweeps_during_training=0,hidden_test_images=0,downloads=0))


if __name__=="__main__":
    torch.set_num_threads(2)
    action,path=sys.argv[1],Path(sys.argv[2])
    if action=="dry":
        from scripts.archive_lc049a import dry_run
        plans=read(path)
        validate(plans)
        dry_run(dict(datasets=plans,capacity=capacity_rows(plans)))
    elif action=="archive":
        from scripts.archive_lc049a import archive
        archive(path)
    elif action=="execute":
        execute(path)
    elif action=="preflight":
        frozen,revision,cohorts=preflight()
        assert {k:len(v) for k,v in cohorts.items()} == {"SHB":316,"SHA":182}
        print("Startup checks passed", revision, frozen["order"], flush=True)
    elif action=="freeze":
        freeze(path)
