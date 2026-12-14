"""One serial LC-053A attempt. One shared training and evaluation budget."""
import sys
import traceback
import signal
from contextlib import contextmanager,redirect_stdout,redirect_stderr
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from loopcrowd.experiment import write_json, state_sha, uj_dataset
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.calibration import json_digest
from loopcrowd.training import auxiliary_weight
from scripts.archive_lc014a import table
from scripts.eval_lc028a import deploy, parity, POINT_KEYS
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, check_headroom, run_arms, seal_checkpoint
from scripts.run_lc030a import BY_TAG, LOCKED, block_hashes
from scripts.run_lc038a import stamp, evaluate, init
from scripts.run_lc046a import FIELDS, REF
from scripts.prepare_lc053a import DEST, FREEZE, ORDER, ARMS, OLD, SHARED, DATASETS, read, verify, aligned
from scripts.prepare_lc014a import need

BASE="609064df3bb0b2d637fdab54682368e20d2f1330"
SOURCES={"LC-052A":BASE,"LC-037A":"ef1f66767d648ce8a893f826cb3efc9489c1e102",
         "LC-038A":"d01e513dc8b8095192139418129b75ddd82deeba",
         "LC-047A":"62306f3b62a82e7420738d35897bb5c600257a6b","LC-046A":"2ab491b2c772319150b5738c318a9be453792bf2",
         "LC-040A":"1ae02b7783b0d11cfa23d7af08fe623dad3c031d"}
CAPS={"combined":10800}
ANALYSIS=dict(seeds=[42,43,44],contrast="BJ-P minus UJ-P",ddof=1,threshold="three-seed UJ-P mean",
              effects=["BJ minus UJ","BJ-P minus UJ-P","UJ-P minus UJ","BJ-P minus BJ","interaction"],
              primary={"mae":"<","rmse":"<=","game3":"<="},prefix_rtol=.01,prefix_atol=1e-6)


def validate(plans):
    assert list(plans)==["SHB","SHA"]
    for ds in DATASETS:
        f=plans[ds.tag]
        assert f["train_images"]==ds.train_images and list(f["plans"])==list(ARMS)
        assert json_digest(aligned(ds.tag,f["density_tertiles"],{}))==f["control_digest"]
        assert len(f["controls"])==10 and set(f["gates"])==set(ANALYSIS["primary"])
        for a,p in f["plans"].items():
            cfg=p["config"]
            assert uj_dataset(cfg)==ds.name and cfg["seed"]==int(a[-2:])
            assert json_digest(cfg)==p["config_sha256"] and json_digest(p["deployment_config"])==p["deployment_config_sha256"]
            joint,rng=init(cfg)
            assert state_sha(joint)==p["initial_sha256"] and json_digest(rng.tolist())==p["rng_sha256"]
            assert state_sha(deploy(joint,p["deployment_config"]))==p["deployment_initial_sha256"]
            assert len(p["removed"])==6 and len(p["synthetic"])==8 and len(p["train_exposure"])==80
            assert p["prefix_source"]=="UJ"+a[-2:] and np.asarray(p["uj_prefix"]).shape==(40,2)
            assert [p[k] for k in ("parameters","deployment_parameters","deployment_flops")]==[2971739,2969793,40364195840]
            assert block_hashes(joint)==p["block_core_sha256"] and len(set(block_hashes(joint)))==4


def freeze(tests):
    rev=git("rev-parse","HEAD")
    assert git("rev-parse","HEAD^")==BASE and not git("status","--porcelain") and not FREEZE.exists()
    for stage,sha in SOURCES.items():
        git("merge-base","--is-ancestor",sha,BASE)
        assert not git("diff","--name-only",sha,"--","reports/"+stage)
    assert not git("diff","--name-only",BASE,"--",*LOCKED)
    plans=read(Path("../lc053a-plans.json"))
    for required in ("621 passed","fingerprints are byte identical","archive and seed SD null PASS",
                     "SHA ten archived states and seals PASS","SHB ten archived states and seals PASS",
                     "Plan digest "+json_digest(plans)):
        assert required in tests.read_text(),required
    validate(plans)
    paths=[Path(p) for p in git("ls-files","src","scripts").splitlines() if p.endswith(".py")]
    paths+=[tests,DEST/"protocol.md",Path("tests/test_lc053a.py"),Path("scripts/worker_lc053a.sh"),
            OLD/"seed_summary.csv",OLD/"seed_metrics.csv",OLD/"freeze.json",REF/"freeze.json",REF/"resources.csv",
            Path("reports/LC-047A/metrics.csv"),Path("reports/LC-046A/freeze.json")]
    paths.extend([SHARED/"freeze.json",SHARED/"seed_summary.csv",SHARED/"resources.csv",Path("reports/LC-046A/resources.csv")])
    for stage in SOURCES:
        paths.append(Path("reports")/stage/"evidence.json")
    for ds in DATASETS:
        f=plans[ds.tag]
        f.update(implementation_commit=rev,torch=torch.__version__,manifest=str(ds.derived))
        paths+=[ds.source,ds.derived,ds.destination/"results/per_image.csv",OLD/ds.tag/"per_image.csv",
                OLD/ds.tag/"training/sealed.json",REF/ds.tag/"predictions.jsonl"]
        paths.extend(Path("reports/LC-"+n+"A")/ds.tag/"predictions.jsonl" for n in ("045","046"))
        for k in ("BJ-P43","BJ-P44"):
            paths.append(SHARED/(ds.tag+"-"+k)/"predictions.jsonl")
        for k in ("UJ43","UJ44"):
            paths.extend(OLD/ds.tag/"training"/k/name for name in ("history.json.gz","run_manifest.json.gz"))
    write_json(FREEZE,dict(issue=163,analysis=ANALYSIS,base=BASE,archives=SOURCES,implementation_commit=rev,tests=evidence_ref(tests),
        datasets=plans,plan_digest=json_digest(plans),order=ORDER,caps=CAPS,seconds=10800,min_free_gib=12,
        updates=14080,crops=111840,model_images=996,bootstrap=dict(seed=2000,draws=2000),
        schedule=[{"epoch":e,"lambda":auxiliary_weight(e)} for e in range(1,81)],
        sources={str(p):evidence_ref(p) for p in paths}))


def preflight():
    frozen=read(FREEZE)
    rev=git("rev-parse","HEAD")
    assert git("rev-parse","HEAD^")==frozen["implementation_commit"]
    assert frozen["order"]==ORDER and frozen["caps"]==CAPS
    assert frozen["archives"]==SOURCES and frozen["base"]==BASE==git("rev-parse","HEAD^^")
    assert frozen["bootstrap"]==dict(seed=2000,draws=2000) and frozen["issue"]==163
    assert all(evidence_ref(Path(p))==v for p,v in frozen["sources"].items())
    plans=frozen["datasets"]
    assert json_digest(plans)==frozen["plan_digest"]
    assert frozen["analysis"]==ANALYSIS
    assert frozen["schedule"]==[{"epoch":e,"lambda":auxiliary_weight(e)} for e in range(1,81)]
    assert [frozen[k] for k in ("seconds","updates","crops","model_images","min_free_gib")]==[10800,14080,111840,996,12]
    validate(plans)
    cohorts={}
    for tag,f in plans.items():
        assert check_binding(f,derived=Path(f["manifest"]))==rev
        _,cohorts[tag]=verify(BY_TAG[tag],f)
    return frozen,rev,cohorts


def audit_updates(case, ds, schedule, arm):
    history = read(case/"training"/arm/"history.json")
    need(len(history) == 80, "missing training epochs")
    for h, spec in zip(history, schedule, strict=True):
        terms = np.asarray(h["auxiliary_updates"])
        need(terms.shape == (ds.steps, len(FIELDS)) and np.isfinite(terms).all()
             and h["epoch"] == spec["epoch"] and np.all(terms[:, 0] == np.float32(spec["lambda"])),
             "progressive coefficient or trace mismatch")
        coef, raw, weighted, density, mid, final, hqr, qp, qpc = terms.T
        np.testing.assert_allclose(raw, final + .25*mid + .05*hqr + .02*qp + .05*qpc, rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(weighted, coef*raw, rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(weighted+density, np.asarray(h["full_shb_updates"])[:, 0], rtol=2e-6, atol=1e-6)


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


def execute(run):
    frozen,rev,cohorts=preflight()
    spent=dict.fromkeys(CAPS,0.)
    bindings,models={},{}
    check_headroom(min_gib=12)
    for name in ORDER:
        tag,arm=name.split("-",1)
        key="combined"
        case=run/name
        case.mkdir()
        f=frozen["datasets"][tag]
        n=f["train_images"]
        with charge(run,key,spent,case,"train") as deadline:
            run_arms(case,f,rev,derived=Path(f["manifest"]),arms=(arm,),train_images=n,
                     dataset=BY_TAG[tag].name,min_gib=12,
                     freeze_path=FREEZE,shared_deadline=deadline)
            audit_updates(case,BY_TAG[tag],frozen["schedule"],arm)
            joint,facts=seal_checkpoint(case/"training"/arm,f,arm,rev,train_images=n)
            cfg=f["plans"][arm]["deployment_config"]
            model=deploy(joint,cfg)
            trained=block_hashes(joint)
            assert len(set(trained))==4 and trained==block_hashes(model)
            bindings[name]=dict(trained=facts,trained_ema_core_sha256=trained,initial_core_sha256=f["plans"][arm]["block_core_sha256"],deployment_state_sha256=state_sha(model),config_sha256=json_digest(cfg),
                                removed=sorted(POINT_KEYS),synthetic=parity(joint,model,cfg))
            models[name]=model
            write_json(case/"deployment.json",bindings[name])
    write_json(run/"sealed_deployments.json",bindings)
    for name in ORDER:
        tag,arm=name.split("-",1)
        assert state_sha(models[name])==bindings[name]["deployment_state_sha256"]
        case=run/name
        f=frozen["datasets"][tag]
        with charge(run,"combined",spent,case,"eval") as deadline:
            check_headroom(allow_self=True,min_gib=12)
            (case/"official").mkdir()
            evaluate(BY_TAG[tag],arm,models[name],bindings[name],f,cohorts[tag],case/"official",deadline)
    assert all(spent[k]<=v for k,v in CAPS.items())
    write_json(run/"scope.json",dict(revision=rev,charged=spent,updates=14080,crops=111840,model_images=996,
               validation_sweeps_during_training=0,hidden_test_images=0,downloads=0))


if __name__=="__main__":
    torch.set_num_threads(2)
    action,path=sys.argv[1],Path(sys.argv[2])
    if action=="dry":
        from scripts.archive_lc053a import dry_run
        plans=read(path)
        validate(plans)
        dry_run(dict(analysis=ANALYSIS,datasets=plans))
    elif action=="archive":
        from scripts.archive_lc053a import archive
        archive(path)
    elif action=="execute":
        execute(path)
    elif action=="preflight":
        frozen,revision,cohorts=preflight()
        assert {k:len(v) for k,v in cohorts.items()} == {"SHB":316,"SHA":182}
        print("Startup checks passed", revision, frozen["order"], flush=True)
    elif action=="freeze":
        freeze(path)
