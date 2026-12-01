from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image
import pytest
import torch

from loopcrowd.experiment import file_sha, make_model, provenance, read_config
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.qpr import RECOVERY_FLOOR, REASONS, qpr_loss, selection
from loopcrowd.training import fit, supervised_point_loss
from scripts.archive_lc008f import historical_tables
from scripts.archive_lc009f import close_out, decision, references
from scripts.run_lc007d import read_json
from scripts.run_lc009f import CONFIG, SCREEN, authorize
from test_lc009e import fixture


@pytest.fixture(autouse=True)
def no_steps(monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(torch.optim.AdamW,"step",lambda *a,**k:pytest.fail("unexpected optimizer step"))


def predictions(target,z3=1.,z4=-2.,dtype=torch.float32):
    return tuple(dict(logits=torch.full_like(target["labels"],logit,dtype=dtype).requires_grad_(),
                      offsets=target["offsets"].clone().to(dtype).requires_grad_()) for logit in (z3,z4))


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
@pytest.mark.parametrize("case",["retention","recovery"])
def test_exact_floor_and_positive_only_gradient(dtype,case):
    target=fixture([(3.,5.)],[8.])
    t,f=predictions(target,z3=1. if case=="retention" else -2.,dtype=dtype)
    if case=="recovery":
        with torch.no_grad():
            t["offsets"][0,0,0,1,0]=.25
    diagnostics={}
    loss=qpr_loss(t,f,target,diagnostics)
    gz,gt,go3,go4=torch.autograd.grad(loss,(f["logits"],t["logits"],t["offsets"],f["offsets"]),allow_unused=True)
    floor=1. if case=="retention" else RECOVERY_FLOOR
    assert loss.item()==pytest.approx(.5*(floor+2)**2)
    assert gt is go3 is go4 is None
    assert gz.nonzero().tolist()==[[0,0,1,0]]
    assert gz[0,0,1,0].item()==pytest.approx(-floor-2,abs=.008)
    assert diagnostics[f"qpr_{case}"]==diagnostics[f"qpr_{case}_violating"]==1
    assert sum(diagnostics[f"qpr_{key}"] for key in REASONS)==1


def test_strict_half_exact_operating_point_and_regression():
    target=fixture([(3.,5.)],[4.])
    t,f=predictions(target,z3=torch.logit(torch.tensor(.30)).item())
    with torch.no_grad():
        t["offsets"][0,0,0,1,0]=.25
    chosen=selection(t,f,target)
    assert chosen["q3"].item()==0 and chosen["recovery"].item()
    with torch.no_grad():
        t["logits"].fill_(1.)
        t["offsets"].copy_(target["offsets"])
        f["offsets"][0,0,0,1,0]=.5
    assert selection(t,f,target)["q4"].item()<10
    assert not selection(t,f,target)["retention"].item()
    with torch.no_grad():
        f["offsets"][0,0,0,1,0]=.25
    assert not selection(t,f,target)["good4"].item()


def test_weak_stage3_can_be_ambiguous_but_final_must_be_unique():
    target=fixture([(3.,5.),(5.1,5.)],[4.,4.])
    t,f=predictions(target,z3=-2.)
    with torch.no_grad():
        t["offsets"][0,0,0,1,0]=.99
    selected=selection(t,f,target)
    assert selected["recovery"].tolist()==[True,False]
    target=fixture([(4.2,5.),(3.8,5.),(4.3,5.),(4.4,5.)],[8.]*4,left=4)
    t,f=predictions(target)
    stats={}
    assert qpr_loss(t,f,target,stats).item()==0
    assert stats["qpr_final_ambiguous"]==2


def test_padding_and_nonviolating_connected_empty_crops():
    target=fixture([(5.,5.)],[8.],valid=(6,16))
    t,f=predictions(target,z4=2.)
    value=qpr_loss(t,f,target)
    gradient,=torch.autograd.grad(value,f["logits"])
    assert value.item()==0 and not gradient.any()
    with torch.no_grad():
        f["offsets"][0,0,0,1,1]=.75
    diag={}
    assert qpr_loss(t,f,target,diag).item()==0 and diag["qpr_final_frame"]==1
    empty=fixture([],[])
    t,f=predictions(empty)
    value=qpr_loss(t,f,empty)
    gradient,=torch.autograd.grad(value,f["logits"])
    assert value.item()==0 and not gradient.any()


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_extreme_finite_logits_and_below_floor_gradient(dtype):
    target=fixture([(3.,5.)],[8.])
    t,f=predictions(target,z3=1000.,z4=-1000.,dtype=dtype)
    value=qpr_loss(t,f,target)
    gradient,=torch.autograd.grad(value,f["logits"])
    assert value.item()==2_000_000 and gradient.min().item()==-2000


@pytest.mark.parametrize("bf16",[False,True])
def test_same_forward_teacher_diagnostic_parity_and_cache_gradients(bf16):
    torch.manual_seed(42)
    config=read_config(CONFIG)
    model=make_model(config,False).train()
    off,diagnostic=deepcopy(model),deepcopy(model)
    x=torch.randn(2,3,16,16)
    rng=torch.get_rng_state()
    calls=[]
    hook=model.fuse.register_forward_hook(lambda m,a,v:calls.append((torch.is_grad_enabled(),torch.is_autocast_cache_enabled())))
    with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16,cache_enabled=True):
        a=model.forward_depth_stages(x,qpr_teacher=True)
        b=off.forward_depth_stages(x)
        c=diagnostic.forward_depth_stages(x,diagnostic=True)
        assert torch.is_autocast_cache_enabled()
    hook.remove()
    assert calls==[(True,True),(False,False),(True,True)]
    assert set(a)=={"early","qpr_teacher","final"}
    torch.testing.assert_close(a["qpr_teacher"],c["stage3"],rtol=0,atol=0)
    assert all(not v.requires_grad for v in a["qpr_teacher"].values())
    torch.testing.assert_close({k:a[k] for k in b},b,rtol=0,atol=0)
    ga=torch.autograd.grad(a["final"]["logits"].float().sum()+a["final"]["offsets"].sum(),tuple(model.parameters()))
    gb=torch.autograd.grad(b["final"]["logits"].float().sum()+b["final"]["offsets"].sum(),tuple(off.parameters()))
    torch.testing.assert_close(ga,gb,rtol=0,atol=0)
    torch.testing.assert_close(model.state_dict(),off.state_dict(),rtol=0,atol=0)
    assert torch.equal(torch.get_rng_state(),rng)
    model.eval()
    assert set(model(x))=={"logits","offsets"}
    with pytest.raises(ValueError,match="training path"):
        model.forward_depth_stages(x,qpr_teacher=True)


def test_teacher_first_cast_preserves_final_gradients_and_restores_cache_on_failure(monkeypatch):
    model=make_model(read_config(CONFIG),False)
    p2=torch.ones(1,64,4,4)
    tokens=torch.ones(1,2,2,192)
    with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=True):
        teacher=model._detached_points(p2,tokens)
        final=model._decode(p2,tokens)
        assert torch.is_autocast_cache_enabled() and not teacher["logits"].requires_grad
        assert all(g is not None for g in torch.autograd.grad(final["logits"].float().sum(),
                                                             (model.fuse[0].weight,model.point_logits.weight)))
    def fail(*args):
        assert not torch.is_autocast_cache_enabled()
        raise RuntimeError("fixture fault")
    monkeypatch.setattr(model,"_decode",fail)
    for mode in (True,False):
        with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=mode):
            with pytest.raises(RuntimeError,match="fixture fault"):
                model._detached_points(p2,tokens)
            assert torch.is_autocast_cache_enabled()==mode


def test_original_training_objective_and_gradient_with_zero_auxiliary_weight(monkeypatch):
    import loopcrowd.training as training
    config=read_config(CONFIG)
    old={k:v for k,v in config.items() if k!="qpr"}
    target=fixture([(3.,5.)],[8.])
    a=make_model(config,False).train()
    b=deepcopy(a)
    image=torch.zeros(1,3,16,16)
    monkeypatch.setattr(training,"QPR_WEIGHT",0.)
    da,db={},{}
    va=supervised_point_loss(a,image,target,config,da)
    vb=supervised_point_loss(b,image,target,old,db)
    torch.testing.assert_close(va,vb,rtol=0,atol=0)
    torch.testing.assert_close(torch.autograd.grad(va,tuple(a.parameters())),
                               torch.autograd.grad(vb,tuple(b.parameters())),rtol=0,atol=0)
    assert all(torch.equal(value,da[key]) for key,value in db.items())


@pytest.mark.parametrize("enabled",[True,False])
def test_resume_mismatch_guard(tmp_path,enabled):
    config=read_config(CONFIG)|{"pretrained":False}
    off={k:v for k,v in config.items() if k!="qpr"}
    use,save=(config,off) if enabled else (off,config)
    cpu=torch.device("cpu")
    Image.new("RGB",(8,8)).save(tmp_path/"tile.png")
    manifest=tmp_path/"fixture.jsonl"
    write_manifest(manifest,[Record(k,"fixture",k,"tile.png",8,8,[]) for k in ("train","val")])
    torch.save(dict(config=save,data_sha256=file_sha(manifest),git_commit=provenance(use,cpu,manifest)["git_commit"]),
               tmp_path/"last.pt")
    with pytest.raises(ValueError,match="resume requires matching"):
        fit(use,manifest,tmp_path,cpu,resume=True)


def test_config_archival_gates_and_parent_review_rejection(tmp_path):
    plan=read_json(SCREEN)
    raw=read_json(CONFIG)
    cfg=tmp_path/"recipe.json"
    for changes in ({"qp_lcu":False},{"qpr":1},{"prs":True}):
        cfg.write_text(json.dumps(raw|changes))
        with pytest.raises(ValueError):
            read_config(cfg)
    extra,_=references()
    q=extra["QP-LCU"]
    training=[dict(row,qpr_total_final_loss=row["qp_total_final_loss"],qpr_retention=0,qpr_recovery=0,
                   qpr_retention_violating=0,qpr_recovery_violating=0) for row in q["training"]]
    outcome=decision(training,q["metrics"],historical_tables()|extra,plan["decision"])
    assert outcome["checks"]["mae"] and not outcome["checks"]["high_fn"] and outcome["next_execution"]=="STOP"
    assert not close_out(tmp_path,tmp_path/"missing",tmp_path/"archive")
    auth={k:plan[k] for k in ("issue","recipe_file_sha256","recipe_sha256","manifest_sha256","weight_sha256","initial_sha256")}
    auth.update(owner_message_ref="fixture",approved_at="fixture",approval_scope=plan["scope"],limits=plan["limits_if_approved"],
                config_sha256="plan",source_tree="tree",code_commit="head",reviewed_commit="head",freeze_manifest_sha256="freeze",
                technical_review="https://github.com/xinnan369/looped-transform/pull/66#pullrequestreview-1")
    with pytest.raises(ValueError,match="parent review"):
        authorize(auth,plan,"plan","head","tree","freeze")


@pytest.mark.skipif(sys.platform=="win32" or shutil.which("timeout") is None,reason="requires WSL GNU timeout")
def test_qpr_lf_wrapper_exit(tmp_path):
    script=Path("scripts/run_lc009f.sh")
    assert b"\r" not in script.read_bytes()
    subprocess.run(["bash","-n",str(script)],check=True)
    dummy=tmp_path/"python"
    dummy.write_text("#!/bin/sh\nexit 23\n")
    dummy.chmod(0o700)
    auth=tmp_path/"auth.json"
    auth.write_text("{}")
    destination=tmp_path/"result"
    result=subprocess.run(["bash",str(script),str(auth),"unused",str(destination)],timeout=5,
                          env=os.environ|{"PATH":f"{tmp_path}:{os.environ['PATH']}"})
    assert result.returncode==23 and (destination/"exit_status.txt").read_text().strip()=="23"
