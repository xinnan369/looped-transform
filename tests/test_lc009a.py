import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.data import TrainingCrops
from loopcrowd.experiment import file_sha, make_model, provenance, read_config
from loopcrowd.grouped_validation import grouped_validation
from loopcrowd.hqr import rank_loss, ranking_masks
from loopcrowd.lcsr_diagnostic import HQRLedger
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.targets import point_loss, point_targets
from loopcrowd.training import fit, supervised_point_loss
from scripts.archive_lc008f import coordinate_rows
from scripts.archive_lc009a import archive, hqr_decision, strict_checks
from scripts.prepare_lc007l import SCREEN as LN_SCREEN, controls
from scripts.run_lc007d import read_json
from scripts.run_lc009a import CONFIG, SCREEN, authorize


CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def no_steps(monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(torch.optim.AdamW,"step",lambda *a,**k: pytest.fail("unexpected optimizer step"))


def fixture_models():
    config = read_config(CONFIG)
    old = {k:v for k,v in config.items() if k != "hqr"}
    torch.manual_seed(42)
    base = make_model(old,False).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    candidate = make_model(config,False).eval()
    assert torch.equal(rng,torch.get_rng_state())
    return base,candidate,config


@pytest.mark.parametrize("bf16",[False,True])
def test_native_anchor_fixed_logits_and_decode_calls(bf16):
    base,hqr,_ = fixture_models()
    source = base.state_dict()
    assert len(source)==93 and sum(p.numel() for p in hqr.parameters())==1599706
    torch.testing.assert_close(source,{k:hqr.state_dict()[k] for k in source},atol=0,rtol=0)
    assert not hqr.coordinate_update.weight.any() and not hqr.coordinate_update.bias.any()
    calls = []
    keys = ("fuse","point_logits","point_offsets","coordinate_update")
    hooks = [getattr(hqr,k).register_forward_hook(lambda *x,tag=k:calls.append(tag)) for k in keys]
    x = torch.randn(1,3,24,32)
    with torch.inference_mode(), torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
        legacy = base.forward_depth_stages(x,diagnostic=True)
        for fn,expect in ((lambda:{"final":hqr(x)},(2,1,2,1)),(lambda:hqr.forward_depth_stages(x),(2,2,2,1)),
                          (lambda:hqr.forward_depth_stages(x,diagnostic=True,native_geometry=True),(4,4,4,1))):
            calls.clear()
            found = fn()
            assert tuple(calls.count(k) for k in keys)==expect
            for stage, row in found.items():
                torch.testing.assert_close(row["logits"],legacy[stage]["logits"],atol=0,rtol=0)
                old = legacy[stage]["offsets"]
                torch.testing.assert_close(row["offsets"].to(old.dtype),old,atol=0,rtol=0)
            torch.testing.assert_close(found["final"]["offsets"],hqr(x)["offsets"],atol=0,rtol=0)
        torch.testing.assert_close(found["final"]["offsets"],found["final"]["native_offsets"],atol=0,rtol=0)
    for hook in hooks:
        hook.remove()


def test_bounded_residual_native_and_midpoint_gradient():
    _,hqr,_ = fixture_models()
    midpoint = torch.zeros(1,4,1,1,requires_grad=True)
    native = torch.full((1,4,1,1),-.25,requires_grad=True)
    feature = torch.zeros(1,192,1,1)
    with torch.no_grad():
        hqr.coordinate_update.weight[:,192:]=.25
    _,d,u = hqr._hqr_offsets(feature,midpoint.sigmoid(),native)
    grad = torch.autograd.grad(u.sum(),(midpoint,native,hqr.coordinate_update.weight))
    assert all(g.abs().sum()>0 for g in grad)
    assert d.abs().max()<=.5
    with torch.no_grad():
        hqr.coordinate_update.bias.fill_(1000)
    _,d,u = hqr._hqr_offsets(feature,midpoint.sigmoid(),native)
    assert d.max()==.5 and (4*(u.flatten()-native.sigmoid().flatten())).max().item()==pytest.approx(4*math.tanh(.125),abs=3e-7)
    with torch.no_grad():
        hqr.coordinate_update.bias.fill_(-1000)
    _,d,u = hqr._hqr_offsets(feature,midpoint.sigmoid(),native)
    assert d.min()==-.5 and torch.isfinite(u).all()
    with pytest.raises(ValueError,match="nonfinite"):
        hqr._hqr_offsets(feature,midpoint.sigmoid(),torch.full_like(native,float("inf")))


def batch_target(points, *, valid_width=16, valid_height=12):
    return {k:v.unsqueeze(0) for k,v in point_targets(points,20,12,valid_width=valid_width,valid_height=valid_height,
                                                       spacings=[8.]*len(points)).items()}


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_history_stable_selection_and_rank_gradients(dtype):
    target = batch_target([[1.,1.],[2.,1.],[3.,1.]])
    assert target["overflow"]==1
    shape = target["labels"].shape
    early = torch.full(shape,-8.,dtype=dtype)
    late = torch.full(shape,-9.,dtype=dtype)
    early[0,0,2,0]=early[0,0,2,1]=early[0,1,2,0]=8.
    early[0,0,1,1]=1000.  # Occupied-cell dilation.
    early[0,0,2,4]=1000.  # Padding.
    late[0,0,0,0]=-1000.; late[0,1,0,0]=1000.
    early.requires_grad_(); late.requires_grad_()
    p,n,selected,k = ranking_masks(early,late,target)
    assert k.item()==2 and not n.reshape(shape)[0,0,1,1] and not n.reshape(shape)[0,0,2,4]
    assert selected.reshape(shape).nonzero().tolist()==[[0,0,2,0],[0,0,2,1]]
    offsets = target["offsets"].clone()
    offsets[0,1,0,0,0] = .5  # Keep the second positive nonzero quality.
    offsets.requires_grad_()
    stats = {}
    loss = rank_loss({"logits":early},{"logits":late,"offsets":offsets,"hqr_residual":torch.zeros(1)},target,stats)
    dz,de,dxy = torch.autograd.grad(loss,(late,early,offsets),allow_unused=True)
    assert de is None and dxy is None and loss.dtype==torch.float32 and torch.isfinite(loss)
    g = dz.flatten(1)
    assert (g[p]<=0).all() and (g[selected]>0).all() and not g[~(p|selected)].any()
    assert stats["hqr_positive_weight"]>=.5


def test_empty_per_crop_average_and_low_quality_weight_floor():
    one = batch_target([[1.,1.]])
    no_positive = batch_target([])
    no_negative = batch_target([[1.,1.]],valid_width=4,valid_height=8)
    target = {k:torch.cat([t[k] for t in (one,no_positive,no_negative)]) for k in one}
    # An outlying coordinate is used only to test the detached quality floor.
    target["dqs_gt_xy"][0,0,:,0,0]=100.
    z = torch.zeros_like(target["labels"],requires_grad=True)
    stats = {}
    value = rank_loss({"logits":z.detach()},{"logits":z,"offsets":target["offsets"],"hqr_residual":torch.zeros(1)},target,stats)
    assert stats["hqr_empty_crops"]==2
    assert value.item()==pytest.approx(math.log(2)/3)
    masked = {k:v[:1].clone() for k,v in target.items()}
    masked["valid"][:]=False
    zz = z[:1].detach().clone().requires_grad_()
    result = rank_loss({"logits":zz},{"logits":zz,"offsets":masked["offsets"]},masked)
    grad, = torch.autograd.grad(result,zz)
    assert result.item()==0 and not grad.any()
    z1=z[:1].detach()
    stats={}
    rank_loss({"logits":z1},{"logits":z1,"offsets":one["offsets"],"hqr_residual":torch.zeros(1)},
              {k:v[:1] for k,v in target.items()},stats)
    assert stats["hqr_positive_weight"]==.5


def test_full_image_spacing_and_binary_loss_routing(tmp_path):
    _,model,config=fixture_models()
    Image.new("RGB",(24,16)).save(tmp_path/"tile.png")
    rec=Record("k","fixture","train","tile.png",24,16,[[7.5,1.],[8.5,1.],[8.5,1.],[9.,1.],[15.,1.]])
    crops=TrainingCrops([rec],tmp_path,config|{"train_crop_size":16},1)
    crops.origin=lambda *args:(8,0)
    tile,target=crops[0]
    assert target["overflow"]==1 and target["dqs_spacing"][0,0,0]==.5
    batch={k:v.unsqueeze(0) for k,v in target.items()}
    stats={}
    objective=supervised_point_loss(model,tile[None],batch,config,stats)
    predictions=model.forward_depth_stages(tile[None])
    old_final=point_loss(predictions["final"],batch)
    old_early=point_loss(predictions["early"],batch)
    torch.testing.assert_close(stats["final_loss"],old_final.detach())
    torch.testing.assert_close(objective,old_final+.25*old_early+.05*stats["hqr_rank_loss"])
    assert old_early.detach()==stats["early_loss"]


@pytest.mark.parametrize("enabled",[True,False])
def test_objective_resume_mismatch(tmp_path,enabled):
    cfg=read_config(CONFIG)|{"pretrained":False}
    old={k:v for k,v in cfg.items() if k!="hqr"}
    use,save=(cfg,old) if enabled else (old,cfg)
    image=tmp_path/"tile.png"
    Image.new("RGB",(8,8)).save(image)
    manifest=tmp_path/"fixture.jsonl"
    write_manifest(manifest,[Record(k,"fixture",k,image.name,8,8,[]) for k in ("train","val")])
    torch.save(dict(config=save,data_sha256=file_sha(manifest),git_commit=provenance(use,CPU,manifest)["git_commit"]),tmp_path/"last.pt")
    with pytest.raises(ValueError,match="resume requires matching"):
        fit(use,manifest,tmp_path,CPU,resume=True)


def test_same_forward_seal_and_gate_edges(tmp_path):
    _,model,cfg=fixture_models()
    file=tmp_path/"tile.png"
    Image.new("RGB",(34,21)).save(file)
    row=Record("a","fixture","val",file.name,34,21,[[2.,2.]])
    with torch.no_grad(): model.point_logits.bias.fill_(.6)
    cfg=cfg|{"tile_size":32,"tile_overlap":8,"precision":"fp32"}
    ledger=HQRLedger(tmp_path/"ledger",[row],dict(git_commit="x",config_sha256="a",data={"sha256":"b"}),7200)
    kwargs=dict(staged=True,boundaries=(1.,2.),check=lambda:None)
    assert grouped_validation(model,[row],tmp_path,cfg,CPU,**kwargs)==grouped_validation(model,[row],tmp_path,cfg,CPU,hqr_ledger=ledger,**kwargs)
    checkpoint=tmp_path/"dummy.pt"; checkpoint.write_bytes(b"fixture")
    ledger.seal(checkpoint,40,7200,ledger.validate())
    with np.load(ledger.directory/"00.npz",allow_pickle=False) as handle:
        data=dict(handle)
    assert "stage3_pair_xy" not in data
    np.testing.assert_array_equal(data["final_pair_xy"][:,0],data["final_pair_xy"][:,1])
    assert not data["final_pair_residual_logits"].any()
    assert data["final_pair_native_logits"].shape == data["final_pair_refined_offsets"].shape
    assert len(coordinate_rows(data,"final",data["points"],{})[0])==20
    rules=json.loads(SCREEN.read_text())["decision"]
    values={k:rules[f"u768_{k}"] for k in ("rmse","fp","fn")}
    assert not any(strict_checks(values,{"sample_mae_cv":rules["u768_mae_cv"]},rules).values())
    assert all(strict_checks({k:v-1e-9 for k,v in values.items()},{"sample_mae_cv":.01},rules).values())


def test_exact_authorization_and_partial_stop(tmp_path):
    plan=json.loads(SCREEN.read_text())
    owner={k:plan[k] for k in ("issue","recipe_file_sha256","recipe_sha256","manifest_sha256","weight_sha256","initial_sha256")}|dict(
        code_commit="head",source_tree="tree",reviewed_commit="head",technical_review="https://github.com/xinnan369/looped-transform/pull/58#pullrequestreview-1",
        owner_message_ref="test",approved_at="test",approval_scope=plan["scope"],limits=plan["limits_if_approved"],
        config_sha256="plan",freeze_manifest_sha256="freeze")
    authorize(owner,plan,"plan","head","tree","freeze")
    with pytest.raises(ValueError):
        authorize(owner|{"issue":55},plan,"plan","head","tree","freeze")
    attempt=tmp_path/"attempt"; attempt.mkdir()
    (attempt/"runner.log").write_text("fixture")
    assert not archive(attempt,tmp_path/"no-manifest",tmp_path/"out")
    assert json.loads((tmp_path/"out/evidence.json").read_text())["next_execution"]=="STOP"


def test_default_off_and_frozen_unshared_reference(tmp_path):
    config = read_config(CONFIG)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config | {"hqr": False}), encoding="utf-8")
    assert read_config(path) == {k: v for k, v in config.items() if k != "hqr"}
    for variant in ("lcsr", "qacs", "dqs", "lcpr"):
        path.write_text(json.dumps(config | {variant: True}), encoding="utf-8")
        with pytest.raises(ValueError):
            read_config(path)
    _, (unshared, _) = controls(read_json(LN_SCREEN))
    rules = read_json(SCREEN)["decision"]
    training = [r | {"hqr_total_final_loss": r["final_loss"]} for r in unshared["training"]]
    result = hqr_decision(training, unshared["metrics"], {"U768": unshared}, rules)
    assert result["decision"] == "fail" and result["next_execution"] == "STOP"
    assert all(not result["checks"][k] for k in ("rmse", "fp", "fn", "cv_below_u"))


@pytest.mark.skipif(os.name=="nt",reason="POSIX wrapper")
def test_wrapper_dummy_exit(tmp_path):
    script=Path("scripts/run_lc009a.sh")
    assert b"\r" not in script.read_bytes()
    subprocess.run(["bash","-n",str(script)],check=True)
    dummy=tmp_path/"python"; dummy.write_text("#!/bin/sh\nexit 23\n"); dummy.chmod(0o700)
    auth=tmp_path/"auth.json"; auth.write_text("{}")
    dest=tmp_path/"result"
    job=subprocess.run(["bash",str(script),str(auth),"unused",str(dest)],env=os.environ|{"PATH":f"{tmp_path}:{os.environ['PATH']}"})
    assert job.returncode==23 and (dest/"exit_status.txt").read_text().strip()=="23"
