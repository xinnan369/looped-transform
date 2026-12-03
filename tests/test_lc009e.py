import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from loopcrowd.data import training_spacings
from loopcrowd.crops import crop_points
from loopcrowd.experiment import file_sha, provenance, read_config
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.qp_lcu import NEIGHBORS, QP_FIELDS, build_scenes, choose, crop_metadata, full_image_hits, qp_loss, selection
from loopcrowd.targets import point_targets
from loopcrowd.training import fit, supervised_point_loss
from scripts.archive_lc008f import historical_tables
from scripts.archive_lc009e import close_out, decision, references
from scripts.run_lc009e import CONFIG, SCREEN, authorize
from scripts.run_lc007d import read_json


def fixture(points, spacing, *, left=0, top=0, size=16, valid=(16,16)):
    record = Record("fixture","synthetic","train","unused",32,32,np.asarray(points,dtype=float).reshape(-1,2).tolist())
    scene, = build_scenes([record],[np.asarray(spacing,dtype=float)])
    cropped, ids = crop_points(np.asarray(points,dtype=float).reshape(-1,2),left,top,size,return_indices=True)
    target = point_targets(cropped,size,size,valid_width=valid[0],valid_height=valid[1],spacings=np.asarray(spacing)[ids],
                           original_ids=ids,anchor_capacity=len(scene.heads))
    target.update(crop_metadata(scene,ids,(left,top),valid,target))
    return {key:t[None] for key,t in target.items()}


def single(points=((3.8,5.),), spacing=(8.,), **options):
    target = fixture(points,spacing,**options)
    offsets = torch.full_like(target["offsets"],.25)
    offsets = torch.where(target["labels"][:,:,None].bool(),target["offsets"],offsets).requires_grad_()
    z = torch.full_like(target["labels"],-4.)
    z[target["labels"].bool()] = 1.
    z[0,:,1,1] = 2. # Same detached score, original slot id breaks tie.
    return target, {"logits":z.requires_grad_(),"offsets":offsets}


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_exact_negative_only_gradient_and_stable_slot_tie(dtype):
    target,final = single()
    final["logits"] = final["logits"].detach().to(dtype).requires_grad_()
    diag = {}
    value = qp_loss(final,target,diag)
    gz,go = torch.autograd.grad(value,(final["logits"],final["offsets"]),allow_unused=True)
    assert value.item() == pytest.approx(torch.nn.functional.softplus(torch.tensor(1.)).item())
    assert go is None and gz.nonzero().tolist() == [[0,0,1,1]]
    assert gz[0,0,1,1].item() == pytest.approx(torch.tensor(1.).sigmoid().item(),abs=.004)
    assert diag["qp_selected"] == diag["qp_unique_gt"] == 1
    assert sum(diag[f"qp_anchor_tier_{i}"] for i in range(11)) == 1
    assert len(NEIGHBORS) == 16 and (0,0,0) not in NEIGHBORS


def test_exact_all_gt_ambiguity_includes_outside_and_overflow():
    target = fixture([(4.2,5.),(3.8,5.),(4.3,5.),(4.4,5.)],[8.]*4,left=4)
    xy = torch.tensor([[.8,5.]],dtype=torch.float64)
    count,_,overflow,outside = full_image_hits(xy,torch.tensor([0]),target)
    assert count.item() == 4 and overflow.item() and outside.item()
    assert sorted(target["qp_anchor_ids"][0].tolist()) == [-1,-1,0,2]


def test_strict_half_and_shifted_boundary_matches_brute_force():
    target = fixture([(5.,5.)],[8.],left=2,top=1)
    x = torch.tensor([[7.,4.],[6.9999999999,4.],[0.,0.]],dtype=torch.float64)
    count,identity,_,_ = full_image_hits(x,torch.zeros(3,dtype=torch.int64),target)
    assert count.tolist() == [0,1,0] and identity.tolist() == [-1,0,-1]


def test_quality_and_anchor_filter_protect_better_tied_and_weak_anchors():
    target,final = single()
    with torch.no_grad():
        final["logits"][0,0,1,0] = torch.logit(torch.tensor(.30))
    assert qp_loss(final,target).item() == 0
    with torch.no_grad():
        final["logits"][0,0,1,0] = 1000
        final["offsets"][0,0,:,1,0] = torch.tensor([.1, .25])
        final["offsets"][0,:,0,0,0] = torch.tensor([.95,.99])
    _,_,_,_,_,_,stats = selection(final,target)
    assert stats["qp_negative_better"] >= 1
    idx,valid=choose(torch.tensor([[2.,2.,9.]]),torch.tensor([[True,True,False]]))
    assert idx.item()==0 and valid.item()


def test_adjacent_positive_is_excluded_and_empty_keeps_graph():
    target,final = single(((3.8,5.),(5.,5.)),(8.,8.))
    loss=qp_loss(final,target)
    gz,=torch.autograd.grad(loss,final["logits"])
    assert not gz[target["labels"].bool()].any()
    target,final = single((),())
    loss=qp_loss(final,target)
    gz,=torch.autograd.grad(loss,final["logits"])
    assert loss.item() == 0 and not gz.any()


def test_padding_and_decoded_frame_check_and_reflection():
    target,final = single(valid=(6,16))
    with torch.no_grad():
        final["offsets"][0,:,0,1,1] = .75
    *_,stats=selection(final,target)
    assert stats["qp_outside_frame"] >= 2 and stats["qp_invalid"] > 0
    points=[(1.,2.),(3.,4.),(9.,5.)]
    reflected=[(15-x,y) for x,y in points]
    train=lambda pts: Record("fixture","synthetic","train","unused",16,16,[list(p) for p in pts])
    np.testing.assert_array_equal(training_spacings([train(points)])[0],training_spacings([train(reflected)])[0])


def test_config_opt_in_requires_loop_norm_and_excludes_prs(tmp_path):
    base = json.loads(Path("configs/lc009a_hqr.json").read_bytes())
    path=tmp_path/"test.json"
    for opts in ({"hqr":False,"loop_norm":False},{"prs":True},{"qp_lcu":1}):
        path.write_text(json.dumps(base|{"qp_lcu":True}|opts))
        with pytest.raises(ValueError,match="QP-LCU requires"):
            read_config(path)
    path.write_text(json.dumps(base|{"qp_lcu":False}))
    assert "qp_lcu" not in read_config(path)


def test_sparse_query_matches_full_reference_including_bin_edges():
    rng = np.random.default_rng(42)
    points = rng.uniform([.001,.001],[31.99,31.99],size=(37,2))
    spacing = rng.uniform(.1,19.,len(points))
    target = fixture(points,spacing,left=1,top=3)
    probes = np.column_stack((np.r_[rng.uniform(0,16,300),15.,15.-1e-12,15.+1e-12],np.full(303,13.)))
    xy = torch.tensor(probes,dtype=torch.float64)
    count, identity, _, _ = full_image_hits(xy,torch.zeros(len(xy),dtype=torch.long),target)
    eligible = np.linalg.norm(probes[:,None]-(points-[1,3]),axis=-1)/spacing < .50
    np.testing.assert_array_equal(count.numpy(),eligible.sum(1))
    np.testing.assert_array_equal(identity.numpy(),np.where(eligible,np.arange(len(points)),-1).max(1))


def test_training_routing_preserves_hqr_and_never_reads_an_extra_stage():
    target,output=single()
    early=output["logits"].detach().clone().requires_grad_()
    final=output|{"hqr_residual":torch.zeros(1)}
    calls=[]

    class Stub:
        def forward_depth_stages(self,image,**flags):
            calls.append(flags)
            return {"early":dict(logits=early, offsets=target["offsets"]),"final":final}

    old,new={},{}
    cfg=read_config(CONFIG)
    base=supervised_point_loss(Stub(),None,target,{k:v for k,v in cfg.items() if k!="qp_lcu"},old)
    result=supervised_point_loss(Stub(),None,target,cfg,new)
    assert calls==[{"hqr_stats":True},{"hqr_stats":True}]
    assert all(torch.equal(v,new[k]) for k,v in old.items())
    assert set(QP_FIELDS) <= new.keys()
    torch.testing.assert_close(result,base + .02*new["qp_loss"])


@pytest.mark.parametrize("enabled",[True,False])
def test_resume_rejects_mismatched_objectives(tmp_path,enabled,monkeypatch):
    monkeypatch.setattr(torch.optim.AdamW,"step",lambda *a,**k:pytest.fail("optimizer step"))
    cfg=read_config(CONFIG)|{"pretrained":False}
    old={k:v for k,v in cfg.items() if k!="qp_lcu"}
    use,save=(cfg,old) if enabled else (old,cfg)
    cpu=torch.device("cpu")
    Image.new("RGB",(8,8)).save(tmp_path/"tile.png")
    manifest=tmp_path/"fixture.jsonl"
    write_manifest(manifest,[Record(k,"fixture",k,"tile.png",8,8,[]) for k in ("train","val")])
    torch.save(dict(config=save,data_sha256=file_sha(manifest),git_commit=provenance(use,cpu,manifest)["git_commit"]),
               tmp_path/"last.pt")
    with pytest.raises(ValueError,match="resume requires matching"):
        fit(use,manifest,tmp_path,cpu,resume=True)


def test_frozen_high_recall_gate_and_partial_archive(tmp_path):
    plan=read_json(SCREEN)
    extra,_=references()
    old=extra["HQR"]
    history=[dict(row,qp_selected="0",qp_total_final_loss=row["hqr_total_final_loss"]) for row in old["training"]]
    result=decision(history,old["metrics"],historical_tables()|extra,plan["decision"])
    assert result["checks"]["mae"] and result["checks"]["rmse"] and result["checks"]["high_fn"]
    assert not result["checks"]["fn"] and not result["checks"]["nap"]
    assert result["training_pair_signal"]["total_nonzero_epochs"]==0 and result["next_execution"]=="STOP"
    assert not close_out(tmp_path,tmp_path/"missing",tmp_path/"archive")


def test_parent_review_cannot_launch_qp():
    plan=read_json(SCREEN)
    owner={k:plan[k] for k in ("issue","recipe_file_sha256","recipe_sha256","manifest_sha256","weight_sha256","initial_sha256")}
    owner.update(owner_message_ref="fixture",approved_at="fixture",approval_scope=plan["scope"],limits=plan["limits_if_approved"],
                 config_sha256="plan",source_tree="tree",code_commit="head",reviewed_commit="head",freeze_manifest_sha256="freeze",
                 technical_review="https://github.com/xinnan369/looped-transform/pull/64#pullrequestreview-123")
    with pytest.raises(ValueError,match="parent review"):
        authorize(owner,plan,"plan","head","tree","freeze")


@pytest.mark.skipif(sys.platform=="win32" or shutil.which("timeout") is None,reason="requires WSL GNU timeout")
def test_qp_lf_wrapper_preserves_dummy_exit(tmp_path):
    script=Path("scripts/run_lc009e.sh")
    assert b"\r" not in script.read_bytes()
    subprocess.run(["bash","-n",str(script)],check=True)
    dummy=tmp_path/"python"
    dummy.write_text("#!/bin/sh\nexit 23\n")
    dummy.chmod(0o700)
    auth=tmp_path/"auth.json"
    auth.write_text("{}")
    output=tmp_path/"result"
    run=subprocess.run(["bash",str(script),str(auth),"unused",str(output)],timeout=5,
                       env=os.environ|{"PATH":f"{tmp_path}:{os.environ['PATH']}"})
    assert run.returncode==23 and (output/"exit_status.txt").read_text().strip()=="23"
