"""R2 CPU-only fixtures exercise real data, loss, checkpoint and reporting entry points."""
from pathlib import Path
import json,types
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from loopcrowd import lc056a as geom
from loopcrowd.crops import crop_points
from loopcrowd.data import collate_crop_bins
from loopcrowd.manifest import Record
from loopcrowd.qp_lcu import full_image_hits
from loopcrowd.density_regression import density_loss
from loopcrowd.lc055a_loss import target8
from loopcrowd.experiment import make_model,seed_all
from scripts.lc055a_train import FactorialCrops,bindings as parent_bindings
from scripts.lc056a_train import adaptive_loss,bindings
from scripts.prepare_lc055a import newplan as oldplan
from scripts.prepare_lc056a import newplan,ORDER,STEPS
from scripts.stats_lc056a import ordering, stats
from scripts.prepare_lc054a import csvrows
from test_lc055a import sample
def make_rec(tmp):
    y,x=np.mgrid[:667,:965]
    a=np.stack([x%256,y%256,(x+y)%256],axis=-1).astype("uint8");Image.fromarray(a).save(tmp/"z.png")
    return Record("fixture","toy","train","z.png",965,667,[[0,0],[50,50],[50,50],[50,50],[638.25,191],[639.99,20],[640.,20],[961,666.99]])
@pytest.mark.parametrize("ds,a",ORDER)
def test_registration(ds,a):
    c=newplan(ds,a)["config"];assert geom.recipe(c)["arm"]==a
    with pytest.raises(ValueError):geom.recipe(c|{"seed":43})
    assert sum(80*STEPS[d] for d,arm in ORDER)==152640
@pytest.mark.parametrize("length",[640,768,896])
def test_scale_transform_boundaries_and_complete_scene(tmp_path,monkeypatch,length):
    r=make_rec(tmp_path);p=np.array(r.points);a="BJ-PLG-S";cfg=newplan("SHA",a)["config"]
    monkeypatch.setattr(geom,"window",lambda *args:(0,0,0,0,length,0))
    ds=geom.R2Crops([r],tmp_path,cfg,1);im,t=ds[0]
    xy,ii=crop_points(p,0,0,length,return_indices=True);xy*=768/length
    w,h,W,H=geom.dimensions(r,0,0,length)
    assert im.shape==(3,768,768) and not im[:,H:,:].any() and not im[:,:,W:].any()
    assert torch.isfinite(im).all() and t["heads"]==len(xy) and t["overflow"]>=1
    assert torch.equal(t["lc055_region_counts"],target8(xy,W,H)) and t["lc055_region_counts"].sum()==len(ii)
    assert float((t["gaussian_density"]*t["valid"]).sum())==pytest.approx(len(ii),abs=1e-5)
    assert t["valid"].sum()==((W+3)//4)*((H+3)//4)
    aid=t["qp_anchor_ids"].numpy();assert set(aid[aid>=0])<=set(ii)
    for i in ii:assert t["qp_kind"][i] in (1,2)
    if length==640:
        assert 6 not in ii and t["qp_kind"][6]==0
        assert torch.allclose(t["qp_heads"][6,:2],torch.tensor([768.,24.],dtype=torch.float64))
        # Query just inside the output crop; a full-image exterior annotation remains feasible.
        tar={k:v[None] for k,v in t.items()}
        q=torch.tensor([[767.999999,24.]],dtype=torch.float64)
        cnt,_,_,outside=full_image_hits(q,torch.tensor([0]),tar);assert cnt.item()>=1 and outside.item()
    if length==896:
        # No taint from padded source in visible boundary; resampling is isotropic even for odd image height.
        assert H==(667*768+895)//896
@pytest.mark.parametrize("arm",geom.ARMS)
def test_unmodified_window_and_complete_parent_objective(tmp_path,monkeypatch,arm):
    r=make_rec(tmp_path);cfg=newplan("SHA",arm)["config"];par=geom.PARENT[arm];pc=oldplan("SHA",par)["config"]
    oo=geom.window(r,np.asarray(r.points),1,"BJ-PLG-A");monkeypatch.setattr(geom,"window",lambda *x:oo)
    a=geom.R2Crops([r],tmp_path,cfg,1)[0];b=FactorialCrops([r],tmp_path,pc,1)[0]
    assert torch.equal(a[0],b[0]) and all(torch.equal(a[1][k],v) for k,v in b[1].items())
    if arm.endswith("-A"):return
    x,t=collate_crop_bins([a]);seed_all(42);m=make_model(cfg,initialize=False).eval()
    fn,_=bindings(cfg);orig,_=parent_bindings(pc)
    for dtype in (torch.float32,):
        out=fn(m,x,t,cfg,{},loop_count=4,epoch=55);z=orig(m,x,t,pc,{},loop_count=4,epoch=55)
        assert torch.equal(out,z)
        p=m.density.weight;ga,=torch.autograd.grad(out,p);gb,=torch.autograd.grad(z,p);assert torch.equal(ga,gb)
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
@pytest.mark.parametrize("force",[0,1])
def test_dynamic_parent_endpoints_including_gradients(dtype,force):
    pred,t=sample(dtype);d={};a=adaptive_loss(pred,t,"early",d,force=force)
    b=density_loss(pred,t,"early",log_count=bool(force));assert torch.equal(a,b)
    ga,=torch.autograd.grad(a,pred);gb,=torch.autograd.grad(b,pred);assert torch.equal(ga,gb)
def test_dynamic_count_mixture_is_after_smoothl1():
    P=torch.tensor([.3,45.,250.]).reshape(3,1,1,1).requires_grad_();n=torch.tensor([0,32,100])
    t=dict(heads=n,valid=torch.ones_like(P,dtype=torch.bool),gaussian_density=n.reshape(-1,1,1,1).float())
    observed=adaptive_loss(P,t,"final");ref=[]
    for i in range(3):
        v={k:z[i:i+1] for k,z in t.items()};w=int(n[i])/(int(n[i])+32.)
        ref.append((1-w)*density_loss(P[i:i+1],v,"final")+w*density_loss(P[i:i+1],v,"final",log_count=True))
    torch.testing.assert_close(observed,torch.stack(ref).mean());assert torch.isfinite(torch.autograd.grad(observed,P)[0]).all()
def test_density_rule_pair_streams_and_ties(tmp_path):
    r=make_rec(tmp_path);p=np.asarray(r.points)
    for e in range(1,81):
        s=geom.window(r,p,e,"BJ-PG-S");assert s==geom.window(r,p,e,"BJ-PLG-S")
        d=geom.window(r,p,e,"BJ-PLG-D",force_trigger=True)
        assert len(crop_points(p,*d[2:4],768))>=len(crop_points(p,*d[:2],768))
        same=geom.window(r,np.empty((0,2)),e,"BJ-PLG-D",force_trigger=True);assert same[:2]==same[2:4]
    bad=Record("fixture","toy","test","z.png",965,667,[]);
    with pytest.raises(ValueError):geom.window(bad,np.empty((0,2)),1,"BJ-PG-S")
def test_worker_count_independent_and_paired(tmp_path):
    r=make_rec(tmp_path)
    for a in ("BJ-PG-S","BJ-PLG-S"):
        ds=geom.R2Crops([r,r],tmp_path,newplan("SHA",a)["config"],5)
        x0,t0=next(iter(DataLoader(ds,batch_size=2,num_workers=0,collate_fn=collate_crop_bins)))
        x2,t2=next(iter(DataLoader(ds,batch_size=2,num_workers=2,collate_fn=collate_crop_bins)))
        assert torch.equal(x0,x2) and all(torch.equal(t0[k],t2[k]) for k in t0)
def test_historical_mae_ranking_and_contributions(tmp_path):
    out=stats([],[],tmp_path)
    unified=[r for r in out["rank_unified"] if r["protocol"]=="native512"]
    ref={"BJ-PLG":8.1773,"BJ-PL":6.7831,"BJ-PG":3.1525}
    for r in unified:
        if r["arm"] in ref:assert abs(r["mean_reduction_percent"]-ref[r["arm"]])<.0001
    contrib=[x for x in out["strata"] if (x["dataset"],x["protocol"],x["arm"])==("NWPU","native512","BJ-PLG")]
    assert sum(x["n"] for x in contrib)==500 and abs(sum(x["total_mae_contribution"] for x in contrib)-75.2960)<.0001
def test_held_run_does_not_launch_by_default(monkeypatch,tmp_path):
    import scripts.run_lc056a as runner
    # Binding/duplicate/owner-release checks run before any CUDA admission or child.
    monkeypatch.setattr(runner,"ROOT",tmp_path);monkeypatch.setattr(runner,"verified_revision",lambda:({},'f'))
    monkeypatch.setattr(runner,"idle",lambda:pytest.fail("must not enter GPU"))
    with pytest.raises((FileNotFoundError,ValueError)):runner.safe_run(True)

@pytest.mark.parametrize("one_below,missing,should_go",[(False,False,False),(True,False,True),(True,True,False)])
def test_sha_checkpoint_real_dispatch_without_training(tmp_path,monkeypatch,one_below,missing,should_go):
    import scripts.run_lc056a as run
    from scripts.prepare_lc054a import writecsv,ref,write
    hist=[x for x in csvrows("reports/LC-055A/per_image.csv") if x["dataset"]=="SHA" and x["arm"]=="BJ-PLG" and x["protocol"]=="native512"]
    evals={};monkeypatch.setattr(run,"ROOT",tmp_path)
    for i,a in enumerate(geom.ARMS):
        if missing and i==3:continue
        dest=tmp_path/("SHA_"+a);dest.mkdir()
        synthetic=[r|dict(arm=a,predicted=str(float(r["original_gt"])+(69.9 if one_below and i==0 else 72.1))) for r in hist]
        writecsv(dest/"per_image.csv",synthetic);write(dest/"eval-complete.json",dict(per_image=ref(dest/"per_image.csv")))
        evals["SHA/"+a]="COMPLETED"
    q=run.sha_checkpoint(evals);assert q["proceed_automatically"] is should_go
    assert abs(q["historical_mae"]-72.0275)<.00005
def test_supplemental_rank_not_displaced_by_empty_or_rmse(tmp_path):
    rows=csvrows("reports/LC-055A/per_image.csv");new=[]
    for a in geom.ARMS:
        new.extend(x|{"arm":a} for x in rows if x["arm"]==geom.PARENT[a])
    o=stats(new,[],tmp_path)
    for r in o["paired"]:
        if r["contrast"] in ("scale x count interaction","PG-S - PG","PLG-S - PLG","D - PLG","A - PLG"):
            assert abs(r["estimate"])<1e-9 and abs(r["low95"])<1e-9 and abs(r["high95"])<1e-9
    for p in ("native512","adaptive"):
        ranking=[x for x in o["rank_unified"] if x["protocol"]==p];assert len(ranking)==8
        lookup={x["arm"]:x["rank"] for x in ranking}
        assert lookup["BJ-PLG-S"]==lookup["BJ-PLG"]==lookup["BJ-PLG-D"] and lookup["BJ-PG-S"]==lookup["BJ-PG"]
        assert len([x for x in o["rank_domain"] if x["protocol"]==p])==24
