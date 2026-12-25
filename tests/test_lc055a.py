"""Synthetic invariants only: no experiment training or benchmark data are used."""
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from loopcrowd.experiment import make_model,seed_all,PROGRESSIVE_AUX
from loopcrowd.density_regression import density_loss,gaussian_target
from loopcrowd.lc055a_loss import KEY,ARMS,aggregate,recipe,target8,region_loss
from loopcrowd.training import supervised_point_loss
from scripts.lc055a_train import bindings
from scripts.prepare_lc055a import newplan,ORDER,STEPS
from test_lc009e import fixture

def cfg(arm="BJ-PL"):return newplan("SHA",arm)["config"]
@pytest.mark.parametrize("ds,arm",ORDER)
def test_frozen_recipe_and_schedule(ds,arm):
    c=newplan(ds,arm)["config"];need=recipe(c);assert need["arm"]==arm and c["seed"]==42 and c["epochs"]==80
    assert sum(80*STEPS[d] for d,a in ORDER)==114480
    for mutant in (c|{"seed":43},c|{KEY:{"dataset":"other","arm":arm}},c|{KEY:need|{"L":2}}):
        with pytest.raises(ValueError):recipe(mutant)

@pytest.mark.parametrize("flipped",[False,True])
def test_half_open_full_counts_overflow_padding_flip(flipped):
    p=np.asarray([[0,0],[95.999,95.999],[96,96],[96,96],[96,96],[192,192],[767.9,385],
                  [-1,5],[768,3],[7,386],[float("nan"),0]],float)
    if flipped:
        keep=np.isfinite(p).all(1)&(p[:,0]>=0)&(p[:,0]<768);p[keep,0]=np.nextafter(768-p[keep,0],-np.inf)
    h=target8(p,768,386);assert h.sum()==7
    assert all(aggregate(h[None],s).sum()==7 for s in (2,4,8))
    assert h[1,1 if not flipped else 7-1]==3
    assert not h[5:].any()
    assert target8([],53,81).sum()==0
    assert target8([[96,96]],191,191)[1,1]==1

def native_grid_reference(pred,t):
    # Independent double-loop 2D slicing; detached full-point counts, not aggregate/region_loss.
    v=[]
    for j,n in enumerate(t["heads"].tolist()):
        sums=[]
        for s in (2,4,8):
            d=192//s;b=8//s;c=pred.new_tensor(0.).float()
            for y in range(s):
                for x in range(s):
                    area=(pred.float()[j,0]*t["valid"][j,0])[y*d:(y+1)*d,x*d:(x+1)*d].sum()
                    h=t["lc055_region_counts"][j,y*b:(y+1)*b,x*b:(x+1)*b].sum().float()
                    c=c+F.smooth_l1_loss(area,h,reduction="sum",beta=1.)
            sums.append(c/max(n,1))
        v.append(torch.stack(sums).mean())
    return torch.stack(v).mean()
def sample(dtype):
    g=torch.Generator().manual_seed(42)
    p=(torch.rand(3,1,192,192,generator=g)*.00031).to(dtype).requires_grad_()
    valid=torch.ones(3,1,192,192,dtype=torch.bool);valid[0,:,:,50:]=False;valid[2,:,40:,:]=False
    lists=([],[[96,96]],[[9,10]]*4+[[106,10]]*2+[[291,90]])
    gaussian=torch.stack([torch.from_numpy(gaussian_target(x,768,*s)) for x,s in zip(lists,((200,768),(768,768),(768,160)))])
    return p,dict(valid=valid,heads=torch.tensor([0,1,7]),lc055_region_counts=torch.stack([target8(x,768,768) for x in lists]),gaussian_density=gaussian)
@pytest.mark.parametrize("arm",ARMS)
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_both_readout_losses_and_full_gradients(arm,dtype):
    cf=cfg(arm);dual,_=bindings(cf);kernel=dual.__globals__["density_loss"]
    p,t=sample(dtype);log=arm in ("BJ-PL","BJ-PLG");grid=arm in ("BJ-PG","BJ-PLG")
    r=native_grid_reference(p,t)
    for stage in ("early","final"):
        diag={};actual=kernel(p,t,stage,diag)
        expected=density_loss(p,t,stage,log_count=log)+(.01*r if grid and stage=="final" else 0.)
        torch.testing.assert_close(actual,expected,rtol=3e-6,atol=2e-7)
        ga,=torch.autograd.grad(actual,p,retain_graph=True);gb,=torch.autograd.grad(expected,p,retain_graph=True)
        torch.testing.assert_close(ga,gb,rtol=.01 if dtype==torch.bfloat16 else 3e-5,atol=2e-5)
        assert torch.isfinite(ga).all() and not ga[~t["valid"]].any() and ga[t["valid"]].abs().sum()>0
        assert ("lc055a_region" in diag)==(grid and stage=="final")
        if grid and stage=="final":
            d=diag["lc055a_region"];assert torch.isfinite(d).all() and d[4]==1 and d[5]==2 and d[8]==0
            torch.testing.assert_close(d[0],r.detach())
    if grid:
        bad=t|{"heads":t["heads"]+1};assert not torch.isfinite(region_loss(p,bad)[0])
        with pytest.raises(ValueError):region_loss(p[:,:,:100,:100],t)

@pytest.mark.parametrize("bf16",[False,True])
@pytest.mark.parametrize("ep",[40,55,80])
def test_full_zero_zero_matches_historic_BJP_for_loss_and_every_gradient(bf16,ep):
    c=cfg();base={k:v for k,v in c.items() if k!=KEY};hist=base|{PROGRESSIVE_AUX:True}
    seed_all(42);m=make_model(base,initialize=False).eval()
    with torch.no_grad():m.density.weight.fill_(.002)
    x=torch.randn(1,3,64,64);pts=[(4.,4.),(7.,7.)];t=fixture(pts,[12.,12.],size=64,valid=(32,32))
    t["gaussian_density"]=torch.from_numpy(gaussian_target(pts,64,32,32))[None]
    control,_=bindings(c,reference00=True)
    with torch.autocast("cpu",enabled=bf16,dtype=torch.bfloat16):
        a=control(m,x,t,base,{},loop_count=4,epoch=ep);b=supervised_point_loss(m,x,t,hist,{},loop_count=4,epoch=ep)
    assert torch.equal(a,b);params=tuple(m.parameters())
    ga=torch.autograd.grad(a,params,allow_unused=True);gb=torch.autograd.grad(b,params,allow_unused=True)
    for u,v in zip(ga,gb):assert (u is v is None) or (u is not None and torch.equal(u,v) and torch.isfinite(u).all())

def test_pl_matches_historical_log_term_every_crop_including_empty():
    p,t=sample(torch.float32);_,driver=bindings(cfg());original=density_loss(p,t,"final",log_count=True)
    kernel=bindings(cfg())[0].__globals__["density_loss"]
    assert torch.equal(original,kernel(p,t,"final"))
    assert torch.equal(torch.autograd.grad(original,p)[0],torch.autograd.grad(kernel(p,t,"final"),p)[0])
    with pytest.raises(ValueError):bindings({"seed":42})
