"""Additional entrypoint and composite-objective checks with artificial inputs."""
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from loopcrowd.manifest import Record
from loopcrowd.experiment import make_model,seed_all,LOG_TRANSFER
from loopcrowd.data import collate_crop_bins
from loopcrowd.density_regression import gaussian_target
from loopcrowd.training import supervised_point_loss
from loopcrowd.lc055a_loss import KEY
from scripts.lc055a_train import FactorialCrops,bindings
from scripts.prepare_lc055a import newplan
from test_lc009e import fixture

def test_supervisor_clock_is_first_operation(monkeypatch):
    import scripts.run_lc055a as sup
    from datetime import datetime,timezone
    monkeypatch.setattr(sup,"now",lambda:datetime(2026,12,25,13,59,59,tzinfo=timezone.utc))
    monkeypatch.setattr(sup,"verified_revision",lambda:pytest.fail("must not enter admission"))
    with pytest.raises(ValueError,match="not-before"):sup.safe_run()

@pytest.mark.parametrize("bf16",[False,True])
def test_full_PL_prefix_matches_genuine_historical_BJL(bf16):
    cfg=newplan("SHA","BJ-PL")["config"];base={k:v for k,v in cfg.items() if k!=KEY};legacy=base|{LOG_TRANSFER:"shanghaitech_a"}
    seed_all(42);m=make_model(base,initialize=False).eval()
    with torch.no_grad():m.density.weight.fill_(.002)
    batch=[]
    for points in ([],[(4.,5.),(8.,9.)]):
        y=fixture(points,[12.]*len(points),size=64,valid=(32,32))
        y["gaussian_density"]=torch.from_numpy(gaussian_target(points,64,32,32))[None]
        batch.append((torch.randn(3,64,64),{k:v[0] for k,v in y.items()}))
    x,t=collate_crop_bins(batch);obj,_=bindings(cfg)
    with torch.autocast("cpu",enabled=bf16,dtype=torch.bfloat16):
        a=obj(m,x,t,cfg,{},epoch=40,loop_count=4)
        b=supervised_point_loss(m,x,t,legacy,{},loop_count=4)
    assert torch.equal(a,b)
    params=tuple(m.parameters())
    ga=torch.autograd.grad(a,params,allow_unused=True);gb=torch.autograd.grad(b,params,allow_unused=True)
    assert all((u is v is None) or (u is not None and torch.equal(u,v)) for u,v in zip(ga,gb))

def test_full_768_two_readouts_G_once_via_actual_crop_and_forward(tmp_path):
    # Single artificial gradient-check, never an optimizer update or original training image.
    seed_all(42);img=np.zeros((128,128,3),dtype=np.uint8);Image.fromarray(img).save(tmp_path/"tile.png")
    points=[[0.,0.],[44.,60.],[44.,60.],[44.,60.],[96.,97.]]
    r=Record("toy","fixture","train","tile.png",128,128,points)
    cfg=newplan("SHA","BJ-PLG")["config"];m=make_model(cfg,initialize=False).eval()
    with torch.no_grad():m.density.weight.fill_(.002)
    dat=FactorialCrops([r],tmp_path,cfg,1)
    x,t=next(iter(DataLoader(dat,batch_size=1,num_workers=0)))
    fn,_=bindings(cfg);nol,_=bindings(newplan("SHA","BJ-PL")["config"])
    d={};a=fn(m,x,t,cfg,d,loop_count=4,epoch=55);b=nol(m,x,t,newplan("SHA","BJ-PL")["config"],{},loop_count=4,epoch=55)
    g=d["lc055a_region"]
    assert torch.isfinite(a) and torch.isfinite(b) and g[8]==0 and t["heads"]==len(points)
    torch.testing.assert_close(a,b+g[1],rtol=2e-5,atol=2e-6)
    v,=torch.autograd.grad(a,m.density.weight);assert torch.isfinite(v).all() and v.abs().sum()>0
