import math

import pytest
import torch
from torch.nn import functional as F

from loopcrowd.data import collate_crop_bins
from loopcrowd.density_regression import density_loss, gaussian_target
from loopcrowd.experiment import ABLATION, ablation_arm, make_model, seed_all
from loopcrowd.training import empty_alpha, supervised_point_loss
from test_lc009e import fixture
from test_lc041a import BJ

CFG = BJ | {ABLATION:"BJ-LS"}


def test_schedule():
    a = [empty_alpha(e) for e in range(1,81)]
    assert a[:40] == [0.]*40 and a[69:] == [1.]*11
    assert all(a[i] < a[i+1] for i in range(39,69))
    for e in (41,55,69):
        assert a[e-1] == pytest.approx(math.sin(math.pi*(e-40)/60)**2)
    for e in (None,False,0,81,1.):
        with pytest.raises(ValueError):
            empty_alpha(e)
    for change in ({"seed":43},{"lc040a_progressive_aux_v1":True},{"density_initial_bias":0}):
        with pytest.raises(ValueError):
            ablation_arm(CFG | change)


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
@pytest.mark.parametrize("epoch",[1,41,55,69,70])
def test_mixed(epoch,dtype):
    alpha = empty_alpha(epoch)
    p = torch.tensor([0.,.001,1.,1e5,0.,.1,1e5],dtype=dtype)
    t = torch.tensor([0.,0.,0.,0.,2.,1.,30.])
    pred = torch.stack([p,torch.ones_like(p)],1)[:,None,None,:].requires_grad_()
    truth = torch.stack([t,torch.ones_like(t)],1)[:,None,None,:].requires_grad_()
    y = dict(valid=torch.tensor([True,False]).expand_as(pred),heads=t,gaussian_density=truth)
    d = {}
    loss = density_loss(pred,y,"final",d,log_count=True,empty_alpha=alpha)
    x = p.float()
    r = torch.where(t==0,(1-alpha)*x.log1p()+alpha*x,x.log1p()-t.log1p())
    slope = torch.where(t==0,(1-alpha)/(1+x)+alpha,1/(1+x))
    spatial = (x-t).square()/t.clamp_min(1)
    expected = (spatial+.1*F.smooth_l1_loss(r,torch.zeros_like(t),reduction="none")).mean()
    torch.testing.assert_close(loss,expected)
    loss.backward()
    g = (2*(x-t)/t.clamp_min(1)+.1*r.clamp(-1,1)*slope)/len(x)
    torch.testing.assert_close(pred.grad[:,0,0,0],g.to(dtype))
    torch.testing.assert_close(d["final_empty_abs_count_slope_sum"],(r[:4].abs().clamp_max(1)*slope[:4]).sum())
    assert torch.isfinite(pred.grad).all() and not pred.grad[...,1].any() and truth.grad is None
    y["heads"] = t.clone()
    y["heads"][0] = 1e-6
    density_loss(pred,y,"early",d,log_count=True,empty_alpha=alpha)
    assert torch.isinf(d["density_early_target_mass_error"])


@pytest.mark.parametrize("bf16",[False,True])
def test_full(bf16):
    seed_all(42)
    model = make_model(CFG,initialize=False).eval()
    batch = []
    for pts in ([],[(4.,5.),(8.,9.)]):
        y = fixture(pts,[12.]*len(pts),size=64,valid=(32,32))
        y["gaussian_density"] = torch.from_numpy(gaussian_target(pts,64,32,32))[None]
        batch.append((torch.randn(3,64,64),{k:v[0] for k,v in y.items()}))
    x,y = collate_crop_bins(batch)
    with torch.no_grad():
        model.density.weight.fill_(.002)
    def run(cfg,epoch=None):
        model.zero_grad(set_to_none=True)
        rng = torch.get_rng_state()
        d = {}
        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
            loss = supervised_point_loss(model,x,y,cfg,d,loop_count=4,epoch=epoch)
        loss.backward()
        assert torch.equal(rng,torch.get_rng_state())
        return loss,[p.grad for p in model.parameters()],d
    for e,ref in ((40,"BJ-L"),(70,"BJ-LH")):
        a,g,d = run(CFG,e)
        b,h,old = run(BJ | {ABLATION:ref})
        assert torch.equal(a,b) and torch.equal(d["point_objective"],old["point_objective"])
        for u,v in zip(g,h,strict=True):
            assert (u is v is None) or torch.equal(u,v)
    value,_,d = run(CFG,55)
    assert d["empty_alpha"] == .5
    total = d["point_objective"]
    for stage,w in (("early",.25),("final",1.)):
        p = d[stage+"_empty_predicted_mass"]
        r = .5*(p.log1p()+p)
        torch.testing.assert_close(d[stage+"_empty_count_loss_sum"],F.smooth_l1_loss(r,torch.zeros_like(r)))
        assert torch.equal(d[stage+"_1_58_count_loss_sum"],old[stage+"_1_58_count_loss_sum"])
        total = total + w*(d[f"density_{stage}_map"]+.1*d[f"density_{stage}_count"])
    torch.testing.assert_close(value,total)
