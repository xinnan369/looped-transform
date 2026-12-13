import pytest
import torch
from torch.nn import functional as F

from loopcrowd.density_regression import density_loss, gaussian_target, HYBRID_FIELDS
from loopcrowd.experiment import ABLATION, ablation_arm, make_model, seed_all
from loopcrowd.training import supervised_point_loss
from test_lc009e import fixture
from test_lc041a import BJ, CFG

ARM = BJ | {ABLATION:"BJ-LH"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mixed(dtype):
    p = torch.tensor([0., .001, 1., 1e5, 0., .001, 1e5], dtype=dtype)
    t = torch.tensor([0.,0.,0.,0.,3.,1.,50.])
    pred = torch.stack([p, torch.full_like(p, 90)],1)[:,None,None,:].requires_grad_()
    truth = torch.stack([t,torch.ones_like(t)],1)[:,None,None,:].requires_grad_()
    y = dict(valid=torch.tensor([True, False]).expand_as(pred), heads=t, gaussian_density=truth)
    diag = {}
    loss = density_loss(pred,y,"final",diag,log_count=True,empty_linear=True)
    x = pred[:,0,0,0].float()
    residual = torch.cat((x[:4], torch.log1p(x[4:])-torch.log1p(t[4:])))
    count = F.smooth_l1_loss(residual, torch.zeros_like(t), reduction="none")
    expected = ((x-t).square()/t.clamp_min(1)+.1*count).mean()
    torch.testing.assert_close(loss,expected,rtol=0,atol=0)
    loss.backward()
    g, = torch.autograd.grad(expected,pred)
    assert torch.equal(pred.grad,g) and torch.isfinite(g).all() and not g[...,1].any() and truth.grad is None
    torch.testing.assert_close(diag["final_empty_abs_count_slope_sum"],x[:4].clamp_max(1).sum())
    y["heads"] = t.clone()
    y["heads"][0] = .000001
    density_loss(pred,y,"early",diag,log_count=True,empty_linear=True)
    assert torch.isinf(diag["density_early_target_mass_error"])


@pytest.mark.parametrize("points", [[], [(3.,4.), (9.,8.)]])
@pytest.mark.parametrize("bf16", [False,True])
def test_full_loss(points,bf16):
    seed_all(42)
    m = make_model(ARM,initialize=False).eval()
    x = torch.randn(1,3,64,64)
    y = fixture(points,[12.]*len(points),size=64,valid=(32,32))
    y["gaussian_density"] = torch.from_numpy(gaussian_target(points,64,32,32))[None]
    with torch.no_grad():
        m.density.weight.fill_(.001)
    def run(cfg):
        d = {}
        m.zero_grad(set_to_none=True)
        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
            value = supervised_point_loss(m,x,y,cfg,d,loop_count=4)
        value.backward()
        return value,[p.grad for p in m.parameters()],d
    a,grad,d = run(ARM)
    b,ref,control = run(BJ | {ABLATION:"BJ-L"} if points else BJ)
    assert torch.equal(a,b) and torch.isfinite(a)
    for g,h in zip(grad,ref,strict=True):
        assert (g is h is None) or (torch.equal(g,h) and torch.isfinite(g).all())
    total = d["point_objective"]
    for stage,w in (("early",.25),("final",1.)):
        prefix = f"density_{stage}_"
        total = total + w*(d[prefix+"map"]+.1*d[prefix+"count"])
    torch.testing.assert_close(a,total)
    assert all(torch.isfinite(d[k]) for k in HYBRID_FIELDS)
    for k in ("hqr_rank_loss","qp_loss","qpc_loss","early_loss","final_loss"):
        assert torch.equal(d[k],control[k])


def test_scope():
    for change in (CFG, {"seed":43}, {"lc040a_progressive_aux_v1":True}):
        with pytest.raises(ValueError):
            ablation_arm(ARM | change)
