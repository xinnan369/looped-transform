import pytest
import torch

from loopcrowd.data import collate_crop_bins
from loopcrowd.density_regression import gaussian_target, density_loss
from loopcrowd.experiment import ABLATION, LOG_TRANSFER, PROGRESSIVE_AUX, transfer_dataset, make_model, seed_all
from loopcrowd.training import fit, supervised_point_loss
from test_lc009e import fixture
from test_lc041a import BJ, CFG


@pytest.mark.parametrize("name", ["shanghaitech_a","shanghaitech_b"])
def test_recipe(name):
    cfg = BJ | {LOG_TRANSFER:name}
    assert transfer_dataset(cfg) == name and transfer_dataset(BJ) is None
    for extra in (CFG, {"seed":43}, {PROGRESSIVE_AUX:True}, {ABLATION:"BJ-L"}, {LOG_TRANSFER:"nwpu_crowd"}):
        with pytest.raises(ValueError):
            make_model(cfg | extra, initialize=False)
    for ds in ("shanghaitech_a","shanghaitech_b","nwpu_crowd"):
        if ds != name:
            with pytest.raises(ValueError,match="LC-045A dataset"):
                fit(cfg,None,None,None,train_only=True,train_only_dataset=ds)


@pytest.mark.parametrize("bf16",[True,False])
def test_transfer(bf16):
    seed_all(42)
    model = make_model(BJ,initialize=False).eval()
    batch = []
    for pts in ([],[(4.,5.),(8.,9.)]):
        y = fixture(pts,[12.]*len(pts),size=64,valid=(32,32))
        y["gaussian_density"] = torch.from_numpy(gaussian_target(pts,64,32,32))[None]
        batch.append((torch.randn(3,64,64),{k:v[0] for k,v in y.items()}))
    x,y = collate_crop_bins(batch)
    with torch.no_grad():
        model.density.weight.fill_(.002)
    def run(cfg):
        d = {}
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
            value = supervised_point_loss(model,x,y,cfg,d,loop_count=4)
        value.backward()
        return value,[p.grad for p in model.parameters()],d
    _,_,base = run(BJ)
    ref,grads,_ = run(BJ | {ABLATION:"BJ-L"})
    for name in ("shanghaitech_a","shanghaitech_b"):
        a,g,d = run(BJ | {LOG_TRANSFER:name})
        assert torch.equal(a,ref)
        for u,v in zip(g,grads,strict=True):
            assert (u is v is None) or (torch.equal(u,v) and torch.isfinite(u).all())
        for k in ("hqr_rank_loss","qp_loss","qpc_loss","early_loss","final_loss"):
            assert torch.equal(d[k],base[k])
        total = d["point_objective"]
        for stage,w in (("early",.25),("final",1.)):
            total = total+w*(d[f"density_{stage}_map"]+.1*d[f"density_{stage}_count"])
        torch.testing.assert_close(a,total)


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_valid_mass(dtype):
    p = torch.tensor([0.,1e-5,1e5,0.,1.,1e5],dtype=dtype)
    t = torch.tensor([0.,0.,0.,3.,1.,50.])
    pred = torch.stack([p,torch.ones_like(p)],1)[:,None,None,:].requires_grad_()
    truth = torch.stack([t,torch.ones_like(t)],1)[:,None,None,:].requires_grad_()
    y = dict(valid=torch.tensor([True,False]).expand_as(pred),heads=t,gaussian_density=truth)
    loss = density_loss(pred,y,"final",log_count=True)
    loss.backward()
    x = p.float()
    delta = x.log1p()-t.log1p()
    g = (2*(x-t)/t.clamp_min(1)+.1*delta.clamp(-1,1)/(1+x))/len(x)
    torch.testing.assert_close(pred.grad[:,0,0,0],g.to(dtype))
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all() and not pred.grad[...,1].any() and truth.grad is None
