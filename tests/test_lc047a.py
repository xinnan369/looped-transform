import pytest
import torch

from loopcrowd.data import collate_crop_bins
from loopcrowd.density_regression import gaussian_target, density_loss
from loopcrowd.experiment import ABLATION, MATRIX, PROGRESSIVE_AUX, matrix_arm, make_model, seed_all
from loopcrowd.training import fit, supervised_point_loss
from test_lc009e import fixture
from test_lc041a import BJ, CFG


@pytest.mark.parametrize("name", ["shanghaitech_a","shanghaitech_b"])
def test_recipe(name):
    cfg = BJ | {MATRIX:name}
    assert matrix_arm(cfg) == "BJ-R" and matrix_arm(BJ) is None
    for extra in (CFG, {"seed":43}, {PROGRESSIVE_AUX:True}, {ABLATION:"BJ-L"}, {MATRIX:"other"}):
        with pytest.raises(ValueError):
            make_model(cfg | extra, initialize=False)
    for ds in ("shanghaitech_a","shanghaitech_b","nwpu_crowd"):
        if ds != name:
            with pytest.raises(ValueError,match="LC-047A dataset"):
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
        a,g,d = run(BJ | {MATRIX:name})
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


from loopcrowd.experiment import state_sha
from loopcrowd.training import auxiliary_weight
from loopcrowd.hqr import rank_loss
from loopcrowd.qp_lcu import qp_loss
from loopcrowd.qpc import qpc_loss
from loopcrowd.targets import point_loss


@pytest.mark.parametrize("variant", ["shared_4", "unshared_4"])
@pytest.mark.parametrize("bf16", [False, True])
def test_complete_objective_and_gradient(bf16, variant):
    UJ = BJ | {"variant":variant}
    PLAN = UJ | {MATRIX:"nwpu_crowd"}
    if variant == "unshared_4":
        with pytest.raises(ValueError):
            matrix_arm(UJ | {MATRIX:"shanghaitech_a"})
    seed_all(42)
    old = make_model(UJ, initialize=False).eval()
    rng = torch.get_rng_state()
    seed_all(42)
    model = make_model(PLAN, initialize=False).eval()
    assert torch.equal(rng, torch.get_rng_state()) and state_sha(model) == state_sha(old)
    with torch.no_grad():
        model.density.weight.fill_(.002)
        old.load_state_dict(model.state_dict(), strict=True)
    image = torch.randn(1, 3, 64, 64)
    points = [(4., 4.), (7., 7.)]
    target = fixture(points, [12., 12.], size=64, valid=(32, 32))
    target["gaussian_density"] = torch.from_numpy(gaussian_target(points, 64, 32, 32))[None]
    with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        legacy = supervised_point_loss(old, image, target, UJ, {}, loop_count=4)
        prefix = supervised_point_loss(model, image, target, PLAN, {}, epoch=40, loop_count=4)
    assert torch.equal(legacy, prefix)
    legacy.backward()
    prefix.backward()
    for a, b in zip(old.parameters(), model.parameters(), strict=True):
        assert (a.grad is None and b.grad is None) or torch.equal(a.grad, b.grad)
    model.zero_grad(set_to_none=True)
    diag = {}
    calls = []
    hooks = [b.register_forward_hook(lambda *_: calls.append(1)) for b in model.blocks]
    before = torch.get_rng_state()
    with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        actual = supervised_point_loss(model, image, target, PLAN, diag, epoch=55, loop_count=4)
    for hook in hooks:
        hook.remove()
    assert len(calls) == 4 and torch.equal(before, torch.get_rng_state())
    with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        out = model.forward_depth_stages(image, loop_count=4, hqr_stats=True)
        early, final = out["early"], out["final"]
        point = point_loss(final, target, 0) + .05 * rank_loss(early, final, target)
        point = point + .02 * qp_loss(final, target) + .05 * qpc_loss(final, target) + .25 * point_loss(early, target, 0)
        density = density_loss(final["density"], target, "final") + .25 * density_loss(early["density"], target, "early")
        expected = .55 * point + density
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(diag["auxiliary_terms"][1:4], torch.stack([point, .55*point, density]))
    params = tuple(model.parameters())
    independent = torch.autograd.grad(density, model.density.weight, retain_graph=True)[0]
    reference = torch.autograd.grad(expected, params, allow_unused=True)
    actual.backward()
    for p, grad in zip(params, reference, strict=True):
        if grad is None:
            assert p.grad is None
        else:
            assert torch.isfinite(p.grad).all()
            torch.testing.assert_close(p.grad, grad)
    assert independent.count_nonzero() and torch.equal(independent, model.density.weight.grad)
