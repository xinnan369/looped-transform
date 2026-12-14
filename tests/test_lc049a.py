import pytest
import torch

from loopcrowd.data import collate_crop_bins
from loopcrowd.density_regression import gaussian_target
from loopcrowd.experiment import FUSION, CAPACITY, make_model, capacity_arm, seed_all
from loopcrowd.training import fit, supervised_point_loss
from test_lc009e import fixture
from test_lc040a import BJ


from scripts.gate_lc049a import ARM,LIMITS,KEYS,decisions,allowed


def test_gate():
    scores={t:dict.fromkeys(KEYS,1.) for t in LIMITS}
    ok=dict(complete=True,limits=LIMITS,scope=[7040,55920,498],caps_ok=True,scores=scores,checks=decisions(scores))
    assert allowed(ok,ARM) and not allowed(ok,"BJ-P-B")
    for bad in (None,{},ok|{"limits":{}},ok|{"caps_ok":False},ok|{"scope":[]},ok|{"complete":False},ok|{"checks":[]}):
        assert not allowed(bad,ARM)
    for t in LIMITS:
        for k,v in zip(KEYS,LIMITS[t],strict=True):
            for x in (v,v+1,float("nan")):
                failed=scores|{t:scores[t]|{k:x}}
                assert not allowed(ok|{"scores":failed,"checks":decisions(failed)},ARM)


def test_scope(tmp_path):
    cfg=BJ|{FUSION:"nwpu_crowd"}
    for extra in ({CAPACITY:"B"},{FUSION:"deploy"},{"seed":43},{"variant":"unshared_4"}):
        with pytest.raises(ValueError):
            capacity_arm(cfg|extra)
    with pytest.raises(ValueError,match="receipt"):
        fit(cfg,None,tmp_path/("NWPU-"+ARM)/"training"/ARM,None,train_only=True,train_only_dataset="nwpu_crowd")
    with pytest.raises(ValueError,match="role"):
        fit(cfg,None,None,None,train_only=True,train_only_dataset="shanghaitech_a")


@pytest.mark.parametrize("bf16", [True, False])
def test_capacity(bf16):
    cfg = BJ | {FUSION:"shanghaitech_a"}
    seed_all(42)
    model = make_model(cfg,initialize=False).eval()
    w = 240
    assert len(model.blocks)==1 and model.blocks[0].attn.head_dim==w//6
    assert model.coordinate_update.in_channels==w+4 and model.fuse[1].num_groups==24
    assert model.time_gates(4).shape==(4,3,w)
    assert model.blocks[0].ffn[0].out_features==4*w and len(model.p3)==4
    batch=[]
    for pts in ([],[(4.,4.),(7.,7.)]):
        y=fixture(pts,[12.]*len(pts),size=64,valid=(32,32))
        y["gaussian_density"]=torch.from_numpy(gaussian_target(pts,64,32,32))[None]
        batch.append((torch.randn(3,64,64),{k:v[0] for k,v in y.items()}))
    x,y=collate_crop_bins(batch)
    calls=[]
    hook=model.blocks[0].register_forward_hook(lambda *_:calls.append(1))
    diag={}
    with torch.autocast("cpu",enabled=bf16,dtype=torch.bfloat16):
        loss=supervised_point_loss(model,x,y,cfg,diag,epoch=55,loop_count=4)
    hook.remove()
    assert len(calls)==4
    coef,raw,weighted,density,mid,final,hqr,qp,qpc=diag["auxiliary_terms"]
    torch.testing.assert_close(raw,final+.05*hqr+.02*qp+.05*qpc+.25*mid)
    torch.testing.assert_close(loss,.55*raw+density)
    loss.backward()
    for name,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
