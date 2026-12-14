import json
from pathlib import Path
import pytest
import torch
from loopcrowd.experiment import BJ_REPLICA, read_config, make_model, seed_all
from loopcrowd.training import fit, supervised_point_loss
from loopcrowd.data import collate_crop_bins
from loopcrowd.density_regression import gaussian_target
from test_lc009e import fixture

PLANS=json.loads(Path("reports/LC-038A/freeze.json").read_text())["datasets"]["SHB"]["plans"]


def test_scope(tmp_path):
    cfg=PLANS["BJ43"]["config"] | {BJ_REPLICA:"shanghaitech_b"}
    path=tmp_path/"config.json"
    path.write_text(json.dumps(cfg))
    assert read_config(path)==cfg
    for extra in ({"seed":42},{"seed":45},{"lr":.01},{"variant":"unshared_4"},
                  {BJ_REPLICA:"nwpu_crowd"},{"density_seed_replication":False},{"lc051a_lateral_role":"deploy"}):
        path.write_text(json.dumps(cfg|extra))
        with pytest.raises(ValueError):
            read_config(path)
    with pytest.raises(ValueError,match="LC-052A"):
        fit(cfg,None,None,None,train_only=True,train_only_dataset="shanghaitech_a")


@pytest.mark.parametrize("seed",[43,44])
@pytest.mark.parametrize("bf16",[False,True])
def test_prefix(seed,bf16):
    old=PLANS[f"BJ{seed}"]["config"]
    cfg=old|{BJ_REPLICA:"shanghaitech_a"}
    batch=[]
    for pts in ([],[(4.,4.),(7.,7.)]):
        y=fixture(pts,[12.]*len(pts),size=64,valid=(32,32))
        y["gaussian_density"]=torch.from_numpy(gaussian_target(pts,64,32,32))[None]
        batch.append((torch.randn(3,64,64),{k:v[0] for k,v in y.items()}))
    x,y=collate_crop_bins(batch)
    def run(c,e):
        seed_all(seed)
        m=make_model(c,initialize=False).train()
        calls=[]
        assert len(m.blocks)==1
        hook=m.blocks[0].register_forward_hook(lambda *_:calls.append(1))
        diag={}
        with torch.autocast("cpu",enabled=bf16,dtype=torch.bfloat16):
            loss=supervised_point_loss(m,x,y,c,diag,epoch=e,loop_count=4)
        hook.remove()
        assert len(calls)==4 and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
        if BJ_REPLICA in c:
            coef,raw,weighted,density,mid,final,hqr,qp,qpc=diag["auxiliary_terms"]
            torch.testing.assert_close(raw,final+.05*hqr+.02*qp+.05*qpc+.25*mid)
            torch.testing.assert_close(loss,(1 if e==40 else .1)*raw+density)
        return [loss.detach()]+[p.grad for p in m.parameters()]
    assert all(torch.equal(a,b) for a,b in zip(run(old,40),run(cfg,40),strict=True))
    run(cfg,80)
