import pytest
import torch

from loopcrowd.data import collate_crop_bins
from loopcrowd.density_regression import gaussian_target
from loopcrowd.experiment import L3S, L3, FUSION, make_model, capacity_arm, seed_all
from loopcrowd.training import fit, supervised_point_loss
from test_lc009e import fixture
from test_lc040a import BJ


def test_scope():
    cfg = BJ | {L3S:"shanghaitech_b"}
    assert capacity_arm(cfg) == "L3S"
    for extra in ({L3:"deploy"}, {FUSION:"deploy"}, {L3S:"nwpu_crowd"}, {"seed":43}, {L3S:"deploy"},
                  {"variant":"unshared_4"}, {"lr":.1}, {"lc040a_progressive_aux_v1":True}):
        with pytest.raises(ValueError):
            capacity_arm(cfg | extra)
    with pytest.raises(ValueError,match="LC-051A"):
        fit(cfg,None,None,None,train_only=True,train_only_dataset="shanghaitech_a")


@pytest.mark.parametrize("bf16", [True, False])
def test_capacity(bf16):
    cfg = BJ | {L3S:"shanghaitech_a"}
    seed_all(42)
    model = make_model(cfg,initialize=False).train()
    w = 192
    assert len(model.blocks)==1 and model.blocks[0].attn.head_dim==w//6
    assert model.coordinate_update.in_channels==w+4 and model.fuse[1].num_groups==24
    assert model.time_gates(4).shape==(4,3,w)
    assert model.blocks[0].ffn[0].out_features==4*w and len(model.p3)==len(model.layer3)==2
    assert model.layer3[0].conv1.stride==(2,2) and model.layer3[0].bn1.training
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


    assert model.lateral8.weight.grad.norm()>0


@pytest.mark.parametrize("bf16",[True,False])
def test_depth_parity(bf16):
    from unittest.mock import patch
    from scripts.run_lc038a import init
    old,rng=init(BJ | {L3:"shanghaitech_b"})
    new,current=init(BJ | {L3S:"shanghaitech_b"})
    assert torch.equal(rng,current)
    with torch.no_grad(), torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
        for h,w in [(128,128),(79,101),(80,112)]:
            x=torch.randn(2,3,h,w)
            x[1,:,55:]=0
            ref=old.forward_depth_stages(x,hqr_stats=True,ordinary_final=True)
            calls=[]
            hooks=[getattr(new,k).register_forward_hook(lambda *args,key=k:calls.append(key))
                   for k in ("p3","lateral8","fuse")]
            with patch.object(new,"_decode_features",wraps=new._decode_features) as decode:
                got=new.forward_depth_stages(x,hqr_stats=True,ordinary_final=True)
                a,b=decode.call_args_list
                assert a.kwargs["skip8"] is b.kwargs["skip8"]
            for hook in hooks:
                hook.remove()
            assert calls==["p3","lateral8","fuse","fuse"]
            assert got.keys()==ref.keys() and len(got)==2
            for stage in ref:
                assert got[stage].keys()==ref[stage].keys()
                for k,v in ref[stage].items():
                    assert torch.equal(v,got[stage][k])
