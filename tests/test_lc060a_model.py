"""Opt-in LC060A graph and training path tests (CPU-only)."""
import numpy as np
import pytest
import torch
from torch import nn
from loopcrowd.experiment import seed_all,state_sha
from loopcrowd.lc060a_model import build,deploy,ARMS,JOINT_PARAMS,DEPLOY_PARAMS,POINT_KEYS
from scripts.prepare_lc057a import plan,D,U,pair_check
from scripts.run_lc030a import block_hashes

def init(arm,seed):
    c=plan("SHB",U if arm=="U" else D,seed)["config"]
    seed_all(seed)
    m=build(arm,c,initialize=True)
    return c,m,torch.get_rng_state().clone()

@pytest.mark.parametrize("seed",(42,43,44))
def test_init(seed):
    _,b,br=init("B",seed)
    _,u,ur=init("U",seed)
    pair_check(b,u,br,ur)
    for arm in ARMS:
        cfg,m,r=init(arm,seed)
        assert torch.equal(r,br)
        src=b.state_dict();got=m.state_dict()
        for key in set(src)&set(got):
            if src[key].shape==got[key].shape:
                assert torch.equal(src[key],got[key]),key
        for key in ("p2.0.weight","fuse.1.weight","density.weight","point_offsets.weight","coordinate_update.weight"):
            assert torch.equal(src[key],got[key])
        _,again,_=init(arm,seed)
        assert state_sha(m)==state_sha(again)
        pointers=[p.untyped_storage().data_ptr() for p in m.parameters()]
        assert len(set(pointers))==len(pointers)
        assert sum(p.numel() for p in m.parameters())==JOINT_PARAMS[arm]

@pytest.mark.parametrize("arm",ARMS)
def test_graph(arm):
    c,m,_=init(arm,42)
    assert m.loops==4 and not m.shifted and m.project.out_channels==(114 if arm=="E1" else 192)
    cores=m.blocks
    assert len(cores)==(4 if arm=="E1" else 1)
    assert all(x.window_size==8 and x.attn.num_heads==6 and x.attn.head_dim==(19 if arm=="E1" else 32) for x in cores)
    assert all(x.ffn[0].out_features==(432 if arm=="E1" else 768) for x in cores)
    norms=m.loop_norm_layers()
    assert len(norms)==4 and all(len(pair)==2 for pair in norms)
    for pos in (0,1):
        assert len({norms[i][pos].weight.untyped_storage().data_ptr() for i in range(4)})==(1 if arm=="E2" else 4)
    assert m.fuse[0].in_channels==(178 if arm=="E1" else 256)
    assert m.fuse[0].out_channels==192 and m.fuse[1].num_groups==24
    assert (m.time_gates is None)==(arm!="E1")
    if arm=="E1":
        assert len(set(block_hashes(m)))==4 and m.time_gates.mlp[-1].out_features==342
    else:
        assert not any(k.startswith("time_gates.") for k in m.state_dict())

@pytest.mark.parametrize("arm",ARMS)
def test_forward_grad_and_pruning(arm):
    c,m,_=init(arm,42)
    x=torch.randn(2,3,64,72,generator=torch.Generator().manual_seed(2000))
    m.train()
    traces=[]
    values=m.forward_depth_stages(x,loop_count=4,channel_trace=lambda i,b,a,g:traces.append((i,b.detach(),a.detach(),g)))
    assert list(values)==["early","final"] and len(traces)==4
    assert all(v["density"].shape==(2,1,16,18) for v in values.values())
    objective=sum(v["density"].sum()+v["offsets"].sum()+v["logits"].sum() for v in values.values())
    objective.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    for p in m.blocks:
        assert p.attn.in_proj_weight.grad.abs().sum()>0
    if arm in ("E2","E3"):
        assert all(all(torch.equal(v,torch.ones_like(v)) for v in scale.values()) for _,_,_,scale in traces)
    m.eval()
    p=deploy(arm,m,c)
    assert set(m.state_dict())-set(p.state_dict())==POINT_KEYS
    assert sum(q.numel() for q in p.parameters())==DEPLOY_PARAMS[arm]
    with torch.inference_mode():
        for prec in (False,True):
            with torch.autocast("cpu",dtype=torch.bfloat16,enabled=prec):
                a=m(x)["density"]
                b=p(x)["density"]
            assert torch.isfinite(a).all() and torch.equal(a,b)
