"""CPU-only checks for the deployed lateral and padded stride-four targets."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from loopcrowd.targets import point_targets
from scripts.prepare_lc051a import ARMS, PREV, deploy, init, read, rows


@torch.no_grad()
def audit():
    datasets=read(Path("../lc051a-plans.json"))
    plan=datasets["SHB"]["plans"][ARMS[0]]
    prior=rows(PREV/"layerwise_flops.csv")
    current=plan["profiles"]
    assert [{k:str(v) for k,v in r.items()} for r in current if r["arm"] not in ARMS]==prior
    lateral=[r for r in current if r["layer"]=="lateral8"]
    assert len(lateral)==1 and lateral[0]["flops"]==201326592
    print("Archived five-model layerwise counts and lateral delta PASS")
    for tag,f in datasets.items():
        p=f["plans"][ARMS[0]]
        model=deploy(init(p["config"])[0],p["deployment_config"])
        assert not model.lateral8.weight.count_nonzero()
        for bf16 in (True,False):
            calls=[]
            hooks=[getattr(model,k).register_forward_hook(lambda *args,key=k:calls.append(key))
                   for k in ("p3","lateral8","fuse","density")]
            with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
                y=model(torch.randn(1,3,80,112))["density"]
            for hook in hooks:
                hook.remove()
            assert calls==["p3","lateral8","fuse","density"]
            target=point_targets(np.asarray([[2.,3.]]),112,80,valid_width=101,valid_height=73)
            valid=target["valid"]
            assert valid.shape==y.shape[1:]==(1,20,28) and valid.sum()==19*26 and valid[:,:19,:26].all()
            assert y.isfinite().all()
        # Check decoder addition independently using nonzero synthetic features.
        p2=torch.randn(1,64,20,26)
        tokens=torch.randn(1,5,7,192)
        skip=F.interpolate(torch.randn(1,192,10,13),size=(20,26),mode="nearest")
        q=F.interpolate(tokens.permute(0,3,1,2),size=(20,26),mode="nearest")
        assert torch.equal(model._decode_features(p2,tokens,skip8=skip),model.fuse(torch.cat((p2,q+skip),1)))
        print(tag,"FP32/BF16 single lateral deployment, stride4 masks and synthetic addition PASS")


if __name__=="__main__":
    torch.set_num_threads(2)
    audit()
