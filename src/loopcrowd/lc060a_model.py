"""LC-060A exact registered fixed-depth budget ablations (opt-in only)."""
from copy import deepcopy
import torch
from torch import nn
from loopcrowd.experiment import make_model as historical_make
from loopcrowd.model import LoopCrowd, WindowBlock
from loopcrowd.model.continuous_time import BRANCHES, TimeGates

ARMS=("E1","E2","E3")
POINT_KEYS={f"{layer}.{part}" for layer in ("point_logits","point_offsets","coordinate_update") for part in ("weight","bias")}
DEPLOY_PARAMS={"B":1637505,"U":2969793,"E1":1638033,"E2":1595649,"E3":1597953}
JOINT_PARAMS={k:v+1946 for k,v in DEPLOY_PARAMS.items()}

class AblationLoopCrowd(LoopCrowd):
    def loop_norm_layers(self):
        if self.lc060a_arm=="E2":
            # Repeated references are diagnostics only; exactly ONE registered pair.
            return ((self.blocks[0].norm1,self.blocks[0].norm2),)*4
        return super().loop_norm_layers()

    def forward(self, images, *, channel_trace=None, **kwargs):
        # Retain historical diagnostics API without adding gates or multiplication
        # to E2/E3. Observe the actual input/output of each executed block.
        if self.lc060a_arm not in ("E2","E3") or channel_trace is None:
            return super().forward(images,channel_trace=channel_trace,**kwargs)
        n=0
        def observe(_module,args,out):
            nonlocal n
            before=args[0]
            ones=before.new_ones(before.shape[-1],dtype=torch.float32)
            channel_trace(n,before,out,{name:ones for name in BRANCHES})
            n+=1
        handle=self.blocks[0].register_forward_hook(observe)
        try:
            result=super().forward(images,**kwargs)
            if n!=4:
                raise RuntimeError("invalid fixed-depth diagnostic trace")
            return result
        finally:
            handle.remove()

def narrow_block():
    block=WindowBlock(114,6,8)
    block.ffn=nn.Sequential(nn.Linear(114,432),nn.GELU(),nn.Linear(432,114))
    return block

def _build_narrow(model,seed):
    # This is a separate, explicit seed stream for tensors whose shape changes.
    # Restore the outer RNG exactly, preserving every common-shape initialization.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model.project=nn.Conv2d(128,114,1)
        model.fuse[0]=nn.Conv2d(178,192,3,padding=1,bias=False)
        first=narrow_block()
        gates=TimeGates(114)
    extra=[]
    for step in (2,3,4):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1000*seed+step)
            block=narrow_block()
        del block.norm1,block.norm2
        extra.append(block)
    # Same-shape gate MLP input, encoder buffers, and all decoder/heads stay
    # bit-identical to the archived B initialization. Output tensors change shape.
    gates.mlp[0].load_state_dict(model.time_gates.mlp[0].state_dict())
    gates.encodings.copy_(model.time_gates.encodings)
    model.blocks=nn.ModuleList([first,*extra])
    model.loop_norms=nn.ModuleList(nn.ModuleList(deepcopy(n) for n in (first.norm1,first.norm2)) for _ in range(3))
    model.time_gates=gates
    model.shared=False
    return model

def build(arm, config, deployment=False, initialize=True):
    """Build the exact graph; caller controls the historical seed before invocations.

    config is the original registered LC057A joint config, with an optional
    lc060a_arm label. The legacy constructor is not modified.
    """
    if arm not in DEPLOY_PARAMS:
        raise ValueError("unregistered LC060A architecture")
    cfg={k:v for k,v in config.items() if k!="lc060a_arm"}
    if cfg.get("seed") not in (42,43,44) or not cfg.get("continuous_time") or not cfg.get("loop_norm"):
        raise ValueError("LC060A requires historical fixed PLG-D joint model config")
    cfg["variant"]="unshared_4" if arm=="U" else "shared_4"
    cfg["density_regression"]="dual"
    cfg["hqr"]=True
    cfg["qp_lcu"]=True
    model=historical_make(cfg,initialize=initialize)
    if arm in ARMS:
        model.__class__=AblationLoopCrowd
        model.lc060a_arm=arm
    if arm=="E1":
        _build_narrow(model,int(cfg["seed"]))
    if arm in ("E2","E3"):
        model.time_gates=None
        if arm=="E2":
            model.loop_norms=None
    if deployment:
        model.density_mode="density"
        model.hqr=False
        del model.point_logits,model.point_offsets
        model.coordinate_update=None
    expected=(DEPLOY_PARAMS if deployment else JOINT_PARAMS)[arm]
    if sum(p.numel() for p in model.parameters())!=expected:
        raise RuntimeError(f"{arm} parameter count differs from registered count {expected}")
    return model

def deploy(arm,joint,config):
    """Strict six-tensor deletion from a restored joint EMA + live BN state."""
    with torch.random.fork_rng(devices=[]):
        model=build(arm,config,deployment=True,initialize=False)
    full=joint.state_dict()
    expected=model.state_dict()
    if set(full)-set(expected)!=POINT_KEYS or not expected.keys()<=full.keys():
        raise RuntimeError("deployment must remove exactly the point-only tensors")
    vals={k:full[k] for k in expected}
    if not all(vals[k].shape==v.shape and vals[k].dtype==v.dtype for k,v in expected.items()):
        raise RuntimeError("deployment tensor shape or dtype differs")
    model.load_state_dict(vals,strict=True)
    if not all(torch.equal(v,vals[k]) for k,v in model.state_dict().items()):
        raise RuntimeError("deployment tensor copy differs")
    return model.eval()
