"""CPU-only LC060A certificate, run from isolated lc060a worktree."""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from loopcrowd.experiment import state_sha,seed_all
from loopcrowd.lc060a_model import build,deploy,ARMS,JOINT_PARAMS,DEPLOY_PARAMS,POINT_KEYS
from loopcrowd.lc057a import MatchedCrops,bindings
from loopcrowd.data import collate_crop_bins
from loopcrowd.manifest import Record
from scripts.prepare_lc057a import plan,load,FREEZE,D,U
from scripts.profile import forward_costs
from scripts.run_lc030a import block_hashes

def fingerprint(tensor):
    x=tensor.detach().cpu().contiguous()
    return hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

def initialized(arm,seed):
    c=plan("SHB",U if arm=="U" else D,seed)["config"]
    seed_all(seed)
    m=build(arm,c,initialize=True)
    return c,m,torch.get_rng_state().clone()

def breakdown(m):
    out={}
    for key,p in m.named_parameters():
        prefix=key.split(".")[0]
        out[prefix]=out.get(prefix,0)+p.numel()
    return out

def historic(c,arm,seed,freeze):
    # Historical freeze contains every seed initialization, including B42.
    key=f"SHB_{D if arm=='B' else U}_s{seed}"
    return freeze["initializations"][key]["initial_sha256"]

def make_certificate():
    torch.set_num_threads(2)
    assert torch.version.cuda=="12.8" and torch.__version__=="2.8.0+cu128",torch.__version__
    freeze=load(FREEZE)
    init_checks={}
    graph={}
    complexity={}
    for seed in (42,43,44):
        c,b,br=initialized("B",seed)
        _,u,ur=initialized("U",seed)
        for name,m in (("B",b),("U",u)):
            assert state_sha(m)==historic(c,name,seed,freeze),(name,seed,state_sha(m),historic(c,name,seed,freeze))
        assert torch.equal(br,ur)
        for arm in ("B","U",*ARMS):
            cfg,m,r=initialized(arm,seed)
            assert torch.equal(r,br)
            src=b.state_dict();st=m.state_dict()
            common=sorted(k for k,v in st.items() if k in src and v.shape==src[k].shape)
            assert all(torch.equal(st[k],src[k]) for k in common),(arm,seed)
            changed=sorted(k for k,v in st.items() if k in src and v.shape!=src[k].shape)
            added=sorted(st.keys()-src.keys());removed=sorted(src.keys()-st.keys())
            # Independent extra cores are compared against the actual registered narrow builder/seed stream.
            core_hashes=block_hashes(m)
            if arm in ("U","E1"):
                assert len(core_hashes)==len(set(core_hashes))==4
            assert len({p.untyped_storage().data_ptr() for p in m.parameters()})==len(list(m.parameters()))
            p=deploy(arm,m,cfg)
            assert set(st)-set(p.state_dict())==POINT_KEYS
            # Tensor names + individual hashes make all shape-preserving pairings independently inspectable.
            init_checks[f"{arm}_{seed}"]={"state_sha256":state_sha(m),"reference_B_sha256":state_sha(b),
                "reference_U_sha256":state_sha(u),"rng_sha256":fingerprint(r),"deployment_init":state_sha(p),
                "same_shape_equal_count":len(common),"equal_tensors":{k:fingerprint(st[k]) for k in common},
                "changed_shape":{k:{"B":list(src[k].shape),"actual":list(st[k].shape),"initial_sha256":fingerprint(st[k])} for k in changed},
                "added":{k:{"shape":list(st[k].shape),"initial_sha256":fingerprint(st[k])} for k in added},
                "removed":removed,"core_sha256":core_hashes,"seed_streams":[seed,*([seed*1000+s for s in (2,3,4)] if arm in ("U","E1") else [])]}
            if seed==42:
                with torch.inference_mode():
                    m.eval()
                    # Actual FP32 deployment execution: the same historical cost hook for every arm.
                    cost=forward_costs(p,torch.zeros(1,3,512,512))
                    rec={"training_parameters":sum(x.numel() for x in m.parameters()),
                        "deployment_parameters":sum(x.numel() for x in p.parameters()),**cost,
                        "dense_gflops":cost["dense_flops"]/1e9,"total_including_gate_ops":sum(cost.values()),
                        "training_breakdown":breakdown(m),"deployment_breakdown":breakdown(p),
                        "relative_to_B_parameters":sum(x.numel() for x in p.parameters())/DEPLOY_PARAMS["B"]}
                assert rec["training_parameters"]==JOINT_PARAMS[arm] and rec["deployment_parameters"]==DEPLOY_PARAMS[arm]
                if arm in ("B","U"):assert rec["dense_flops"]==40364195840
                complexity[arm]=rec
                # Same-model frozen-state parity, not an accidental zero-density triviality:
                # random nonzero head in isolated CPU memory only; no fitted checkpoint.
                with torch.no_grad():m.density.weight.normal_(0,.02)
                p=deploy(arm,m,cfg)
                parity=[]
                with torch.inference_mode():
                    for precision in ("fp32","bf16"):
                        for shape in ((1,3,64,64),(2,3,80,72)):
                            x=torch.randn(shape,generator=torch.Generator().manual_seed(2000))
                            calls=[]
                            handles=[block.register_forward_hook(lambda *_:calls.append("block")) for block in p.blocks]
                            handles += [p.fuse.register_forward_hook(lambda *_:calls.append("fuse")),p.density.register_forward_hook(lambda *_:calls.append("density"))]
                            try:
                                with torch.autocast("cpu",dtype=torch.bfloat16,enabled=precision=="bf16"):
                                    a=m(x)["density"];bb=p(x)["density"]
                            finally:
                                for h in handles:h.remove()
                            assert torch.equal(a,bb) and torch.isfinite(a).all() and calls==["block"]*4+["fuse","density"],(arm,shape,precision,calls)
                            parity.append({"precision":precision,"shape":shape,"max_abs":float((a-bb).abs().max()),"calls":calls})
                graph[arm]={"deployment_parity":parity,"removed":sorted(POINT_KEYS)}
    print("INIT_COMPLEXITY_PARITY_PASS",flush=True)
    # Use the actual inherited PLG-D loss on a valid 768 crop (one synthetic
    # scene only; no optimizer updates, no benchmark data, no GPU).
    gradients={}
    with tempfile.TemporaryDirectory(prefix="lc060a-cpu-fixture-") as td:
        path=Path(td)
        im=np.random.default_rng(42).integers(0,256,(768,768,3),dtype=np.uint8)
        Image.fromarray(im).save(path/"fixture.png")
        points=[[x,y] for x in (100,130,160,320,350,420,500) for y in (48,66,97,600)]
        r=Record("fixture","fixture","train","fixture.png",768,768,points)
        for arm in ARMS:
            c,m,_=initialized(arm,42)
            m.train()
            image,t=collate_crop_bins([MatchedCrops([r],path,c,1)[0]])
            # Loss receives the exact inherited objective, including auxiliary
            # schedule, log-density and regional penalty (geometry audit metadata irrelevant).
            loss_fn,_=bindings(c,[])
            d={}
            with torch.autocast("cpu",dtype=torch.bfloat16,enabled=False):
                loss=loss_fn(m,image,t,c,d,loop_count=4,epoch=1)
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            norm_layers=m.loop_norm_layers()
            norm_counts=[len({norm_layers[i][j].weight.untyped_storage().data_ptr() for i in range(4)}) for j in (0,1)]
            assert norm_counts==([1,1] if arm=="E2" else [4,4])
            grads={k:float(p.grad.float().norm()) for k,p in m.named_parameters()}
            assert all(grads[f"blocks.{i}.attn.in_proj_weight"]>0 for i in range(len(m.blocks)))
            if arm=="E1":
                assert d["time_gate_delta_rms"].shape==(4,3) and grads["time_gates.mlp.2.weight"]>0
            else:
                assert d["time_gate_delta_rms"].shape==(4,3) and not d["time_gate_delta_rms"].any()
            gradients[arm]={"loss":float(loss),"positive_gradient_tensors":sum(x>0 for x in grads.values()),
                "gradient_l2":grads,"effective_layernorm_pairs":norm_counts,"gate_delta_rms":d["time_gate_delta_rms"].tolist(),
                "state_rms":d["time_state_rms"].tolist(),"optimizer_updates":0,"precision":"fp32","E2_LN_log_note":"E2 per-step diagnostic entries repeat the single shared affine gradient; not separate step-specific tensors" if arm=="E2" else None}
            print("ACTUAL_LOSS_GRADIENT_PASS",arm,float(loss),flush=True)
    return {"status":"PASS","runtime":{"torch":torch.__version__,"cuda_build":torch.version.cuda,
        "gpu_operations":0,"device":"cpu","loss_backward_precision":"fp32","prior_probe":"CPU 768 BF16 loss-backward probe stopped due to CPU emulation cost; no optimizer updates or formal outcomes; actual GPU BF16 admission handled separately"},"cost_method":"same #172 hook; 2 FLOPs/MAC for conv, linear, MHA projections and attention matmul; gate elementwise separate",
        "initializations":init_checks,"graph":graph,"complexity":complexity,"actual_PLG_D_gradient":gradients}

if __name__=="__main__":
    r=make_certificate()
    path=Path("reports/LC-060A/model-preflight.json")
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS_MODEL_PREFLIGHT",json.dumps(r["complexity"],sort_keys=True),flush=True)
