"""LC-060A: all-nine-E80 barrier, native512-only evaluation and fixed paired image analysis.

Run from the frozen worktree. `evaluate` creates PRIVATE outputs; `summarize`
exports derived errors without annotations, original counts, weights or local paths.
Neither command trains or downloads. No test observations enter training or tuning.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np


PARENT = "5f905c31de1c0ec1647a2e1855b19a0ea6cd9e9a"
HIST = Path("reports/LC-057A")
HIST_REF = {
    "results/per_image.csv": "c86ae42d2b04a818eeaf74701686d9e295c6c3b49d0f49c0fe059a7f95ebd5b2",
    "results/seed_metrics.csv": "fb614a2988d4ea82fc4765c89f3b647425ac4871a419ccc9ae62f61ee85e88a0",
    "results/ci.csv": "f1608c71407dbf8f28dd7030debc274f8338d1f937183a24aa9f357c68f8f0de",
    "freeze.json": "52e2f910d2eaa7eea902137d3196937613bd706a5d129ee597ac7fbff18ab7cc",
}
SEEDS = (42, 43, 44)
NEW = ("E1", "E2", "E3")
ARMS = (*NEW, "B", "U")
ORDER = tuple((a, s) for s in SEEDS for a in NEW)
MAP = {"BJ-PLG-D": "B", "UJ-PLG-D": "U"}
N = 316
NTILES = 1896
DEPLOY = dict(E1=1638033, E2=1595649, E3=1597953, B=1637505, U=2969793)
GAME = tuple("game" + str(k) for k in range(4))
METRICS = ("mae", "rmse", *GAME, "bias")
CONTRASTS = (("B","E1","primary"), ("E3","E2","primary"), ("B","E3","primary"),
             ("B","E2","descriptive"), ("B","U","descriptive"))
GEO = ("width", "height", "original_gt", "cleaned_gt", "tiles")
PRIVATE_FIELDS = ("dataset", "arm", "seed", "id", "protocol", "source", *GEO, "tile_size",
                  "physical_tiles", "mass_error", "predicted", *GAME)
NEW_SOURCE = "LC-060A measured E80"
OLD_SOURCE = "#172 native512 measured (no new inference)"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json_x(p, v):
    with Path(p).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def write_csv_x(p, rows):
    rows = list(rows)
    need(bool(rows), "empty table")
    with Path(p).open("x", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def rows_csv(p):
    with Path(p).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def hist_path(name):
    p = HIST / name
    need(digest(p) == HIST_REF[name], "historical file does not match #172: " + name)
    return p


def group_name(a,s):
    return f"s{s}-{a}"


def check_bundle(bundle, freeze_hash):
    need(bundle.get("status") == "ALL_TRAINING_SEALED" and bundle.get("parent") == PARENT,
         "not the registered parent or missing complete training barrier")
    need(bundle.get("freeze_sha256") == freeze_hash and re.fullmatch("[0-9a-f]{64}",freeze_hash),
         "freeze mismatch")
    groups = bundle.get("groups", {})
    need(isinstance(groups,dict) and set(groups) == {group_name(a,s) for a,s in ORDER},
         "all nine registered E80 seals are required, including the last seed")
    for a,s in ORDER:
        g = groups[group_name(a,s)]
        need((g["arm"],g["seed"],g["epoch"],g["steps"]) == (a,s,80,4000), "wrong E80 endpoint")
        need(g["deployment_parameters"] == DEPLOY[a] and g["training_parameters"] > DEPLOY[a],
             "wrong measured parameter count")
        for k in ("config_sha256","checkpoint_sha256","joint_sha256","deployment_sha256"):
            need(isinstance(g[k],str) and re.fullmatch("[0-9a-f]{64}",g[k]), "invalid seal: "+k)
        need(isinstance(g["training_commit"],str) and re.fullmatch("[0-9a-f]{40}",g["training_commit"]),
             "invalid training commit")
    return groups


def frozen_bundle(root, freeze):
    return check_bundle(read(root/"all_training_sealed.json"), digest(freeze))


def indexed(rows, expected, n=N):
    out = {}
    for r in rows:
        a,s = r["arm"],int(r["seed"])
        i = r["id"]
        need((a,s) in expected and r["dataset"] == "SHB" and r["protocol"] == "native512" and
             int(r["tile_size"]) == 512 and r["source"] == "measured", "wrong cell/source/protocol")
        need(isinstance(i,str) and re.fullmatch(r"test/IMG_[0-9]+", i), "invalid canonical test ID")
        b = out.setdefault((a,s),{})
        need(i not in b, "duplicate ID in one cell")
        geo = tuple(int(r[k]) for k in GEO)
        w,h,gt,clean,t = geo
        need(w>0 and h>0 and gt>=clean>=0 and t>0 and t==int(r["physical_tiles"]), "invalid geometry/count")
        pred,me,*games = [float(r[k]) for k in ("predicted","mass_error",*GAME)]
        need(all(math.isfinite(x) and x>=0 for x in [pred,me,*games]), "negative/nonfinite observation")
        tol = 1e-9+1e-12*pred
        need(me<=tol and abs(games[0]-abs(pred-clean))<=tol, "invalid mass / cleaned GAME0")
        need(all(hi+tol>=lo for lo,hi in zip(games,games[1:])), "GAME partition error")
        b[i]=(geo,(pred-gt,*games))
    need(set(out)==set(expected) and all(len(b)==n for b in out.values()), "incomplete 316-image seed/cell")
    first = next(iter(out.values()))
    for b in out.values():
        need(set(b)==set(first) and all(b[i][0]==first[i][0] for i in first),
             "unpaired ID, geometry, raw or cleaned count")
    return out


def historical():
    def selected():
        for r in rows_csv(hist_path("results/per_image.csv")):
            if r["dataset"]=="SHB" and r["protocol"]=="native512":
                need(r["arm"] in MAP and int(r["seed"]) in SEEDS, "unregistered SHB row in #172")
                yield dict(r,arm=MAP[r["arm"]])
    return indexed(selected(), {(a,s) for a in ("B","U") for s in SEEDS})


def cell_dir(root,a,s):
    return root/"eval-native512"/group_name(a,s)


def check_record(rec,geom):
    i,_,w,h,orig,pts=rec
    need(i in geom and (w,h,orig,len(pts))==geom[i][0][:4], "frozen cohort meaning/order changed")


def verify_result(folder,g):
    p = folder/"per_image.private.csv"
    k = read(folder/"complete.json")
    need(k["status"]=="COMPLETE" and k["arm"]==g["arm"] and k["seed"]==g["seed"] and
         k["deployment_sha256"]==g["deployment_sha256"] and k["checkpoint_sha256"]==g["checkpoint_sha256"] and
         k["rows"]==N and k["physical_tiles"]==NTILES and k["per_image_sha256"]==digest(p),
         "private result is incomplete or changed")
    return p


def evaluate(root,cache_root,freeze):
    # Refuse even a CUDA query, test-image read or loader construction before validating ALL E80 seals.
    groups = frozen_bundle(root,freeze)
    archive = historical()
    geometry = archive["B",42]
    old = read(hist_path("freeze.json"))
    cache = cache_root/"private-SHB.npz"
    need(cache.stat().st_size==old["private_cohort_refs"]["SHB"]["bytes"] and
         digest(cache)==old["private_cohort_refs"]["SHB"]["sha256"], "wrong private SHB cache")
    from scripts.eval_lc056a import read_cache
    from scripts.run_lc054a import infer_one
    from scripts.prepare_lc054a import WARMUP
    from scripts.run_lc060a import load_deployment
    from loopcrowd.inference import autocast
    from loopcrowd.experiment import state_sha
    import torch
    records=read_cache(cache_root,"SHB")
    need(len(records)==N and {r[0] for r in records}==set(geometry),"hash-verified cohort IDs mismatch")
    for rec in records:
        check_record(rec,geometry)
    work=root/"eval-native512"; work.mkdir(exist_ok=True)
    pending=[]
    for a,s in ORDER:
        folder=cell_dir(root,a,s)
        if (folder/"complete.json").exists():
            verify_result(folder,groups[group_name(a,s)])
        else:
            need(not folder.exists(), "partial/unsealed scoring directory; retain evidence and audit before recovery")
            pending.append((a,s))
    if not pending:
        return
    device=torch.device("cuda:0")
    need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(), "single supported BF16 GPU required")
    with torch.inference_mode():
        for a,s in pending:
            need(frozen_bundle(root,freeze)==groups,"training barrier changed during scoring")
            g=groups[group_name(a,s)]
            folder=cell_dir(root,a,s)
            model,facts=load_deployment(a,s,root)
            need(facts==g and state_sha(model)==g["deployment_sha256"] and
                 sum(p.numel() for p in model.parameters())==DEPLOY[a],"restored model differs from E80 seal")
            folder.mkdir(exist_ok=False)
            p=folder/"per_image.private.csv"; began=time.monotonic()
            c={"physical_tiles":0}
            try:
                model.eval().to(device)
                torch.cuda.reset_peak_memory_stats(device)
                x=torch.zeros(1,3,512,512,device=device)
                for _ in range(WARMUP):
                    with autocast(device,"bf16"):
                        y=model(x)["density"]
                    need(torch.isfinite(y).all().item(), "nonfinite warmup")
                torch.cuda.synchronize(); del x,y
                with p.open("x", newline="", encoding="utf-8", buffering=1) as f:
                    wr=csv.DictWriter(f,fieldnames=PRIVATE_FIELDS,lineterminator="\n")
                    wr.writeheader()
                    for rec in records:
                        vals=infer_one(model,rec,512,device,lambda:None,c)
                        row=dict(dataset="SHB",arm=a,seed=s,protocol="native512",source="measured",**vals)
                        need(row["id"]==rec[0] and tuple(int(row[k]) for k in GEO)==geometry[rec[0]][0],
                             "measured record metadata disagree")
                        wr.writerow({k:row[k] for k in PRIVATE_FIELDS})
                torch.cuda.synchronize()
                need(c["physical_tiles"]==NTILES and state_sha(model.cpu())==g["deployment_sha256"],"changed state/tiling")
                indexed(rows_csv(p),{(a,s)})
                write_json_x(folder/"complete.json",dict(status="COMPLETE",arm=a,seed=s,rows=N,
                    physical_tiles=c["physical_tiles"],deployment_sha256=g["deployment_sha256"],
                    checkpoint_sha256=g["checkpoint_sha256"],per_image_sha256=digest(p),
                    elapsed_seconds=time.monotonic()-began,peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
            except BaseException as ex:
                # No private filesystem paths or dataset annotations in the status receipt.
                write_json_x(folder/"failed.json",dict(status="INCOMPLETE",arm=a,seed=s,
                    exception_class=type(ex).__name__,physical_tiles=c["physical_tiles"]))
                raise
            finally:
                del model
                torch.cuda.empty_cache()

def measure(arr):
    # Columns: signed whole-image error (prediction minus ORIGINAL count), then four CLEANED-point GAME errors.
    err=arr[...,0]
    return np.stack([np.abs(err).mean(axis=-1),np.sqrt(np.square(err).mean(axis=-1)),
                     *[arr[...,j].mean(axis=-1) for j in range(1,5)],err.mean(axis=-1)],axis=-1)


def paired_stats(cells, n=N):
    expect={(a,s) for a in ARMS for s in SEEDS}
    need(set(cells)==expect,"no aggregate scores without all 15 registered groups")
    base=cells["B",42]; ids=sorted(base)
    need(len(ids)==n and n>0,"incorrect SHB cohort size")
    arrays={}
    for k,group in cells.items():
        need(set(group)==set(ids) and all(group[i][0]==base[i][0] for i in ids),
             "unmatched image/geometry/count metadata")
        arrays[k]=np.asarray([group[i][1] for i in ids],dtype=np.float64)
        need(arrays[k].shape==(n,5) and np.isfinite(arrays[k]).all(),"bad numeric vectors")
    # A single draw matrix is shared by all models AND seeds. Do not pool seed-image cells
    # or bootstrap seeds. The seed-mean CI averages paired deltas within each image draw.
    draws=np.random.Generator(np.random.PCG64(2000)).integers(n,size=(2000,n))
    vals={k:measure(v) for k,v in arrays.items()}
    need(all(np.isfinite(v).all() for v in vals.values()),"overflow/nonfinite metrics")
    boots={k:np.mean(np.abs(v[:,0])[draws],axis=1,dtype=np.float64) for k,v in arrays.items()}
    metrics=[]; summary=[]; contrasts=[]; cis=[]; published=[]
    for a in ARMS:
        vv=np.array([vals[a,s] for s in SEEDS])
        for j,s in enumerate(SEEDS):
            metrics.append(dict(arm=a,seed=s,n=n,source=NEW_SOURCE if a in NEW else OLD_SOURCE,
                                **dict(zip(METRICS,vv[j],strict=True))))
            for i in ids:
                e,g0,g1,g2,g3=cells[a,s][i][1]
                published.append(dict(arm=a,seed=s,id=i,protocol="native512",source=NEW_SOURCE if a in NEW else OLD_SOURCE,
                                      signed_error=e,game0=g0,game1=g1,game2=g2,game3=g3))
        for j,m in enumerate(METRICS):
            summary.append(dict(arm=a,metric=m,mean=float(vv[:,j].mean()),sample_sd=float(vv[:,j].std(ddof=1))))
    for l,r,role in CONTRASTS:
        lab=f"{l}-{r}"
        ds=np.array([vals[l,s]-vals[r,s] for s in SEEDS])
        sim=np.array([boots[l,s]-boots[r,s] for s in SEEDS])
        for j,m in enumerate(METRICS):
            kwargs=dict(contrast=lab,role=role,metric=m)
            for z,s in enumerate(SEEDS):
                contrasts.append(dict(**kwargs,seed=s,delta=ds[z,j],sample_sd="",negative="",ties="",positive=""))
            d=ds[:,j]
            contrasts.append(dict(**kwargs,seed="seed_mean",delta=d.mean(),sample_sd=d.std(ddof=1),
                                  negative=int((d<0).sum()),ties=int((d==0).sum()),positive=int((d>0).sum())))
        for z,s in enumerate((*SEEDS,"seed_mean")):
            v=sim[z] if z<len(SEEDS) else sim.mean(axis=0)
            lo,hi=np.quantile(v,[.025,.975],method="linear")
            cis.append(dict(contrast=lab,role=role,metric="mae",seed=s,
                estimate=ds[z,0] if z<len(SEEDS) else ds[:,0].mean(),lo=lo,hi=hi,
                draws=2000,prng="PCG64",rng_seed=2000,n_images=n))
    return dict(per_image=published,seed_metrics=metrics,summary=summary,paired=contrasts,mae_ci=cis)


def check_reference(tables):
    # Independent embedded positive control: ensure our matched-B/U estimates and intervals reproduce #172.
    refvals={(MAP[r["arm"]],int(r["seed"])):r for r in rows_csv(hist_path("results/seed_metrics.csv"))
             if r["dataset"]=="SHB" and r["protocol"]=="native512"}
    need(set(refvals)=={(a,s) for a in ("B","U") for s in SEEDS},"missing historical baseline metrics")
    for row in tables["seed_metrics"]:
        a,s=row["arm"],row["seed"]
        if a in ("B","U"):
            need(all(math.isclose(row[k],float(refvals[a,s][k]),rel_tol=2e-12,abs_tol=2e-12) for k in METRICS),
                 "historical metrics do not reproduce #172")
    ci={r["seeds"]:r for r in rows_csv(hist_path("results/ci.csv")) if
        (r["dataset"],r["protocol"],r["contrast"],r["metric"])==("SHB","native512","B-U","mae")}
    for row in tables["mae_ci"]:
        if row["contrast"]!="B-U":
            continue
        k="42,43,44" if row["seed"]=="seed_mean" else str(row["seed"])
        need(k in ci and all(math.isclose(row[f],float(ci[k][f]),rel_tol=2e-12,abs_tol=2e-12)
                    for f in ("estimate","lo","hi")),"historical paired bootstrap CI mismatch")


def complexity_rows(document,groups):
    facts=document.get("complexity",document)
    need(set(facts)==set(ARMS),"missing graph measurement")
    out=[]
    for a in ARMS:
        g=facts[a]
        tr,dep,fl=(g[k] for k in ("training_parameters","deployment_parameters","dense_flops"))
        need(all(type(v) is int for v in (tr,dep,fl)) and tr>dep==DEPLOY[a] and fl>0,
             "bad 512x512 measured graph")
        if a in NEW:
            need(all(groups[group_name(a,s)]["training_parameters"]==tr for s in SEEDS),
                 "graph and E80 parameter counts differ")
        else:
            need((tr,fl)==({"B":1639451,"U":2971739}[a],40364195840),
                 "not the accepted #172 dense-FLOP convention")
        out.append(dict(arm=a,training_parameters=tr,deployment_parameters=dep,dense_flops=fl,
                        gflops512=fl/1e9,delta_deploy_vs_B=dep-DEPLOY["B"],
                        pct_deploy_vs_B=100*(dep-DEPLOY["B"])/DEPLOY["B"]))
    return out


def paper_table(tables):
    by={(r["arm"],r["metric"]):r for r in tables["summary"]}
    costs={r["arm"]:r for r in tables["complexity"]}
    names=dict(E1="E1 Narrow Untied",E2="E2 Basic Sharing",E3="E3 Sharing + LN",
               B="B BJ-PLG-D",U="U UJ-PLG-D")
    lines=["# SHB native512, E80: matched-seed ablation","",
        "| Model | Source | Train params | Deploy params | GFLOPs/tile | MAE | RMSE | GAME(0) | GAME(1) | GAME(2) | GAME(3) | Mean signed error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        fields=[names[a],"new" if a in NEW else "reused #172",str(costs[a]["training_parameters"]),
                str(costs[a]["deployment_parameters"]),f'{costs[a]["gflops512"]:.3f}']
        fields.extend(f'{by[a,k]["mean"]:.3f} ± {by[a,k]["sample_sd"]:.3f}' for k in METRICS)
        lines.append("| "+" | ".join(fields)+" |")
    lines.extend(["","Mean ± sample SD across seeds 42, 43 and 44 (316 identical test images per seed). "
        "MAE/RMSE and signed error use the original count; GAME uses cleaned coordinates.",
        "The image-paired 95% MAE-difference intervals are conditional on the fitted models; "
        "they do not quantify training-seed uncertainty. Negative MAE differences favor the first model. "
        "The sign of mean signed error indicates undercount or overcount, not superiority.",
        "E1 changes width and sharing jointly; B−E1 is a matched-parameter-budget comparison, "
        "not a pure weight-sharing or matched-compute effect. No significance across training seeds is claimed."])
    return "\n".join(lines)+"\n"


def summarize(root,freeze,complexity,out):
    groups=frozen_bundle(root,freeze)
    hist=historical()
    def incoming():
        for a,s in ORDER:
            g=groups[group_name(a,s)]
            p=verify_result(cell_dir(root,a,s),g)
            for row in rows_csv(p):
                need((row["arm"],row["seed"])==(a,str(s)),"private file arm/seed mixed")
                yield row
    obs=indexed(incoming(),set(ORDER))
    t=paired_stats(hist|obs)
    check_reference(t)
    t["complexity"]=complexity_rows(read(complexity),groups)
    need(len(t["per_image"])==4740 and len(t["seed_metrics"])==15 and len(t["mae_ci"])==20,
         "incomplete official matrix")
    # Every preflight and comparison finishes BEFORE publishing. Exclusive directory refuses overwrite.
    out.mkdir(parents=True,exist_ok=False)
    for name,data in t.items():
        write_csv_x(out/(name+".csv"),data)
    with (out/"paper_table.md").open("x",encoding="utf-8",newline="\n") as f:
        f.write(paper_table(t))
    write_json_x(out/"complete.json",dict(status="COMPLETE_SCORING",parent=PARENT,freeze_sha256=digest(freeze),
        training_barrier_sha256=digest(root/"all_training_sealed.json"),complexity_sha256=digest(complexity),
        reference_sha256=HIST_REF,n_new=2844,n_reused=1896,n_total=4740,n_seeds=3,
        historical_inference_calls=0,historical_statistic_reproduction="PASS",
        data_policy="derived per-image errors only; local private evidence retains predictions, counts and seals",
        output_sha256={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sp=ap.add_subparsers(dest="action",required=True)
    for action in ("evaluate","summarize"):
        cmd=sp.add_parser(action);cmd.add_argument("--root",type=Path,required=True)
        cmd.add_argument("--freeze",type=Path,default=Path("reports/LC-060A/freeze.json"))
        if action=="evaluate":
            cmd.add_argument("--cache-root",type=Path,required=True)
        else:
            cmd.add_argument("--complexity",type=Path,default=Path("reports/LC-060A/model-preflight.json"))
            cmd.add_argument("--out",type=Path,required=True,help="new directory, never overwrites")
    args=ap.parse_args()
    if args.action=="evaluate":
        evaluate(args.root,args.cache_root,args.freeze)
    else:
        summarize(args.root,args.freeze,args.complexity,args.out)


if __name__=="__main__":
    main()
