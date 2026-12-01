"""Freeze QPR on CPU and gate the conditional single formal attempt."""

import argparse
import math
from pathlib import Path
import signal
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import default_collate

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, write_json
from loopcrowd.manifest import Record
from loopcrowd.qp_lcu import build_scenes, crop_metadata
from loopcrowd.qpr import qpr_loss
from loopcrowd.targets import point_targets
from scripts.prepare_lc007d import initialization
from scripts.prepare_lc007k import assert_paired_exposure
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import read_csv
from scripts.run_lc008b2 import execute, require_clean_checkout, verify_source
from scripts.run_lc008c import historical_candidate_files
from scripts.run_lc008e import launch_lock
from scripts.run_lc008f import authorize as bind_authorization
from scripts.run_lc009a import LEDGER
from scripts.run_lc009e import CONFIG as QP_CONFIG, SCREEN as QP_SCREEN, preflight as qp_preflight


CONFIG = Path("configs/lc009f_qpr.json")
SCREEN = Path("configs/lc009f_launch.json")
REPORT = Path("reports/LC-009F")
FREEZE = REPORT/"freeze_manifest.json"
ARM = "S4-shift-768-LN-HQR-QP-LCU-QPR"
CASE = f"42/{ARM}"
QP = Path("reports/LC-009E/training_results")


def qp_record(name):
    path = QP/name
    item = read_json(QP/"index.json")["files"][name]
    require_file(path,item["sha256"],item["bytes"])
    return path


def authorize(owner,plan,digest,revision,tree,freeze_digest):
    bind_authorization(owner,plan,digest,revision,tree,freeze_digest,label="QPR")
    review_pr = owner["technical_review"].split("#",1)[0].rsplit("/",1)[1]
    if not review_pr.isdigit() or int(review_pr) <= 66:
        raise ValueError("parent review cannot authorize the QPR attempt")


def verify_qp_ledger(plan,order):
    spec = plan["references"]["QP-LCU"]
    index = read_json(QP/"index.json")
    seal = read_json(qp_record("e40_seal.json"))
    path,files = historical_candidate_files(spec,order)
    if (spec["index"] != qp_record("e40_image_index.jsonl").as_posix()
            or spec["sha256"] != seal["image_index"]["sha256"] or seal["image_index"]["bytes"] != 7578
            or seal["checkpoint"]["sha256"] != plan["qp_checkpoint_sha256"]
            or seal != read_json(path/"progress.json") or seal["manifest_sha256"] != plan["manifest_sha256"]
            or seal["ordered_image_ids"] != order or
            (seal["epoch"],seal["policy"],seal["ema_step"],seal["status"]) != (40,"ema",7200,"complete")
            or len(files) != 40 or sum(item["bytes"] for item in files) != index["native_candidate_bytes"]
            or index["native_candidate_bytes"] != 11663050):
        raise ValueError("QP-LCU parent ledger or checkpoint binding differs")
    require_file(path/"images.jsonl",seal["image_index"]["sha256"],seal["image_index"]["bytes"])
    require_file(path.parent/"last.pt",seal["checkpoint"]["sha256"],seal["checkpoint"]["bytes"])
    last = read_json(qp_record("checkpoint_index.json"))[-1]
    if (last["epoch"],last["step"],last["sha256"]) != (40,7200,seal["checkpoint"]["sha256"]):
        raise ValueError("QP-LCU parent checkpoint index differs")
    return dict(status="verified",image_files=len(files),ledger_sha256=spec["sha256"],
                native_bytes=index["native_candidate_bytes"],checkpoint=seal["checkpoint"])


def teacher_profile(model):
    p2 = torch.zeros(2,64,192,192)
    tokens = torch.zeros(2,96,96,192)
    samples = []
    with torch.autocast("cpu",dtype=torch.bfloat16):
        for _ in range(5):
            start=perf_counter()
            readout=model._detached_points(p2,tokens)
            samples.append(perf_counter()-start)
    if readout["logits"].shape != (2,2,192,192) or any(v.requires_grad for v in readout.values()):
        raise ValueError("QPR native teacher benchmark shape or gradient differs")
    cells = 2*192**2
    dense = 2*cells*(256*192*9+192*6)
    # Upper payload estimate counts FP32 upsample/concat/feature workspaces, plus BF16 casts and readouts.
    payload = cells*(4*(192+256+3*192)+2*(256+192+6))
    return dict(native_batch=2,crop=768,added_dense_forward_flops=dense,temporary_tensor_payload_bytes=payload,
                cpu_bf16_median_seconds=median(samples[1:]),cpu_bf16_max_seconds=max(samples[1:]))


def floor_profile(anchors,bin_width):
    size=768
    points=[[[x+.5,y+.5] for y in range(13,750,12) for x in range(13,750,12)][:n] for n in anchors]
    records=[Record(str(i),"synthetic","train","unused",size,size,pts) for i,pts in enumerate(points)]
    spacing=[np.full(len(pts),10.) for pts in points]
    scenes=build_scenes(records,spacing)
    targets=[]
    for pts,sp,scene in zip(points,spacing,scenes,strict=True):
        ids=np.arange(len(pts))
        t=point_targets(pts,size,size,spacings=sp,original_ids=ids,anchor_capacity=len(scene.heads))
        t.update(crop_metadata(scene,ids,(0,0),(size,size),t))
        t["qp_bins"]=torch.nn.functional.pad(scene.bins,(0,max(0,bin_width-scene.bins.shape[1])),value=-1)
        targets.append(t)
    target=default_collate(targets)
    original=target["offsets"]
    z=torch.zeros_like(target["labels"],dtype=torch.float32).fill_(-2.).requires_grad_()
    teacher_logits=torch.ones_like(z)
    teacher_logits[1].fill_(-2.)
    stage3=original.clone()
    stage3[1,:,0]+=.5
    timings=[]
    for _ in range(9):
        start=perf_counter()
        telemetry={}
        value=qpr_loss(dict(logits=teacher_logits,offsets=stage3),dict(logits=z,offsets=original),target,telemetry)
        torch.autograd.grad(value,z)
        timings.append(perf_counter()-start)
    if sum(float(telemetry[f"qpr_{case}"]) for case in ("retention","recovery")) != sum(anchors):
        raise ValueError("QPR generated full-size fixture did not exercise its complete loss")
    return dict(anchors=anchors,bin_width=int(target["qp_bins"].shape[-1]),
                cpu_median_seconds=median(timings[1:]),cpu_max_seconds=max(timings[1:]),
                retention=int(telemetry["qpr_retention"]),recovery=int(telemetry["qpr_recovery"]))


def resource_plan(parent,model,plan,benchmark):
    before=read_json(qp_record("evidence.json"))
    baseline=before["execution"]["charged_seconds"]
    train_seconds=sum(phase["seconds"] for phase in before["phases"] if phase["phase"]=="training")
    if benchmark:
        maximum=parent["metadata"]["maximum_batch"]
        bin_width=parent["resources"]["index_max_bin_gt"]
        timing=dict(teacher=teacher_profile(model),floor=floor_profile(maximum,bin_width))
    else:
        timing=read_json(REPORT/"initialization_audit.json")["resources"]["synthetic_cpu"]
    dense=timing["teacher"]["added_dense_forward_flops"]
    hqr_resources=read_json(Path("reports/LC-009A/initialization_audit.json"))["resources"]
    prior_forward=2*hqr_resources["paths"]["midpoint_final"]["hqr_dense_flops"]
    decoder_seconds=train_seconds*dense/prior_forward
    forecast=math.ceil((baseline+decoder_seconds)*1.25+7200*timing["floor"]["cpu_median_seconds"])
    anchors=parent["metadata"]["maximum_batch_anchors"]
    return dict(synthetic_cpu=timing,parent_charged_seconds=baseline,parent_training_seconds=train_seconds,
                original_dense_training_forward_flops_per_batch=prior_forward,added_forward_fraction=dense/prior_forward,
                decoder_gpu_time_proxy_seconds=decoder_seconds,projected_seconds=forecast,
                additional_host_to_device_bytes=0,exact_query_rows_upper=2*anchors,
                added_exact_query_payload_bound_bytes=anchors*parent["resources"]["index_max_bin_gt"]*96,
                budget_seconds=plan["limits_if_approved"]["gpu_seconds"],physical_headroom_bytes=plan["headroom_bytes"])


def preflight(manifest,plan,*,benchmark=False):
    require_file(CONFIG,plan["recipe_file_sha256"])
    candidate=read_config(CONFIG)
    if candidate != read_config(QP_CONFIG)|{"qpr":True} or json_digest(candidate)!=plan["recipe_sha256"]:
        raise ValueError("QPR recipe differs from QP-LCU plus one training flag")
    qp_plan=read_json(QP_SCREEN)
    if any(plan["references"].get(name)!=spec for name,spec in qp_plan["references"].items()):
        raise ValueError("QPR changed earlier historical inputs")
    parent=qp_preflight(manifest,qp_plan)
    reference=verify_qp_ledger(plan,parent["data"]["ordered_val_ids"])
    assert_paired_exposure(parent["exposure"],read_csv(qp_record("training.csv")))
    if (parent["data"]["manifest_sha256"],parent["data"]["cached_resnet18_sha256"],
            parent["original_training_spacing_sha256"]) != (plan["manifest_sha256"],plan["weight_sha256"],plan["spacing_sha256"]):
        raise ValueError("QPR data or cached pretraining differs")
    seed_all(42)
    model=make_model(candidate,initialize=True)
    actual=initialization(model)
    if (actual!=parent["initialization"]["hqr_initialization"] or actual["initial_sha256"]!=plan["initial_sha256"]
            or len(model.state_dict())!=95 or actual["parameters"]!=1599706):
        raise ValueError("QPR alters the QP-LCU initial tensors, parameters or RNG")
    resources=resource_plan(parent,model,plan,benchmark)
    blocked=resources["projected_seconds"]>=resources["budget_seconds"]
    if blocked and not benchmark:
        raise ValueError("QPR frozen resource estimate exceeds the authorized time")
    return parent|dict(status="BLOCKED" if blocked else "cpu_verified",plan_sha256=file_sha(SCREEN),
        planned_starts={CASE:actual|{"config_sha256":plan["recipe_sha256"]}},
        data=parent["data"]|{"matched_historical_arms":10},
        historical_candidates=parent["historical_candidates"]|{"QP-LCU":reference},resources=resources)


def deadline(signum,frame):
    raise TimeoutError("LC-009F external wall-clock limit reached")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-verify-only",action="store_true")
    mode.add_argument("--authorization",type=Path)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    plan=read_json(SCREEN)
    require_clean_checkout()
    git("merge-base","--is-ancestor",plan["parent"],"HEAD")
    if args.cpu_verify_only:
        torch.set_num_threads(2)
        result=preflight(args.manifest,plan,benchmark=True)
        require_clean_checkout()
        write_json(args.output,result)
        return 2 if result["status"]=="BLOCKED" else 0
    revision,tree=git("rev-parse","HEAD"),git("rev-parse","HEAD^{tree}")
    owner=read_json(args.authorization)
    authorize(owner,plan,file_sha(SCREEN),revision,tree,file_sha(FREEZE))
    verify_source(plan,read_json(FREEZE),revision,report_dir=f"{REPORT.as_posix()}/")
    signal.signal(signal.SIGTERM,deadline)
    with launch_lock("qpr"):
        execute(args.manifest,args.output,plan,revision,tree,owner,screen=SCREEN,preflight_check=preflight,
                recipe_path=CONFIG,case_label=CASE,attempt_name="lc009f-seed42.attempt.json",
                ledger_name=LEDGER,capture="capture_hqr")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
