"""Freeze QP-LCU on CPU, or launch the separately authorized fresh attempt."""

import argparse
import math
from pathlib import Path
import signal
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from loopcrowd.calibration import json_digest
from loopcrowd.crops import crop_points
from loopcrowd.data import TrainingCrops, training_spacings
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, write_json
from loopcrowd.manifest import Record, read_manifest
from loopcrowd.qp_lcu import BIN, NEIGHBORS, QUERY_ROWS, build_scenes, crop_metadata, qp_loss
from loopcrowd.targets import point_targets
from scripts.prepare_lc007d import initialization
from scripts.prepare_lc007k import assert_paired_exposure
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import read_csv
from scripts.run_lc008b2 import execute, require_clean_checkout, verify_source
from scripts.run_lc008c import reference_status
from scripts.run_lc008e import launch_lock
from scripts.run_lc008f import authorize as bind_authorization
from scripts.run_lc009a import CONFIG as HQR_CONFIG, LEDGER
from scripts.run_lc009b import SCREEN as PRS_SCREEN, hqr_record, preflight as prs_preflight


CONFIG = Path("configs/lc009e_qp_lcu.json")
SCREEN = Path("configs/lc009e_launch.json")
REPORT = Path("reports/LC-009E")
FREEZE = REPORT/"freeze_manifest.json"
ARM = "S4-shift-768-LN-HQR-QP-LCU"
CASE = f"42/{ARM}"
PRS = Path("reports/LC-009B/training_results")


def prs_record(name):
    item = read_json(PRS/"index.json")["files"][name]
    path = PRS/name
    require_file(path,item["sha256"],item["bytes"])
    return path


def authorize(owner, plan, digest, revision, tree, freeze_digest):
    bind_authorization(owner,plan,digest,revision,tree,freeze_digest,label="QP-LCU")
    pr = owner["technical_review"].split("#",1)[0].rsplit("/",1)[1]
    if not pr.isdigit() or int(pr) <= 64:
        raise ValueError("parent review cannot authorize the QP-LCU attempt")


def crop_audit(train, spacing, scenes, config, manifest_dir, exposure):
    maximum, pairs, sums = 0, [], []
    examples = dict(outside=0,overflow=0,partial=0)
    points = [np.asarray(r.points,dtype=float).reshape(-1,2) for r in train]
    for entry in exposure:
        epoch = entry["epoch"]
        ds = TrainingCrops(train,manifest_dir,config,epoch,spacings=spacing,qp_scenes=scenes)
        sampler = DataLoader(range(len(ds)),batch_size=2,shuffle=True,
                             generator=torch.Generator().manual_seed(config["seed"]+epoch))
        positive, overflow = 0, 0
        for batch in sampler:
            assigned = []
            for i in batch.tolist():
                rec = train[i]
                left,top = ds.origin(rec,points[i])
                cropped, indices = crop_points(points[i],left,top,ds.size,return_indices=True)
                width,height = min(ds.size,rec.image_width-left),min(ds.size,rec.image_height-top)
                if not np.array_equal(cropped,points[i][indices]-[left,top]) or (cropped >= [width,height]).any():
                    raise ValueError("crop translation or valid extent differs from original GT")
                cells = (cropped//4).astype(int)
                occupied = np.bincount(cells[:,1]*((width+3)//4)+cells[:,0])
                lost = int(np.maximum(occupied-2,0).sum())
                assigned.append(len(indices)-lost)
                overflow += lost
                examples["outside"] += len(points[i])-len(indices)
                examples["overflow"] += lost
                examples["partial"] += int(width < ds.size or height < ds.size)
            pairs.append(tuple(assigned))
            maximum = max(maximum,sum(assigned))
            positive += sum(assigned)
        if (positive,overflow) != (entry["positive_slots"],entry["overflow_gt"]):
            raise ValueError(f"QP-LCU metadata exposure differs at E{epoch}")
        sums.append(positive)
    largest = max(pairs,key=sum)
    typical = sorted(pairs,key=sum)[len(pairs)//2]
    return dict(epochs=len(exposure), crops=len(pairs)*2, batches=len(pairs), positive_slot_total=sum(sums),
                maximum_batch_anchors=maximum, max_enumerated_slots=maximum*len(NEIGHBORS),
                typical_batch=typical, maximum_batch=largest, populations=examples,
                geometric_transform="native integer translation; no resize or flip in this recipe")


def qp_profile(anchors, incidence_width, *, repetitions=9):
    size = 768
    points = [[[x+.5,y+.5] for y in range(13,750,12) for x in range(13,750,12)][:n] for n in anchors]
    records = [Record(str(i),"synthetic","train","unused",size,size,pts) for i,pts in enumerate(points)]
    spacing = [np.full(len(pts),10.) for pts in points]
    scenes = build_scenes(records,spacing)
    targets = []
    for pts,sp,scene in zip(points,spacing,scenes,strict=True):
        ids = np.arange(len(pts))
        target = point_targets(pts,size,size,spacings=sp,original_ids=ids,anchor_capacity=len(scene.heads))
        target.update(crop_metadata(scene,ids,(0,0),(size,size),target))
        # Force the measured real-index width even when synthetic incidence is sparse.
        extra = max(0,incidence_width-scene.bins.shape[1])
        target["qp_bins"] = torch.nn.functional.pad(scene.bins,(0,extra),value=-1)
        targets.append(target)
    batch = default_collate(targets)
    offsets = torch.where(batch["labels"][:,:,None].bool(),batch["offsets"],torch.full_like(batch["offsets"],.25))
    z = torch.where(batch["labels"].bool(),torch.ones_like(batch["labels"]),torch.full_like(batch["labels"],-.1))
    z.requires_grad_()
    elapsed, packing = [], []
    for _ in range(repetitions):
        start = perf_counter()
        fixture = default_collate(targets)
        packing.append(perf_counter()-start)
        start = perf_counter()
        stats = {}
        loss = qp_loss(dict(logits=z,offsets=offsets),fixture,stats)
        torch.autograd.grad(loss,z)
        elapsed.append(perf_counter()-start)
    if stats["qp_selected"] <= 0:
        raise ValueError("generated QP-LCU resource fixture did not exercise the selected gradient")
    return dict(anchors=anchors, forward_backward_median_seconds=median(elapsed[1:]),
                forward_backward_max_seconds=max(elapsed[1:]), batch_pack_median_seconds=median(packing[1:]),
                selected=int(stats["qp_selected"]), bin_columns=int(batch["qp_bins"].shape[-1]))


def resource_plan(scenes, geometry, timing, budget):
    prototype = scenes[0]
    transfer_per_crop = (prototype.heads.numel()*8 + prototype.bins.numel()*2
                         + len(prototype.heads)*9 + 40)
    transfer = 2*transfer_per_crop
    bandwidth = 8e9
    hqr = read_json(hqr_record("evidence.json"))["execution"]["charged_seconds"]
    reserve = math.ceil(hqr*1.25)
    maximum = timing["maximum"]
    shift = maximum["forward_backward_median_seconds"]+maximum["batch_pack_median_seconds"]+transfer/bandwidth
    seconds = math.ceil(reserve+7200*shift)
    projected = dict(bin_width=BIN,index_max_bins=len(prototype.bins),index_max_bin_gt=prototype.bins.shape[1],
                     maximum_batch_anchors=geometry["maximum_batch_anchors"],query_chunk=QUERY_ROWS,
                     fp64_query_payload_bound_bytes=min(geometry["max_enumerated_slots"],QUERY_ROWS)*prototype.bins.shape[1]*96,
                     extra_transfer_bytes_per_batch=transfer, transfer_bandwidth_assumption=bandwidth,
                     synthetic_cpu=timing, hqr_charged_seconds=hqr,hqr_with_25_percent_reserve_seconds=reserve,
                     projected_seconds=seconds,budget_seconds=budget,within_budget=seconds<budget)
    return projected


def preflight(manifest, plan, *, benchmark=False):
    require_file(CONFIG,plan["recipe_file_sha256"])
    candidate = read_config(CONFIG)
    if candidate != read_config(HQR_CONFIG)|{"qp_lcu":True} or json_digest(candidate) != plan["recipe_sha256"]:
        raise ValueError("QP-LCU recipe differs from HQR plus its only training flag")
    prs_plan = read_json(PRS_SCREEN)
    parent = prs_preflight(manifest,prs_plan)
    if any(plan["references"].get(name) != reference for name,reference in prs_plan["references"].items()):
        raise ValueError("QP-LCU changed a historical comparison")
    assert_paired_exposure(parent["exposure"],read_csv(prs_record("training.csv")))
    if (parent["data"]["manifest_sha256"],parent["data"]["cached_resnet18_sha256"],
            parent["original_training_spacing_sha256"]) != (plan["manifest_sha256"],plan["weight_sha256"],plan["spacing_sha256"]):
        raise ValueError("QP-LCU cache or spacing hashes differ")
    seed_all(42)
    model = make_model(candidate,initialize=True)
    actual=initialization(model)
    if (actual != parent["initialization"]["hqr_initialization"] or actual["initial_sha256"] != plan["initial_sha256"]
            or len(model.state_dict()) != 95 or actual["parameters"] != 1599706):
        raise ValueError("QP-LCU differs from HQR initialization/state/RNG")
    train = read_manifest(manifest,splits=("train",))
    spacing = training_spacings(train)
    if sum(map(len,spacing)) != 44856:
        raise ValueError("QP-LCU must retain all original training spacing values")
    scenes = build_scenes(train,spacing)
    geometry = crop_audit(train,spacing,scenes,candidate,manifest.parent,parent["exposure"])
    if benchmark:
        timing = {key:qp_profile(geometry[f"{key}_batch"],scenes[0].bins.shape[1]) for key in ("typical","maximum")}
    else:
        timing = read_json(REPORT/"initialization_audit.json")["resources"]["synthetic_cpu"]
    resources = resource_plan(scenes,geometry,timing,plan["limits_if_approved"]["gpu_seconds"])
    refs = parent["historical_candidates"]|reference_status({"references":{"HQR-PRS":plan["references"]["HQR-PRS"]}},
                                                          parent["data"]["ordered_val_ids"])
    blocked = not resources["within_budget"] or any(ref["status"]!="verified" for ref in refs.values())
    result = parent|dict(status="BLOCKED" if blocked else "cpu_verified",plan_sha256=file_sha(SCREEN),
             planned_starts={CASE:actual|{"config_sha256":plan["recipe_sha256"]}},
             data=parent["data"]|{"matched_historical_arms":9},metadata=geometry,resources=resources,
             historical_candidates=refs)
    if blocked and not benchmark:
        raise ValueError("QP-LCU frozen resource or historical input preflight blocked")
    return result


def deadline(signum, frame):
    raise TimeoutError("LC-009E external wall-clock limit reached")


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
    with launch_lock("qp-lcu"):
        execute(args.manifest,args.output,plan,revision,tree,owner,screen=SCREEN,preflight_check=preflight,
                recipe_path=CONFIG,case_label=CASE,attempt_name="lc009e-seed42.attempt.json",
                ledger_name=LEDGER,capture="capture_hqr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
