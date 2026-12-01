"""Training-only final-positive floors from geometric retention and recovery."""

import math

import torch

from .metrics import NAP_THRESHOLDS
from .qp_lcu import decode, distance, full_image_hits


WEIGHT = .02
CUTOFF = .30
RECOVERY_FLOOR = math.log(CUTOFF/(1-CUTOFF))
CASES = ("retention","recovery")
REASONS = ("nonfinite","final_frame","final_distance","final_no_gt","final_ambiguous","final_other_gt",
           "stage3_frame","stage3_distance","stage3_not_unique","tier_regression","weak_no_improvement",
           *CASES)
CASE_METRICS = (
    "violating","floor_z","floor_p","final_z","final_p","final_minus_teacher_z","final_minus_teacher_p",
    *(f"{stage}_tier_{tier}" for stage in ("stage3","final") for tier in range(11)),
)
QPR_FIELDS = (
    "qpr_loss","qpr_total_final_loss","qpr_anchors","qpr_inactive_crops","qpr_weak","qpr_stage3_in_frame",
    "qpr_stage3_geometry_valid","qpr_stage3_confident","qpr_stage3_confident_usable",
    *(f"qpr_{reason}" for reason in REASONS),
    *(f"qpr_{case}_{metric}" for case in CASES for metric in CASE_METRICS),
)


def in_frame(xy,size):
    return ((xy >= 0) & (xy < size)).all(1)


def query(xy,batch,mask,target):
    hits = torch.zeros_like(batch)
    found = torch.full_like(batch,-1)
    rows, = mask.nonzero(as_tuple=True)
    count,identity,_,_ = full_image_hits(xy[rows],batch[rows],target)
    hits[rows],found[rows] = count,identity
    return hits,found


@torch.no_grad()
def selection(stage3,final,target):
    _,_,rows,cols = target["labels"].shape
    batch,anchor = (target["qp_anchor_ids"] >= 0).nonzero(as_tuple=True)
    idx = target["qp_anchor_slots"][batch,anchor].long()
    ids = target["qp_anchor_ids"][batch,anchor].long()
    slot,row,col = idx//(rows*cols), (idx//cols)%rows, idx%cols
    x3 = decode(stage3["offsets"],batch,slot,row,col)
    x4 = decode(final["offsets"],batch,slot,row,col)
    gt = target["qp_heads"][batch,ids].clone()
    gt[:,:2] -= target["qp_origin"][batch]
    size = target["qp_size"][batch]
    d3,d4 = distance(x3,gt),distance(x4,gt)
    deltas = d3.new_tensor(NAP_THRESHOLDS)
    q3,q4 = ((d[:,None] < deltas).sum(1) for d in (d3,d4))
    z3 = stage3["logits"].detach().float().flatten(1)[batch,idx]
    z4 = final["logits"].detach().float().flatten(1)[batch,idx]
    finite = torch.isfinite(z3) & torch.isfinite(z4) & torch.isfinite(d3) & torch.isfinite(d4)
    frame3,frame4 = in_frame(x3,size),in_frame(x4,size)
    valid3 = frame3 & (d3 < .50)
    confident = z3.sigmoid() > CUTOFF
    final_check = finite & frame4 & (d4 < .50)
    hits4,found4 = query(x4,batch,final_check,target)
    good4 = final_check & (hits4 == 1) & (found4 == ids)
    check3 = finite & confident & valid3
    hits3,found3 = query(x3,batch,check3,target)
    usable = check3 & (hits3 == 1) & (found3 == ids)
    retention = good4 & usable & (q4 >= q3)
    recovery = good4 & frame3 & ~confident & (d4 < d3) & (q4 > q3)
    floor = torch.where(retention,z3,RECOVERY_FLOOR)
    return dict(batch=batch,idx=idx,z3=z3,q3=q3,q4=q4,retention=retention,recovery=recovery,floor=floor,
                finite=finite,frame3=frame3,frame4=frame4,inside4=d4 < .50,valid3=valid3,confident=confident,
                hits4=hits4,found4=found4,ids=ids,usable=usable,good4=good4,regressed=q4 < q3)


@torch.no_grad()
def record(selected,z,counts,diagnostics,loss):
    finite,frame3,frame4,inside4,valid3,confident,hits4,found4,ids,usable,regressed = (
        selected[key] for key in ("finite","frame3","frame4","inside4","valid3","confident","hits4","found4","ids","usable","regressed"))
    ret,rec = (selected[key] for key in CASES)
    diagnostics.update(qpr_loss=loss.detach(),qpr_anchors=z.new_tensor(len(z)),
                       qpr_inactive_crops=(counts==0).float().mean(),qpr_weak=(finite & ~confident).sum().float(),
                       qpr_stage3_in_frame=(finite & frame3).sum().float(),
                       qpr_stage3_geometry_valid=(finite & valid3).sum().float(),
                       qpr_stage3_confident=(finite & confident).sum().float(),
                       qpr_stage3_confident_usable=usable.sum().float())
    reasons = (~finite,~frame4,~inside4,hits4==0,hits4>1,found4!=ids,~frame3,
               confident & ~valid3,confident & ~usable,confident & regressed,~confident & ~rec,ret,rec)
    pending = torch.ones_like(finite)
    for key,mask in zip(REASONS,reasons,strict=True):
        diagnostics[f"qpr_{key}"] = (pending & mask).sum().float()
        pending &= ~mask
    torch._assert_async(~pending.any(),"QPR reason partition is incomplete")
    floor,teacher = selected["floor"],selected["z3"]
    for label,mask in zip(CASES,(ret,rec),strict=True):
        n = mask.sum().clamp_min(1)
        diagnostics[f"qpr_{label}_violating"] = (mask & (z < floor)).sum().float()
        values = dict(floor_z=floor,floor_p=floor.sigmoid(),final_z=z,final_p=z.sigmoid(),
                      final_minus_teacher_z=z-teacher,final_minus_teacher_p=z.sigmoid()-teacher.sigmoid())
        for metric,value in values.items():
            diagnostics[f"qpr_{label}_{metric}"] = torch.where(mask,value,0.).sum()/n
        for stage,q in (("stage3",selected["q3"]),("final",selected["q4"])):
            hist = ((q[:,None] == torch.arange(11,device=z.device)) & mask[:,None]).sum(0)
            diagnostics.update({f"qpr_{label}_{stage}_tier_{i}":count.float() for i,count in enumerate(hist.unbind())})


def qpr_loss(stage3,final,target,diagnostics=None):
    chosen = selection(stage3,final,target)
    batch = chosen["batch"]
    z = final["logits"].float().flatten(1)[batch,chosen["idx"]]
    eligible = chosen["retention"] | chosen["recovery"]
    gap = torch.where(eligible,chosen["floor"]-z,0.).clamp_min(0.)
    masks = (torch.arange(len(final["logits"]),device=z.device)[:,None]==batch) & eligible
    counts = masks.sum(1)
    loss = (.5*(gap.square()*masks).sum(1)/counts.clamp_min(1)).mean()
    if diagnostics is not None:
        record(chosen,z.detach(),counts,diagnostics,loss)
    return loss
