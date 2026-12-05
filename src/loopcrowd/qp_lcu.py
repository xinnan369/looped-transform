"""Training-only quality-protected suppression of unassigned adjacent slots."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import NAP_THRESHOLDS


WEIGHT = .02
BIN = 16
QUERY_ROWS = 2048
NEIGHBORS = tuple((slot,dy,dx) for slot in range(2) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy)
REASONS = ("invalid", "assigned", "outside_frame", "anchor_cutoff", "no_gt", "ambiguous", "other_gt",
           "distance_tie", "negative_better", "eligible")
QP_FIELDS = (
    "qp_loss", "qp_total_final_loss", "qp_enumerated", *(f"qp_{key}" for key in REASONS),
    "qp_overflow_feasible", "qp_outside_gt_feasible", "qp_selected", "qp_unique_gt", "qp_inactive_crops",
    *(f"qp_{side}_{key}" for side in ("anchor","negative")
      for key in ("p", "distance", *(f"tier_{i}" for i in range(11)), *(f"score_bin_{i}" for i in range(5)))),
)


@dataclass(frozen=True)
class Scene:
    heads: torch.Tensor
    bins: torch.Tensor
    columns: int
    count: int


@dataclass(frozen=True)
class CropScene:
    heads: torch.Tensor
    low: np.ndarray
    high: np.ndarray

    def bins_for(self, origin, size):
        first = np.asarray(origin) // BIN
        last = (np.asarray(origin) + size - 1) // BIN
        columns, rows = last - first + 1
        low, high = np.maximum(self.low, first) - first, np.minimum(self.high, last) - first
        selected = np.flatnonzero((low <= high).all(axis=1))
        incidence = [[] for _ in range(columns * rows)]
        for i in selected.tolist():
            (x0, y0), (x1, y1) = low[i], high[i]
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    incidence[y * columns + x].append(i)
        table = np.full((len(incidence), max(1, max(map(len, incidence)))), -1, dtype=np.int32)
        for i, ids in enumerate(incidence):
            table[i, :len(ids)] = ids
        return torch.from_numpy(table), torch.tensor(columns), torch.from_numpy(first)


def build_scenes(records, spacings, *, crop_bins=False):
    """Index full-image disks by conservative square bounds over image-space bins."""
    raw = []
    for record, spacing in zip(records, spacings, strict=True):
        points = np.asarray(record.points,dtype=np.float64).reshape(-1,2)
        width,height = record.image_width,record.image_height
        if (record.split != "train" or len(spacing) != len(points) or not np.isfinite(points).all()
                or not np.isfinite(spacing).all() or np.any(spacing <= 0)
                or np.any(points < 0) or np.any(points >= [width,height])):
            raise ValueError("QP-LCU requires complete cleaned original training GT with positive spacing")
        columns,rows = (width+BIN-1)//BIN,(height+BIN-1)//BIN
        radius = .5*spacing[:,None]
        lo = np.maximum(np.floor(np.nextafter(points-radius,-np.inf)/BIN).astype(int),0)
        hi = np.minimum(np.floor(np.nextafter(points+radius,np.inf)/BIN).astype(int),[columns-1,rows-1])
        heads = np.column_stack((points, spacing))
        if crop_bins:
            if not len(heads):
                heads = np.array([[0., 0., 1.]])
            raw.append(CropScene(torch.from_numpy(heads), lo, hi))
            continue
        incidence = [[] for _ in range(columns*rows)]
        for i, ((x0,y0),(x1,y1)) in enumerate(zip(lo,hi,strict=True)):
            for y in range(y0,y1+1):
                for x in range(x0,x1+1):
                    incidence[y*columns+x].append(i)
        raw.append((heads,columns,incidence))
    if crop_bins:
        return tuple(raw)
    capacity = max(1,max(len(x[0]) for x in raw))
    max_bins = max(len(x[2]) for x in raw)
    overlap = max(1,max(len(ids) for _,_,bins in raw for ids in bins))
    if capacity > np.iinfo(np.int16).max:
        raise ValueError("QP-LCU full-scene GT exceeds index representation")
    result = []
    for heads,columns,incidence in raw:
        expanded = np.zeros((capacity,3),dtype=np.float64)
        expanded[:len(heads)] = heads
        expanded[len(heads):,2] = 1.
        table = np.full((max_bins,overlap),-1,dtype=np.int16)
        for i,ids in enumerate(incidence):
            table[i,:len(ids)] = ids
        result.append(Scene(torch.from_numpy(expanded),torch.from_numpy(table),columns,len(heads)))
    return tuple(result)


def crop_metadata(scene, crop_ids, origin, size, target):
    """Use the same assigned identities as binary targets and keep all other GT."""
    anchors = target["qp_anchor_ids"]
    kinds = torch.zeros(len(scene.heads),dtype=torch.int8)
    kinds[crop_ids] = 1
    kinds[anchors[anchors >= 0].long()] = 2
    if isinstance(scene, CropScene):
        table, columns, start = scene.bins_for(origin, size)
        geometry = {"qp_bins": table, "qp_columns": columns, "qp_bin_origin": start}
    else:
        geometry = {"qp_bins": scene.bins, "qp_columns": torch.tensor(scene.columns)}
    return dict(qp_heads=scene.heads, qp_kind=kinds, qp_origin=torch.tensor(origin), qp_size=torch.tensor(size)) | geometry


def decode(offsets,batch,slot,row,col):
    offset = offsets.detach()[batch,slot,:,row,col].float()
    return ((offset + torch.stack((col,row),dim=-1))*4).double()


def distance(points, head):
    return (points-head[:,:2]).square().sum(-1).sqrt()/head[:,2]


def full_image_hits(xy,crops,target):
    """Query every conservatively indexed GT, then evaluate the strict FP64 predicate."""
    count, unique, overflow, outside = [], [], [], []
    for first in range(0,len(xy),QUERY_ROWS):
        local = xy[first:first+QUERY_ROWS]
        b = crops[first:first+QUERY_ROWS]
        origin = target["qp_origin"][b]
        bins = torch.floor((local+origin)/BIN).long()
        if "qp_bin_origin" in target:
            bins -= target["qp_bin_origin"][b]
        ids = target["qp_bins"][b,bins[:,1]*target["qp_columns"][b]+bins[:,0]].long()
        heads = target["qp_heads"][b[:,None],ids.clamp_min(0)]
        relative = heads[:,:,:2]-origin[:,None]
        d = (local[:,None]-relative).square().sum(-1).sqrt()/heads[:,:,2]
        eligible = (ids >= 0) & (d < .50)
        kind = target["qp_kind"][b[:,None],ids.clamp_min(0)]
        count.append(eligible.sum(1))
        unique.append(torch.where(eligible,ids,-1).amax(1))
        overflow.append((eligible & (kind == 1)).any(1))
        outside.append((eligible & (kind == 0)).any(1))
    if not count:
        return crops, crops, crops.bool(), crops.bool()
    return tuple(torch.cat(chunks) for chunks in (count,unique,overflow,outside))


def choose(logits, eligible):
    return torch.where(eligible,logits,-torch.inf).argmax(1), eligible.any(1)


@torch.no_grad()
def selection(final, target):
    labels = target["labels"]
    batch_size,slots,rows,cols = labels.shape
    b,a = (target["qp_anchor_ids"] >= 0).nonzero(as_tuple=True)
    idx = target["qp_anchor_slots"][b,a].long()
    head_id = target["qp_anchor_ids"][b,a].long()
    slot, row, col = idx//(rows*cols), (idx//cols)%rows, idx%cols
    z = final["logits"].detach().float().flatten(1)
    anchor = decode(final["offsets"],b,slot,row,col)
    gt = target["qp_heads"][b,head_id].clone()
    gt[:,:2] -= target["qp_origin"][b]
    d_anchor = distance(anchor,gt)
    neighbors = idx.new_tensor(NEIGHBORS)
    ny,nx = row[:,None]+neighbors[:,1],col[:,None]+neighbors[:,2]
    bounds = (ny >= 0) & (ny < rows) & (nx >= 0) & (nx < cols)
    ny,nx = ny.clamp(0,rows-1),nx.clamp(0,cols-1)
    ns = neighbors[:,0].expand_as(ny)
    candidate = (ns*rows+ny)*cols+nx
    crop = b[:,None].expand_as(candidate)
    xy = decode(final["offsets"],crop,ns,ny,nx)
    size = target["qp_size"][b]
    p = z[b,idx].sigmoid()
    in_frame = ((anchor >= 0) & (anchor < size)).all(1)[:,None] & ((xy >= 0) & (xy < size[:,None])).all(2)
    valid = target["valid"][crop,0,ny,nx] & bounds
    assigned = labels[crop,ns,ny,nx].bool()
    # Keep adjacent slots unassigned and in-frame independently of HQR.
    checks = [~valid,assigned,~in_frame,(p <= .30)[:,None].expand_as(valid)]
    active = ~torch.stack(checks).any(0)
    edge = active.nonzero(as_tuple=True)
    hit, id_found, overflow, outside = full_image_hits(xy[edge],crop[edge],target)
    anchor_hit = head_id[edge[0]]
    d_j = distance(xy[edge],gt[edge[0]])
    d_i = d_anchor[edge[0]]
    dq = (hit == 1) & (id_found == anchor_hit) & (d_i < d_j) & (d_j < .50)
    remaining = [hit == 0,hit > 1,(hit == 1) & (id_found != anchor_hit), d_i == d_j, d_i > d_j, dq]
    eligible = torch.zeros_like(active)
    eligible[edge] = dq
    # The exact query and anchor distance use the same FP64 strict geometry.
    ordered = torch.ones_like(active)
    reason_counts = {}
    for name,mask in zip(REASONS[:4],checks,strict=True):
        reason_counts[f"qp_{name}"] = (ordered & mask).sum().float()
        ordered &= ~mask
    unclassified = torch.ones_like(dq)
    for name,mask in zip(REASONS[4:],remaining,strict=True):
        reason_counts[f"qp_{name}"] = (unclassified & mask).sum().float()
        unclassified &= ~mask
    torch._assert_async(~unclassified.any(),"QP-LCU full-image query and distance disagree")
    highest, selected = choose(z[crop,candidate],eligible)
    negatives = candidate.gather(1,highest[:,None]).flatten()
    flattened = b*(slots*rows*cols)+negatives
    identifiers = torch.where(selected,flattened,-1).sort().values
    torch._assert_async(~((identifiers[1:] == identifiers[:-1]) & (identifiers[1:] >= 0)).any(),
                        "QP-LCU selected a negative twice")
    d_negative = distance(decode(final["offsets"],b,negatives//(rows*cols),(negatives//cols)%rows,negatives%cols),gt)
    deltas = d_anchor.new_tensor(NAP_THRESHOLDS)
    torch._assert_async(~(selected[:,None] & (d_negative[:,None] < deltas) & ~(d_anchor[:,None] < deltas)).any(),
                        "QP-LCU specificity violates strict quality dominance")
    return (b,idx,negatives,selected,d_anchor,d_negative,
            reason_counts|dict(qp_enumerated=z.new_tensor(candidate.numel()),qp_overflow_feasible=overflow.sum().float(),
                               qp_outside_gt_feasible=outside.sum().float()))


def qp_loss(final, target, diagnostics=None):
    b,anchor,negative,selected,d_i,d_j,stats = selection(final,target)
    z = final["logits"].float().flatten(1)
    i,j = z[b,anchor].detach(),z[b,negative]
    margin = torch.where(selected,j-i,0.)
    penalty = F.softplus(margin)*selected
    masks = (torch.arange(len(z),device=z.device)[:,None] == b) & selected
    counts = masks.sum(1)
    loss = ((penalty*masks).sum(1)/counts.clamp_min(1)).mean()
    if diagnostics is not None:
        with torch.no_grad():
            n = selected.sum()
            diagnostics.update(qp_loss=loss.detach(),qp_selected=n.float(),qp_unique_gt=n.float(),
                               qp_inactive_crops=(counts == 0).float().mean(),**stats)
            for side,logits,d in (("anchor",i,d_i),("negative",j.detach(),d_j)):
                p = logits.sigmoid()
                tiers = 10-torch.bucketize(d,d.new_tensor(NAP_THRESHOLDS),right=True)
                bins = torch.bucketize(p,p.new_tensor((.05,.30,.50,.75)),right=False)
                diagnostics[f"qp_{side}_p"] = torch.where(selected,p,0.).sum()/n.clamp_min(1)
                diagnostics[f"qp_{side}_distance"] = (torch.where(selected,d,0.).sum()/n.clamp_min(1)).float()
                for label,values,width in (("tier",tiers,11),("score_bin",bins,5)):
                    histogram = ((values[:,None] == torch.arange(width,device=z.device)) & selected[:,None]).sum(0)
                    diagnostics.update({f"qp_{side}_{label}_{k}":v.float() for k,v in enumerate(histogram.unbind())})
    return loss
