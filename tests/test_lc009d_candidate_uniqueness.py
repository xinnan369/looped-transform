import numpy as np
import pytest

from loopcrowd.metrics import point_spacing
from scripts.lc009d_candidate_uniqueness import (
    FROZEN, POOLS, duplicate_taxonomy, oracle_decision, oracle_image, oracle_mask, pool_view,
    retention_row, stage_view,
)
from scripts.lc009c_input_audit import bind_index, fingerprint
from scripts.archive_lc008d import draw_indices
from scripts.lc008a2_metrics import bootstrap_ap, pooled


def make_stage(points, rows, ids, owned, *, outside=(), stage="final"):
    bound = np.array([[0,0,512,512],[0,0,512,512]])
    ownership = np.array([[0,0,256,512],[256,0,512,512]])
    data = {"tile_bounds":bound,"ownership_bounds":ownership,f"{stage}_xy_score":np.array(rows,dtype=float).reshape(-1,3),
            f"{stage}_ids":np.array(ids,dtype=int).reshape(-1,4),f"{stage}_owned":np.array(owned,dtype=bool),
            f"{stage}_out_of_frame_ids":np.array(outside,dtype=int).reshape(-1,4)}
    return stage_view(points,data,stage,point_spacing(points))


def test_exact_same_cell_adjacent_farther_cross_and_fixed_mask():
    points = np.array([[20.,20.]])
    stage = make_stage(points,[[20,20,.9],[20.25,20,.7],[20.15,20,.6],[20.1,20,.8],[20.1,20,.55]],
                       [[0,5,5,0],[0,5,6,0],[0,5,8,0],[0,5,5,1],[1,5,5,0]], [True,True,True,True,False])
    views = {p:pool_view(points,stage,p) for p in POOLS}
    category,eligible,unmatched,_ = classified = duplicate_taxonomy(views["raw"],9,len(points))
    assert category.tolist() == [-1,2,3,1,4]
    assert eligible.tolist() == [0,1,1,1,1] and not unmatched.any()
    mask = oracle_mask(classified)
    assert mask.tolist() == [False,True,False,True,False]
    outcome, filtered = oracle_image(points,point_spacing(points),stage,views,mask,{})
    assert all(row["removed"] == 2 for row in outcome)
    assert outcome[9]["removed_original_tp"] == 0
    assert len(filtered["raw"]["array"]) == 3
    np.testing.assert_array_equal(stage["array"][~mask],filtered["raw"]["array"])


def test_multiple_eligible_gt_ambiguity_and_stable_ties():
    points = np.array([[20.,20.],[22.,20.],[70.,20.]])
    src = make_stage(points,[[20,20,.9],[22,20,.9],[70,20,.9],[21,20,.9]],
                     [[0,5,5,0],[0,5,6,0],[0,5,10,0],[0,5,5,1]],[True]*4)
    view = pool_view(points,src,"raw")
    assert view["metric"].assignments[-1].tolist() == [0,1,2,-1]
    taxonomy = duplicate_taxonomy(view,9,len(points))
    assert taxonomy[1][-1] == 2 and not oracle_mask(taxonomy).any()
    assert taxonomy[0][-1] == 1


def test_retention_cutoff_censoring_and_reassignment():
    points = np.array([[20.,20.],[40.,20.],[60.,20.],[80.,20.]])
    ids = [[0,5,col,0] for col in (5,10,15,20)]
    before = make_stage(points,[[20,20,.9],[40,20,.8],[60,20,.7],[200,20,.6]],ids,[True]*4,stage="stage3")
    after = make_stage(points,[[20,20,.30],[80,20,.8],[60,20,.6]],[ids[0],ids[1],ids[3]],[True]*3)
    stages = {"stage3":before,"final":after}
    raw = {s:pool_view(points,v,"raw") for s,v in stages.items()}
    owned = {s:pool_view(points,v,"owned") for s,v in stages.items()}
    r = retention_row(points,point_spacing(points),stages,owned,9,"owned",raw)
    assert (r["gt_lost"],r["gt_retained"],r["gt_recovered"]) == (2,1,1)
    assert r["lost_reason_cutoff"] == 1 and r["lost_reason_outside_delta"] == 1
    assert r["retained_reason_raw_floor_censored"] == 1
    assert r["retained_different_gt_winner_id"] == 1
    assert r["lost_score_pairs"] == 2 and r["lost_coverage_loss"] == 2


def test_ownership_change_and_greedy_switch_are_separate():
    points = np.array([[255.,20.],[257.,20.],[300.,20.]])
    ids = [[0,5,col,0] for col in (5,10,15)]
    before = make_stage(points,[[255,20,.9],[255.5,20,.8],[400,20,.60]],ids,[True,True,False],stage="stage3")
    after = make_stage(points,[[257,20,.9],[255.5,20,.8],[400,20,.60]],ids,[False,True,False])
    stages = {"stage3":before,"final":after}
    raw = {s:pool_view(points,v,"raw") for s,v in stages.items()}
    owned = {s:pool_view(points,v,"owned") for s,v in stages.items()}
    own = retention_row(points,point_spacing(points),stages,owned,9,"owned",raw)
    assert own["retained_same_id_ownership_loss"] == 1
    r = retention_row(points,point_spacing(points),stages,raw,9,"raw",raw)
    assert r["retained_reason_switched_gt"] == 2


def test_empty_oracle_parity_and_paired_bootstrap_reproduce():
    points = np.array([[20.,20.]])
    stage = make_stage(points,[],[],[])
    views = {p:pool_view(points,stage,p) for p in POOLS}
    mask = oracle_mask(duplicate_taxonomy(views["raw"],9,len(points)))
    _, new = oracle_image(points,point_spacing(points),stage,views,mask,{})
    r = new["raw"]["metric"].ranked
    counts = draw_indices(2)
    values = bootstrap_ap([r,r],counts)
    np.testing.assert_array_equal(values,bootstrap_ap([r,r],counts))
    np.testing.assert_array_equal(values[0],pooled([views["raw"]["metric"].ranked]*2))


def test_decision_strict_and_inclusive_boundaries():
    totals = {k:FROZEN[k] for k in ("mae","rmse","fp","fn")}
    at = oracle_decision(FROZEN["nap"],0.,totals,{"fn":FROZEN["high_fn"]})
    assert at["checks"] == dict(nap=False,paired_lower=False,mae=True,rmse=True,fp=False,fn=True,high_fn=True)
    yes = oracle_decision(np.nextafter(FROZEN["nap"],1.),.01,totals|{"fp":1803},{"fn":712})
    assert all(yes["checks"].values()) and yes["next_execution"] == "STOP"


def test_corrupt_index_is_blocked(tmp_path):
    published,native = tmp_path/"published",tmp_path/"native"
    published.write_bytes(b"sealed index")
    native.write_bytes(b"corrupted")
    sha = fingerprint(published)["sha256"]
    assert bind_index(published,native,sha)["reasons"] == ["NATIVE_SHA256_MISMATCH"]
