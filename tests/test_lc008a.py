import numpy as np
import pytest

from loopcrowd.experiment import file_sha
from loopcrowd.inference import TilePredictions
from scripts.archive_lc008a import (
    analyze_case, attribute, bootstrap, cell_capacity, feasible_matches, image_inputs, pool_stats, transitions,
)
from loopcrowd.metrics import count_metrics
from scripts.run_lc007d import read_json
from scripts.run_lc008a import SCREEN, STAGES, require_image_parity, require_owner, save_image


def fixture():
    xy_score = np.array([[2, 2, .8], [2, 2, .8], [10, 2, .30], [6, 7, .50], [2, 2, .31]])
    ids = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 2, 0], [1, 1, 1, 0], [0, 0, 0, 1]])
    owned = np.array([True, False, True, True, True])
    boxes = np.array([[0, 0, 8, 8], [0, 0, 12, 8]])
    ownership = np.array([[0, 0, 5, 8], [5, 0, 12, 8]])
    points = np.array([[2, 2], [10, 2]])
    return points, xy_score, ids, owned, boxes, ownership


def test_pools_keep_matcher_order_and_strict_boundary():
    raw, owned = (attribute(*fixture(), pool) for pool in ("raw", "owned"))
    np.testing.assert_array_equal(raw["ranked"], [0, 1, 3, 4, 2])
    np.testing.assert_array_equal(owned["ranked"], [0, 3, 4])
    np.testing.assert_array_equal(raw["gt_ids"][-1], [0, -1, -1, -1, 1])
    assert sum(n for (_, kind, _, _), n in raw["composition"].items() if kind == "duplicate_cross_tile") == 1
    assert sum(n for (_, kind, _, _), n in raw["composition"].items() if kind == "duplicate_same_tile") == 1
    assert sum(n for (_, kind, _, _), n in raw["composition"].items() if kind == "background") == 1
    assert (0, "tp", True, False) in raw["composition"]
    summary, pr = pool_stats([raw])
    assert len(summary["ap_by_delta"]) == pr["precision"].shape[0] == 10
    assert summary["oracle_recall_and_ideal_ap_upper_bound_delta_50"] == 1
    assert (pr["recall"][:, -1] == 1).all()


def test_eligible_graph_competition_and_cell_capacity():
    assert feasible_matches(2, 2, np.array([0, 0, 1]), np.array([0, 1, 0])) == 2
    assert feasible_matches(2, 2, np.array([0, 1]), np.array([0, 0])) == 1
    boxes = np.array([[0, 0, 8, 8], [0, 0, 8, 8]])
    ownership = np.array([[0, 0, 4, 8], [4, 0, 8, 8]])
    points = np.array([[0, 1], [1, 2], [2, 3]])
    capacity = cell_capacity(points, boxes, ownership)
    assert capacity["owned"]["overflow_or_uncovered"] == 1
    assert capacity["visible"]["half_open_slot_capacity"] == 3
    assert capacity["visible"]["strict_interior_capacity"] == 2
    assert cell_capacity(np.empty((0, 2)), boxes, ownership)["owned"]["half_open_slot_capacity"] == 0


def test_transitions_distinguish_pool_and_geometric_events():
    args = fixture()
    before = attribute(*args, "owned")
    after_candidates = args[1].copy()
    after_candidates[0, 2] = .07
    after_candidates[2, 2] = .7
    after = attribute(args[0], after_candidates, *args[2:], "owned")
    inside = {tuple(row) for row in args[2]}
    missing = (2, 0, 1, 0)
    delta = transitions(before, after, inside, inside | {missing}, {missing}, set())
    assert delta["gt_switched_id"] == [0]
    assert delta["gt_recovered"] == [1]
    assert delta["pool_entries_from_existing_raw"] == delta["pool_exits_to_existing_raw"] == 1
    assert delta["raw_birth_from_out_of_frame"] == 1
    assert delta["raw_birth_at_score_floor"] == 0


def test_bootstrap_repeats_are_deterministic_and_paired():
    row = tuple(attribute(*fixture(), pool) for pool in ("raw", "owned"))
    cases = dict(A=[row, row], B=[row, row])
    first, indices = bootstrap(cases, draws=20)
    second, again = bootstrap(cases, draws=20)
    assert first == second
    np.testing.assert_array_equal(indices, again)
    assert np.any(indices[:, 0] == indices[:, 1])
    assert first["paired_intervals"]["B minus A"]["raw_nap"] == dict(q025=0, median=0, q975=0)


def test_identity_archive_roundtrip_and_hash_guard(tmp_path):
    points, xy_score, ids, owned, boxes, own_boxes = fixture()
    tiles = [dict(image_xyxy=box, ownership_xyxy=own) for box, own in zip(boxes, own_boxes, strict=True)]
    prediction = TilePredictions(xy_score, ids[:, 0], owned, tiles, ids)
    path = tmp_path / "00.npz"
    outside = {stage: [np.empty((0, 4), dtype=int)] for stage in STAGES}
    save_image(path, points, {stage: prediction for stage in STAGES}, outside)
    meta = dict(path=path.name, bytes=path.stat().st_size, sha256=file_sha(path))
    sample = image_inputs(tmp_path, meta)
    np.testing.assert_array_equal(sample["final_xy_score"], xy_score)
    np.testing.assert_array_equal(sample["final_ids"], ids)
    np.testing.assert_array_equal(sample["final_owned"], owned)
    with pytest.raises(ValueError, match="frozen file changed"):
        image_inputs(tmp_path, meta | dict(sha256="incorrect"))


def test_offline_analysis_checks_parity_and_writes_inspectable_evidence(tmp_path):
    points, xy_score, ids, owned, boxes, ownership = fixture()
    tiles = [dict(image_xyxy=box, ownership_xyxy=own) for box, own in zip(boxes, ownership, strict=True)]
    prediction = TilePredictions(xy_score, ids[:, 0], owned, tiles, ids)
    outputs = {stage: prediction for stage in STAGES}
    outside = {stage: [np.empty((0, 4), dtype=int)] for stage in STAGES}
    raw, count = (attribute(*fixture(), pool) for pool in ("raw", "owned"))
    archive = {}
    files = []
    for index, group in enumerate(("low", "mid", "high")):
        path = tmp_path / f"{index:02}.npz"
        save_image(path, points, outputs, outside)
        files.append(dict(path=path.name, image_id=f"image{index}", density_group=group,
                          sha256=file_sha(path), bytes=path.stat().st_size))
    for group, n in (("all", 3), ("low", 1), ("mid", 1), ("high", 1)):
        raw_metrics, _ = pool_stats([raw] * n)
        c = count["counts"]
        archive[group] = dict(local_nap=raw_metrics["nap"], ap_by_delta=raw_metrics["ap_by_delta"],
                              predicted=c["candidates"] * n,
                              **count_metrics([c["candidates"]] * n, [c["gt"]] * n),
                              **{key: n * c[key] for key in ("gt", "tp", "fp", "fn")})
    parity = dict(files=files, metrics={stage: archive for stage in STAGES})
    result, images, _ = analyze_case("fixture", tmp_path, parity, tmp_path)
    assert result["final"]["all"]["raw"]["counts"]["gt"] == 6
    assert len(images) == 3
    assert len(read_json(tmp_path / "fixture-transition-totals.json")) == 24
    archive["mid"]["local_nap"] = 0
    with pytest.raises(ValueError, match="CPU AP parity"):
        analyze_case("fixture", tmp_path, parity, tmp_path)


def test_authorization_and_count_parity_guards():
    plan = read_json(SCREEN)
    auth = dict(issue=41, code_commit="code", source_tree="tree", reviewed_commit="code",
                owner_message_ref="fixture", approved_at="fixture", config_sha256=file_sha(SCREEN),
                approval_scope=plan["scope"], independent_review_ref="fixture",
                limits=plan["limits_if_approved"])
    require_owner(auth, plan, "code", "tree")
    with pytest.raises(ValueError, match="scope"):
        require_owner(auth | dict(approval_scope="LC-007L"), plan, "code", "tree")
    with pytest.raises(ValueError, match="independent review"):
        require_owner(auth | dict(reviewed_commit="stale"), plan, "code", "tree")
    with pytest.raises(ValueError, match="limits"):
        require_owner(auth, plan | dict(limits_if_approved=auth["limits"] | dict(retries=1)), "code", "tree")
    row = dict(image_id="image", gt=2, density_group="high", matches=dict(predicted=1))
    archived = dict(gt="2", density_group="high", predicted="1")
    require_image_parity(row, archived)
    with pytest.raises(ValueError, match="archived E40 image parity"):
        require_image_parity(row, archived | dict(predicted="2"))

def test_review_restricts_tolerance_graph_to_reachable_target_cells():
    from scripts.review_lc008a import same_cell

    points = np.array([[3.9, 2.0], [4.1, 2.0]])
    candidates = np.array([[3.98, 2.0, .9], [3.95, 2.0, .8]])
    ids = np.array([[0, 0, 0, 0], [0, 0, 0, 1]])
    boxes = np.array([[0, 0, 8, 8]])
    result = same_cell(points, candidates, ids, boxes, boxes, np.ones(2))
    assert result["tolerance_edges"] == 4
    assert result["strict_same_cell_edges"] == 2
    assert result["gt_with_multiple_slots"] == result["upper_bound_tp"] == 1
    assert result["gt_with_two_slots_in_one_tile"] == 1
    assert result["gt_with_slots_in_multiple_tiles"] == 0
    assert result["slots_with_multiple_gt"] == 0
    excluded = same_cell(points, candidates, ids, boxes, np.array([[4, 0, 8, 8]]), np.ones(2))
    assert excluded["strict_same_cell_edges"] == 0


def test_review_tracks_surviving_candidate_changes_after_reordering():
    from scripts.review_lc008a import persistence, stats

    a = (np.array([[1, 1, .9], [2, 2, .7], [3, 3, .8]]),
         np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]]))
    b = (np.array([[3, 4, .7], [3, 2, .71], [1, 1, .9]]),
         np.array([[1, 0, 0, 0], [2, 0, 0, 1], [0, 0, 0, 0]]))
    actual = persistence(a, b)
    np.testing.assert_allclose(actual, [[0, 0, 0, 0], [0, 1, -.1, 1]])
    summary = stats(actual)
    assert summary["survivors"] == 2
    assert summary["zero_displacement"] == summary["negative_score"] == 1
