import hashlib
import json

import numpy as np
import pytest

from scripts.archive_lc008d import choose_mechanism, draw_indices
from scripts.lc008a2_metrics import bootstrap_ap, evaluate, pool_matches, pooled
from scripts.lc008a_geometry import cell_capacity
from scripts.lc008d_retention import candidate_detail, crossing, nested_oracle, spacing_bins
from scripts.run_lc008c import historical_candidate_files


def reductions(points, array, owned):
    ids = np.column_stack((np.zeros((len(array), 2), dtype=int), np.arange(len(array)), np.zeros(len(array), dtype=int)))
    keep = owned & (array[:, 2] > .30)
    before = evaluate(points, array, ids, owned)
    after = evaluate(points, array[keep], ids[keep], owned[keep])
    return list(nested_oracle(points, array, owned, before, after))


def test_nested_partitions_ownership_and_cutoff_without_changing_matcher():
    points = np.array([[0., 0.], [10., 0.], [20., 0.], [30., 0.]])
    array = np.array([[0., 0., .8], [10., 0., .9], [20., 0., .30]])
    for row in reductions(points, array, np.array([True, False, True])):
        assert [row[key] for key in ("raw_max", "owned05_max", "owned30_max")] == [3, 2, 1]
        assert [row[key] for key in ("raw_deficit", "ownership_deficit", "cutoff_deficit", "greedy_deficit")] == [1, 1, 1, 0]
        assert row["owned30_fn"] == 3


def test_oracle_detects_greedy_gap_without_changing_strict_edges():
    points = np.array([[0., 0.], [10., 0.], [30., 0.], [31., 0.]])
    array = np.array([[4., 0., .9], [-5., 0., .8], [30., 0., .7], [31., 0., .6]])
    row = reductions(points, array, np.ones(4, dtype=bool))[-1]
    assert row["owned30_max"] == 4
    assert row["owned30_tp"] == 3
    assert row["greedy_deficit"] == 1


def test_empty_pools_and_exact_delta_boundary():
    points = np.array([[0., 0.]])
    empty = np.empty((0, 3))
    assert reductions(points, empty, np.empty(0, dtype=bool))[-1]["raw_deficit"] == 1
    assert reductions(points, np.array([[.5, 0., .9]]), np.ones(1, dtype=bool))[-1]["raw_max"] == 0
    assert reductions(np.empty((0, 2)), empty, np.empty(0, dtype=bool))[-1]["owned30_fn"] == 0


def test_score_and_ownership_crossing_and_retained_eligibility():
    cross, own = crossing(np.array([.31, .30, .31]), np.array([.30, .31, .29]), [1, 0, 1], [1, 1, 0])
    assert cross.tolist() == ["down", "up", "down"]
    assert own.tolist() == [False, True, True]
    left = (np.array([[0., 0., .31]]), np.array([[0, 0, 0, 0]]), np.array([True]))
    right = (np.array([[.1, 0., .30]]), left[1], left[2])
    summary, _ = candidate_detail(np.array([[0., 0.]]), left, right, np.array([0]), np.array([0]),
                                  np.zeros((10, 1), dtype=int), np.full((10, 1), -1), 9,
                                  np.array([0.]), np.array([.1]), (np.array([True]), np.array([False])))
    assert summary["legitimate_lost"] == 1
    assert summary["tp_absent"] == 1 and summary["tp_fp"] == 0


def test_original_ties_and_repeat_instances_in_cluster_draw():
    points = np.array([[0., 0.]])
    first, order, _ = pool_matches(points, np.array([[10., 0., .4], [0., 0., .4]]))
    second, _, _ = pool_matches(points, np.array([[0., 0., .4], [10., 0., .4]]))
    assert list(order) == [0, 1]
    samples = np.array([[0, 1], [1, 1], [0, 0], [1, 0]])
    for result, sample in zip(bootstrap_ap([first, second], samples), samples, strict=True):
        assert np.allclose(result, pooled([[first, second][j] for j in sample]), rtol=0, atol=1e-12)
    assert np.array_equal(draw_indices(11), draw_indices(11))


def test_slot_capacity_strict_boundaries_multiple_tiles_and_spacing():
    points = np.array([[0., 1.], [1., 1.], [2., 1.], [3., 1.]])
    visible = np.array([[0, 0, 8, 8], [0, 0, 8, 8]])
    owned = np.array([[0, 0, 4, 8], [4, 0, 8, 8]])
    counts = cell_capacity(points, visible, owned)
    assert counts["visible"]["half_open_slot_capacity"] == 4
    assert counts["visible"]["strict_interior_capacity"] == 3
    assert counts["owned"]["strict_interior_capacity"] == 2
    assert spacing_bins(np.array([[0., 0.], [8., 0.]])).tolist() == [1, 1]
    assert spacing_bins(np.array([[0., 0.]])).tolist() == [4]


def test_missing_artifact_prevents_a_decision(tmp_path):
    index = tmp_path / "index.json"
    index.write_text(json.dumps(dict(parity="pass", files=[dict(image_id="a", path="00.npz", sha256="0"*64, bytes=1)])))
    with pytest.raises((OSError, ValueError)):
        historical_candidate_files(dict(directory=str(tmp_path), index=str(index),
                                        sha256=hashlib.sha256(index.read_bytes()).hexdigest()), ["a"])
    assert choose_mechanism([], [], False)["decision"] == "NONE"


def test_decision_requires_material_direction_and_relevant_misses():
    rows = []
    for delta in ("0.15", "0.25", "0.35", "0.45", "0.50"):
        for metric, value in (("cutoff_deficit", 5), ("combined_geometry", 2), ("owned30_fn", 10)):
            rows.append(dict(analysis="oracle", density_group="high", stage="final", contrast="QACS minus S768-LN",
                             delta=delta, metric=metric, point=value, q025=1))
    miss = dict(model="QACS", density_group="high", pool="owned", delta="0.50", shared_legitimate_lost=1)
    assert choose_mechanism(rows, [], True)["decision"] == "NONE"
    assert choose_mechanism(rows, [miss], True)["decision"] == "DQS_DESIGN_REVIEW"
    rows[0]["point"] = 0
    assert choose_mechanism(rows, [miss], True)["decision"] == "NONE"
