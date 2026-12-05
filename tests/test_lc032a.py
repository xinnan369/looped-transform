import json

import numpy as np
import pytest
import torch

from loopcrowd.density_regression import gaussian_target
from loopcrowd.data import collate_crop_bins
from loopcrowd.experiment import make_model, seed_all
from loopcrowd.manifest import Record, read_manifest
from loopcrowd.qp_lcu import build_scenes, crop_metadata, full_image_hits
from loopcrowd.targets import point_targets
from loopcrowd.training import gpu_scaler, optimizer_for, train_step
from scripts.eval_lc032a import calculate, layout, submissions
from scripts.nwpu_lc032a import points_for, splits
from scripts.run_lc026a import recipe
from test_lc026a import b_config


def test_official_order_and_id_only_test_loader(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.nwpu_lc032a.SPLIT_SIZES", {"train": 2, "val": 1, "test": 1})
    (tmp_path / "train.txt").write_text("0010 0 0\n0001 1 1\n")
    (tmp_path / "val.txt").write_text("0002 1 1\n")
    (tmp_path / "test.txt").write_text("0003 ignored\n")
    assert splits(tmp_path) == {"train": ["0010", "0001"], "val": ["0002"], "test": ["0003"]}
    manifest = tmp_path / "train.jsonl"
    photo = tmp_path / "x.jpg"
    photo.touch()
    manifest.write_text("".join(json.dumps({"image_id": i, "dataset": "nwpu_crowd", "split": "train", "image_path": "x.jpg",
                                            "image_width": 1, "image_height": 1, "points": []}) + "\n" for i in ["0010", "0001"]))
    assert [x.image_id for x in read_manifest(manifest, preserve_order=True)] == ["0010", "0001"]
    assert [x.image_id for x in read_manifest(manifest)] == ["0001", "0010"]
    (tmp_path / "test.txt").write_text("0002 ignored\n")
    with pytest.raises(ValueError, match="disjointness"):
        splits(tmp_path)


def test_annotation_and_native_submission():
    obj = {"img_id": "0001.jpg", "human_num": 0, "points": []}
    assert points_for(json.dumps(obj), "0001").shape == (0, 2)
    with pytest.raises(ValueError, match="human_num"):
        points_for(json.dumps(obj | {"human_num": 1}), "0001")
    row = {"id": "0001", "width": 513, "height": 411}
    boxes, windows = zip(*layout(row["width"], row["height"]))
    maps = np.zeros((len(boxes), 128, 128), dtype=np.float32)
    maps[0, 0, 0] = .4375
    result = calculate(row, maps, boxes, windows)
    assert result["predicted"] == .4375 and result["mass_error"] == 0
    assert "original_gt" not in result and "game0" not in result
    assert submissions([result], ["0001"]) == "0001 0.4375\n"
    with pytest.raises(ValueError, match="identity"):
        submissions([result], ["0002"])


@pytest.mark.parametrize("batch", (8, 5))
def test_bf16_synthetic_update_with_empty_padding_and_extreme_cell_overflow(batch):
    cfg = recipe("J", b_config() | {"pretrained": False, "precision": "bf16"}) | {"variant": "unshared_4"}
    seed_all(42)
    model = make_model(cfg, initialize=False)
    examples = []
    for i in range(batch):
        points = [(4.1, 4.2)] * 200 if i == 1 else []
        spacing = np.full(len(points), 8.)
        record = Record(str(i), "nwpu_crowd", "train", "unused", 55, 57, [list(p) for p in points])
        scene, = build_scenes([record], [spacing], crop_bins=True)
        idx = np.arange(len(points))
        target = point_targets(points, 64, 64, valid_width=55, valid_height=57,
                               spacings=spacing, original_ids=idx, anchor_capacity=len(scene.heads))
        target.update(crop_metadata(scene, idx, (0, 0), (55, 57), target))
        target["gaussian_density"] = torch.from_numpy(gaussian_target(points, 64, 55, 57))
        examples.append((torch.randn(3, 64, 64), target))
    images, target = collate_crop_bins(examples)
    assert torch.isclose(target["gaussian_density"].sum(), torch.tensor(200.0))
    assert int(target["overflow"].sum()) == 198 and not target["valid"][0, 0, -1, -1]
    diag = {}
    cpu = torch.device("cpu")
    value = train_step(model, optimizer_for(model, cfg), gpu_scaler(cpu, "bf16"), images, target,
                       cfg, cpu, diag, require_finite=True, loop_count=4)
    assert torch.isfinite(value) and (diag["density_block_grad_l2"] > 0).all()
    assert len(set(diag["density_block_grad_l2"].tolist())) == 4


def test_crop_index_matches_full_scene_at_unaligned_boundary():
    record = Record("a", "nwpu_crowd", "train", "unused", 120, 90, [[16., 25.], [31., 33.], [80., 87.]])
    spacing = np.array([25., 17., 61.])
    xy = torch.tensor([[0., 2.], [13., 9.], [30., 36.], [60., 59.5]])
    actual = []
    for bounded in (False, True):
        scene, = build_scenes([record], [spacing], crop_bins=bounded)
        target = crop_metadata(scene, np.array([1]), (18, 23), (61, 60), {"qp_anchor_ids": torch.tensor([1])})
        actual.append(full_image_hits(xy, torch.zeros(len(xy), dtype=torch.long), {k: v[None] for k, v in target.items()}))
    assert all(torch.equal(a, b) for a, b in zip(*actual, strict=True))
