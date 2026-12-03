from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from loopcrowd.data import TrainingCrops, image_tile
from loopcrowd.experiment import make_model, read_config, state_sha
from loopcrowd.manifest import Record
from loopcrowd.qp_lcu import build_scenes, crop_metadata, full_image_hits
from loopcrowd.scale_diversity import POLICY, draw_side, pixel_count, scaled_rgb
from loopcrowd.targets import point_targets
from loopcrowd.training import supervised_point_loss
from test_lc009e import fixture


def config(arm):
    return read_config(Path(f"configs/lc014b_{arm}.json"))


def test_default_and_unit_branch_are_exact(tmp_path, monkeypatch):
    random = np.random.default_rng(77).integers(0, 256, (32, 40, 3), dtype=np.uint8)
    path = tmp_path / "sample.png"
    Image.fromarray(random).save(path)
    row = Record("train/one", "shanghaitech_a", "train", str(path), 40, 32, [[3.2, 5.1], [5., 8.]])
    monkeypatch.setattr("loopcrowd.data.draw_side", lambda *_: 768)
    original = read_config(Path("configs/lc014a_a.json"))
    scaled = config("s")
    assert scaled == original | {"scale_diversity": POLICY}
    a, b = (TrainingCrops([row], tmp_path, c, 1)[0] for c in (original, scaled))
    assert torch.equal(a[0], b[0])
    for name in a[1]:
        assert torch.equal(a[1][name], b[1][name]), name
        assert a[1][name].dtype == b[1][name].dtype
    assert b[1]["qp_native_side"] == 768


@pytest.mark.parametrize("side", [640, 960])
def test_exact_pixel_center_mapping_and_fractional_padding(side):
    source = np.broadcast_to(np.arange(37, dtype=np.float32)[None, :, None] / 40, (21, 37, 3)).copy()
    out = scaled_rgb(source, side)
    max_y, max_x = (pixel_count(axis, side) for axis in (21, 37))
    assert out.shape == (max_y, max_x, 3)
    assert (max_x - .5) * side < 37 * 768 <= (max_x + .5) * side
    j = 13
    position = (j + .5) * side / 768 - .5
    locations = np.arange(source.shape[1])
    weights = np.maximum(1 - np.abs(locations - position) / max(1, side / 768), 0)
    expectation = np.average(source[0, :, 0], weights=weights)
    assert float(out[3, j, 0]) == pytest.approx(expectation, abs=1e-7)
    with Image.fromarray((source * 255).astype(np.uint8)) as image:
        tile, w, h = image_tile(image, 0, 0, 768, native_side=side)
    assert (w, h) == (37, 21)
    assert torch.count_nonzero(tile[:, max_y:, :]) == torch.count_nonzero(tile[:, :, max_x:]) == 0
    const = scaled_rgb(np.ones((1, 2, 3), np.float32), side)
    np.testing.assert_allclose(const, 1, atol=1e-7)
    assert scaled_rgb(np.zeros((side, side, 3), np.float32), side).shape == (768, 768, 3)


def test_workers_and_arms_share_native_draws(tmp_path):
    image = tmp_path / "x.png"
    Image.new("RGB", (42, 31), (90, 24, 180)).save(image)
    rows = [Record(f"train/{i}", "shanghaitech_a", "train", str(image), 42, 31, [[1., 1.], [2., 2.], [3., 3.]])
            for i in range(4)]
    s, u = (TrainingCrops(rows, tmp_path, config(arm), 7) for arm in ("s", "u"))
    first, repeat = (list(DataLoader(s, batch_size=2, num_workers=n)) for n in (0, 2))
    for a, b in zip(first, repeat, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for i, row in enumerate(rows):
        a, b = s[i], u[i]
        assert torch.equal(a[0], b[0]) and torch.equal(a[1]["scale_metadata"], b[1]["scale_metadata"])
        assert int(a[1]["scale_metadata"][0]) == draw_side(43, 7, row)
        assert int(a[1]["labels"].sum() + a[1]["overflow"]) == a[1]["heads"] == 3
        assert len(set(a[1]["qp_anchor_ids"][a[1]["qp_anchor_ids"] >= 0].tolist())) == int(a[1]["labels"].sum())


@pytest.mark.parametrize("side", [640, 960])
def test_qp_native_lookup_matches_brute_force_and_preserves_kinds(side):
    record = Record("i", "shanghaitech_a", "train", "unused", 80, 80,
                    [[18., 16.], [18.3, 16.], [18.6, 16.], [15., 20.], [40., 40.]])
    original = np.asarray(record.points)
    spacing = np.full(len(original), 4.)
    scene, = build_scenes([record], [spacing])
    scale = 768 / side
    origin = (16, 16)
    local = original - origin
    ids = np.array([0, 1, 2, 4])
    target = point_targets(local[ids] * scale, 64, 64, valid_width=50 * scale, valid_height=50 * scale,
                           original_ids=ids, anchor_capacity=len(original), spacings=spacing[ids] * scale)
    target.update(crop_metadata(scene, ids, origin, (50 * scale, 50 * scale), target))
    batch = {key: value[None] for key, value in target.items()} | {"qp_native_side": torch.tensor([side])}
    queries = torch.tensor([[2.55, .1], [.2, 4.], [26., 24.], [26.001, 24.], [1.999, 2.]], dtype=torch.float64)
    hit = full_image_hits(queries * scale, torch.zeros(len(queries), dtype=torch.long), batch)
    expected = torch.cdist(queries, torch.from_numpy(local)) / 4 < .50
    counts, identity, overflow, outside = hit
    assert torch.equal(counts, expected.sum(dim=1))
    assert torch.equal(identity, torch.where(expected, torch.arange(len(original)), -1).amax(dim=1))
    assert torch.equal(overflow, (expected & (target["qp_kind"] == 1)).any(dim=1))
    assert torch.equal(outside, (expected & (target["qp_kind"] == 0)).any(dim=1))
    assert counts[2] == 0
    torch.testing.assert_close(target["dqs_spacing"][target["labels"].bool()], torch.full(
        (int(target["labels"].sum()),), 4 * scale, dtype=torch.float64))


@pytest.mark.parametrize("arm,control,total", [("s", "a", 1599706), ("u", "b", 2931206)])
def test_param_inference_and_scaled_loss_smoke(arm, control, total):
    cfg = config(arm)
    parent = read_config(Path(f"configs/lc014a_{control}.json"))
    assert cfg == parent | {"scale_diversity": POLICY}
    left, right = [make_model(config, initialize=False).eval() for config in (parent, cfg)]
    right.load_state_dict(left.state_dict(), strict=True)
    assert state_sha(left) == state_sha(right) and sum(p.numel() for p in right.parameters()) == total
    image = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(left(image), right(image), rtol=0, atol=0)
    scaled = fixture([(9.6, 10.8), (22.8, 26.4)], (14.4, 17.4), size=64, valid=(64, 64))
    scaled["qp_heads"] = scaled["qp_heads"] / 1.2
    scaled["qp_native_side"] = torch.tensor([640])
    scaled["qp_scaled_size"] = scaled["qp_size"].double()
    targets = {name: value.repeat(2, *((1,) * (value.ndim - 1))) for name, value in scaled.items()}
    loss = supervised_point_loss(right.train(), image, targets, cfg)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in right.parameters())
