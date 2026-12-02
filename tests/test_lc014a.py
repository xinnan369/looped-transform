from pathlib import Path
import random

import numpy as np
import pytest
from PIL import Image
import torch
from torch.utils.data import DataLoader

from loopcrowd.data import PHOTOMETRIC, TrainingCrops, image_tile, photometric_draw, photometric_rgb
from loopcrowd.experiment import make_model, read_config, state_sha
from loopcrowd.manifest import Record
from loopcrowd.training import supervised_point_loss
from scripts.run_lc014a import Guard
from test_lc009e import fixture


def config(arm):
    return read_config(Path(f"configs/lc014a_{arm}.json"))


def test_opt_in_padding_identity_and_rgb():
    pixels = np.linspace(0, 1, 3 * 7 * 8, dtype=np.float32).reshape(7, 8, 3)
    image = Image.fromarray((255 * pixels).astype(np.uint8))
    baseline, w, h = image_tile(image, 0, 0, 12)
    skipped, *_ = image_tile(image, 0, 0, 12, draw=(2**32 - 1, 0, 0))
    assert torch.equal(baseline, skipped)
    draw = (0, 2**32 - 1, 2**32 - 1)
    augmented, *_ = image_tile(image, 0, 0, 12, draw=draw)
    assert not torch.equal(baseline, augmented)
    assert torch.count_nonzero(augmented[:, h:, :]) == torch.count_nonzero(augmented[:, :, w:]) == 0
    rgb = photometric_rgb(pixels, draw)
    assert rgb.min() == 0 and rgb.max() == 1


def test_dataset_workers_targets_and_cross_arm_draws(tmp_path):
    pixels = np.arange(64 * 61 * 3, dtype=np.uint8).reshape(61, 64, 3)
    image = tmp_path / "x.png"
    Image.fromarray(pixels).save(image)
    records = [Record(f"train/{i}", "shanghaitech_a", "train", str(image), 64, 61, [[7, 9], [23, 26]])
               for i in range(4)]
    datasets = {arm: TrainingCrops(records, tmp_path, config(arm) | {"train_crop_size": 64}, 3)
                for arm in "ACD"}
    baseline, original = datasets["A"][0]
    augmented, changed = datasets["C"][0]
    assert all(torch.equal(original[key], changed[key]) for key in original)
    assert torch.equal(changed["photometric_draw"], datasets["D"][0][1]["photometric_draw"])
    assert torch.equal(augmented, datasets["D"][0][0])
    assert baseline.shape == augmented.shape
    random.seed(9)
    assert tuple(changed["photometric_draw"].tolist()) == photometric_draw(43, 3, records[0])
    samples = [list(DataLoader(datasets["C"], batch_size=2, num_workers=workers)) for workers in (0, 2)]
    for a, b in zip(*samples, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert "photometric_draw" not in original
    with pytest.raises(ValueError, match="training records"):
        TrainingCrops([Record("x", "shanghaitech_a", "val", str(image), 64, 61, [])],
                      tmp_path, config("C"), 3)


@pytest.mark.parametrize("control,treated,total", [("A", "C", 1599706), ("B", "D", 2931206)])
def test_synthetic_backward_and_inference_parity(control, treated, total):
    left, right = (config(arm) for arm in (control, treated))
    assert left | {"photometric": PHOTOMETRIC} == right
    torch.manual_seed(43)
    baseline = make_model(left, initialize=False).eval()
    torch.manual_seed(43)
    model = make_model(right, initialize=False).eval()
    assert state_sha(baseline) == state_sha(model)
    assert sum(p.numel() for p in model.parameters()) == total
    images = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(baseline(images), model(images), atol=0, rtol=0)
    metadata = fixture([(7.5, 8.5), (22, 27)], (16, 22), size=64, valid=(64, 64))
    targets = {name: value.repeat(2, *((1,) * (value.ndim - 1))) for name, value in metadata.items()}
    model.train()
    loss = supervised_point_loss(model, images, targets, right)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_update_guard_stops_before_excess():
    guard = Guard(2)
    guard.record_update()
    guard.record_update()
    guard.check("validation_image")
    with pytest.raises(RuntimeError, match="update limit"):
        guard.check("train_batch")
