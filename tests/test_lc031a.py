import json
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.archive_lc031a import aggregate, bootstrap
from scripts.run_lc031a import ARMS, digest, metrics, native_tiles, official_splits, parse_points, verify_image_format


@pytest.mark.parametrize("format_name", ["PNG", "MPO"])
def test_image_with_official_jpg_name_must_match_local_archive(tmp_path, format_name):
    file = tmp_path / "images_part4" / "3265.jpg"
    with ZipFile(tmp_path / "images_part4.zip", "w") as archive:
        archive.writestr(file.name, b"original image bytes")
    assert verify_image_format(tmp_path, file, format_name, digest(b"original image bytes")) == "images_part4.zip"
    with pytest.raises(ValueError, match="bytes differ"):
        verify_image_format(tmp_path, file, format_name, digest(b"changed bytes"))


def test_validation_preserves_official_order_and_uses_no_assumed_id_range(tmp_path):
    ids = [str(i) for i in range(3110, 3610)]
    ids[59] = "3098"
    (tmp_path / "val.txt").write_text("".join(f"{i} 1 2\n" for i in ids))
    train = tmp_path / "train.txt"
    train.write_text("3169 1 4\n")
    assert official_splits(tmp_path)[1] == ids
    train.write_text("3098 1 4\n")
    with pytest.raises(ValueError, match="cross-split IDs"):
        official_splits(tmp_path)


def test_official_annotation():
    raw = {"img_id": "3110.jpg", "human_num": 0, "points": []}
    assert parse_points(json.dumps(raw), "3110").shape == (0, 2)
    with pytest.raises(ValueError, match="identity"):
        parse_points(json.dumps(raw), "3111")
    with pytest.raises(ValueError, match="human_num"):
        parse_points(json.dumps(raw | {"human_num": 1}), "3110")
    with pytest.raises(ValueError, match="nonfinite"):
        parse_points(json.dumps(raw | {"human_num": 1, "points": [[0, np.nan]]}), "3110")


@pytest.mark.parametrize("width,height", [(517, 363), (8688, 5792)])
def test_frozen_native_mass_and_game(width, height):
    boxes, ownership = zip(*native_tiles(width, height))
    maps = np.zeros((len(boxes), 128, 128), dtype=np.float32)
    for mass, (x0, y0, x1, y1) in zip(maps, boxes, strict=True):
        widths = np.minimum(4, x1 - np.arange(x0, x1, 4))
        heights = np.minimum(4, y1 - np.arange(y0, y1, 4))
        mass[:len(heights), :len(widths)] = np.outer(heights, widths) / 16
    record = {"id": "3110", "width": width, "height": height, "original_gt": 0, "oob": 0, "sha_exact_overlap": []}
    result = metrics(record, np.empty((0, 2)), maps, boxes, ownership)
    assert result["group"] == "0"
    assert result["predicted"] == pytest.approx(width * height / 16)
    for k in range(4):
        assert result[f"game{k}"] == pytest.approx(result["predicted"])
    with pytest.raises(ValueError, match="tile layout"):
        metrics(record, np.empty((0, 2)), maps, boxes, list(ownership)[::-1])


def scores(predictions):
    return [{"id": str(i), "original_gt": t, "cleaned_gt": 0, "predicted": p,
             **{f"game{k}": p for k in range(4)}} for i, (t, p) in enumerate(zip([0, 2], predictions, strict=True))]


def test_zero_gt_and_paired_nonlinear_rmse():
    data = dict(zip(ARMS, map(scores, ([1, 2], [0, 4], [2, 4], [3, 2])), strict=True))
    outcome = aggregate(data["BD"], 2)
    assert outcome["nae_n"] == outcome["zero_n"] == 1
    assert outcome["nae"] == 0
    assert outcome["zero_fp_mass"] == outcome["zero_mae"] == 1
    assert outcome["mae"] == 0.5
    assert aggregate([], 2)["rmse"] is None
    rows = bootstrap(data)
    interaction = next(r for r in rows if r["metric"] == "rmse" and r["contrast"] == "interaction")
    assert interaction["delta"] == pytest.approx(2 - 1 / np.sqrt(2) - 3 / np.sqrt(2) + np.sqrt(2))
    assert rows == bootstrap(data)
    with pytest.raises(ValueError, match="paired cohort"):
        bootstrap(data | {"UJ": data["UJ"][::-1]})
