"""LC-059A offline tests: synthetic data only; never contact a benchmark server."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.lc059a_export import MODELS, N, export, load_official, raw_value, verify_pair
from scripts.run_lc059a import count_maps
from scripts.eval_lc039a import calculate, layout
from loopcrowd.density_regression import integrate_tiles


def fixture(out):
    ids = [f"{i:04}" for i in range(N)]
    for k, (arm, spec) in enumerate(MODELS.items()):
        raw = out / (arm + ".raw.jsonl")
        with raw.open("x", encoding="ascii", newline="\n") as f:
            for i in range(N):
                number = (0.0 if i == 0 else k + i + 0.123456)
                f.write(json.dumps(dict(id=ids[i], model=arm, deployment=spec["deployment"],
                                        count_hex=number.hex())) + "\n")
        export(raw, out / spec["txt"], ids, arm)
    return ids


def test_roundtrip_two_distinct_files(tmp_path):
    ids = fixture(tmp_path)
    facts = verify_pair(tmp_path, ids)
    assert facts["ordered_identical_ids"]
    assert all(f["rows"] == N for f in facts["files"].values())
    assert len({f["sha256"] for f in facts["files"].values()}) == 2
    # Headerless, no BOM, official output rounds only at the serialization boundary.
    assert (tmp_path / MODELS["BJ-PLG-D"]["txt"]).read_bytes().splitlines()[:2] == [b"0000 0.0000", b"0001 1.1235"]


@pytest.mark.parametrize("fault", ["duplicate", "reorder", "missing", "extra", "nan", "negative", "infinity",
                                   "third_column", "tab", "header", "precision", "mismatch", "wrong_arm"])
def test_bad_export_fails_closed(tmp_path, fault):
    ids = fixture(tmp_path)
    p = tmp_path / MODELS["BJ-PLG-D"]["txt"]
    rows = p.read_bytes().splitlines(keepends=True)
    if fault == "duplicate": rows[1] = rows[0]
    elif fault == "reorder": rows[0], rows[1] = rows[1], rows[0]
    elif fault == "missing": rows.pop()
    elif fault == "extra": rows.append(rows[-1])
    elif fault == "wrong_arm":
        p.write_bytes((tmp_path / MODELS["UJ-PLG-D"]["txt"]).read_bytes())
    else:
        rows[0] = {"nan": b"0000 NaN\n", "negative": b"0000 -0.1230\n", "infinity": b"0000 inf\n",
                   "third_column": b"0000 0.0000 11\n", "tab": b"0000\t0.0000\n", "header": b"id count\n",
                   "precision": b"0000 0.000\n", "mismatch": b"0000 0.0001\n"}[fault]
    if fault != "wrong_arm": p.write_bytes(b"".join(rows))
    with pytest.raises(ValueError):
        verify_pair(tmp_path, ids)


def test_raw_model_binding_and_corrupt_raw(tmp_path):
    ids = fixture(tmp_path)
    p = tmp_path / "BJ-PLG-D.raw.jsonl"
    rows = p.read_text().splitlines()
    r = json.loads(rows[2])
    r["deployment"] = MODELS["UJ-PLG-D"]["deployment"]
    rows[2] = json.dumps(r)
    p.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="binding"):
        verify_pair(tmp_path, ids)
    r["deployment"] = MODELS["BJ-PLG-D"]["deployment"]
    for s in ("nan", "inf", float(-1).hex()):
        r["count_hex"] = s
        with pytest.raises(ValueError):
            raw_value(r, "BJ-PLG-D", r["id"])


def test_not_overwriting_and_wrong_split(tmp_path):
    ids = fixture(tmp_path)
    arm = "BJ-PLG-D"
    with pytest.raises(ValueError, match="overwrite"):
        export(tmp_path / (arm+".raw.jsonl"), tmp_path / MODELS[arm]["txt"], ids, arm)
    with pytest.raises(ValueError, match="SHA-256"):
        load_official(tmp_path / MODELS[arm]["txt"])


@pytest.mark.parametrize("wh", [(21, 17), (512, 512), (1003, 613), (1025, 1283)])
def test_unlabelled_count_is_identical_to_original_count_path(wh):
    w, h = wh
    maps = np.random.default_rng(42).random((len(layout(w, h, 512)), 128, 128), dtype=np.float32)
    no_labels = count_maps(w, h, maps)
    old = calculate(w, h, 512, maps, np.empty((0, 2), np.float64))
    assert no_labels.hex() == float(old["predicted"]).hex()


def test_bad_mass_rejected():
    maps = np.zeros((1, 128, 128), np.float32)
    for v in (float("inf"), float("nan"), -1.0):
        maps[0, 0, 0] = v
        with pytest.raises(ValueError):
            count_maps(20, 20, maps)



def test_official_multiframe_container_metadata_and_no_label_fields():
    from scripts.run_lc059a import check_image_schema
    entry = dict(id="0001", path="images_part1/0001.jpg", image={}, width=10, height=10, format="JPEG")
    check_image_schema(entry)
    check_image_schema(entry | dict(format="MPO", native_archive="images_part1.zip"))
    with pytest.raises(ValueError):
        check_image_schema(entry | dict(format="MPO", native_archive="unrelated.zip"))
    with pytest.raises(ValueError):
        check_image_schema(entry | dict(annotation={}))
