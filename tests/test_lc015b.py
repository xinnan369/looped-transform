from pathlib import Path

import pytest
import torch

from loopcrowd.experiment import make_model, read_config, state_sha
from loopcrowd.training import fit
from scripts.archive_lc015b import screening
from scripts.run_lc015b import ALL, FRESH_VIEWS, REUSED


def test_fresh_rows_exclude_both_sealed_reuses():
    assert FRESH_VIEWS == ("M0", "M1", "M2", "M3")
    assert set(FRESH_VIEWS).isdisjoint(REUSED)
    assert len(FRESH_VIEWS) * 316 == 1264


def test_m0_m1_initial_state_changes_shifting_only():
    shared = read_config(Path("configs/lc014a_b.json"))
    m0, m1 = (shared | {"variant": name} for name in ("shared_4", "shifted_shared_4"))
    torch.manual_seed(42)
    a = make_model(m0, initialize=False).eval()
    torch.manual_seed(42)
    b = make_model(m1, initialize=False).eval()
    assert not a.shifted and b.shifted
    assert state_sha(a) == state_sha(b)
    with torch.inference_mode():
        image = torch.randn(1, 3, 64, 96)
        torch.testing.assert_close(a(image), a.forward_depth_stages(image, diagnostic=True)["final"], atol=0, rtol=0)


def test_m0_capture_rejects_wrong_schedule_before_loading_assets(tmp_path):
    with pytest.raises(ValueError, match="frozen M0 recipe"):
        fit({"variant": "shared_4", "seed": 43, "batch_size": 2, "epochs": 40, "depth_screen": True,
             "ema_decay": .99, "train_crop_size": 768}, tmp_path / "missing", tmp_path / "run",
            torch.device("cpu"), capture_shb_ablation=True)


def test_pareto_tradeoff_does_not_claim_all_metric_win():
    scores = dict(zip(ALL, ((8, 9, .4), (7, 8, .3), (9, 10, .2), (9, 10, .2),
                           (9, 10, .2), (7.5, 8.5, .5)), strict=True))
    result = screening({name: dict(official_mae=a, official_rmse=b, local_nap=c, parameters=100)
                        for name, (a, b, c) in scores.items()})
    assert result["pareto_prefixes"] == ["M0", "M1"]
    assert result["prefixes_beating_U_all_three"] == []
    assert result["review_candidate"] in ("M0", "M1")
