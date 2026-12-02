import json
from pathlib import Path

import pytest
import torch

from loopcrowd.experiment import make_model, read_config
from loopcrowd.model import LoopCrowd
from loopcrowd.training import supervised_point_loss
from test_lc009e import fixture


CONFIGS = Path("configs")
ARMS = ("shared", "unshared")


def build(arm):
    config = read_config(CONFIGS / f"lc013a_{arm}.json")
    torch.manual_seed(config["seed"])
    return make_model(config, initialize=False), config


def test_configs_differ_only_by_sharing_and_backbone():
    def raw(name):
        return json.loads((CONFIGS / name).read_text())

    parent = raw("lc009e_qp_lcu.json")
    shared = raw("lc013a_shared.json")
    unshared = raw("lc013a_unshared.json")
    assert shared == parent | {"backbone_variant": "resnet18_fpn"}
    assert unshared == shared | {"variant": "shifted_unshared_4", "loop_norm": False}
    assert "backbone_variant" not in read_config(CONFIGS / "lc009e_qp_lcu.json")
    with pytest.raises(ValueError, match="HQR requires"):
        LoopCrowd("shifted_unshared_4", depth_screen=True, hqr=True)


@pytest.mark.parametrize("height,width", [(64, 96), (65, 97)])
def test_fpn_shapes_include_all_scales(height, width):
    model, _ = build("shared")
    model.eval()
    with torch.inference_mode():
        image = torch.zeros(1, 3, height, width)
        c2 = model.p2(image)
        c3 = model.p3(c2)
        c4 = model.p4(c3)
        c5 = model.p5(c4)
        for channels, stride, value in zip((64, 128, 256, 512), (4, 8, 16, 32), (c2, c3, c4, c5), strict=True):
            assert value.shape == (1, channels, (height + stride - 1) // stride, (width + stride - 1) // stride)
        assert model.fpn((c2, c3, c4, c5)).shape == (1, 192, *c2.shape[-2:])
        point = model(image)
        assert point["logits"].shape == (1, 2, *c2.shape[-2:])
        assert point["offsets"].shape == (1, 2, 2, *c2.shape[-2:])


def test_initial_parameters_norms_and_all_stage_outputs_are_paired():
    shared, _ = build("shared")
    shared_rng = torch.get_rng_state()
    unshared, _ = build("unshared")
    assert torch.equal(shared_rng, torch.get_rng_state())
    for name, tensor in shared.state_dict().items():
        if not name.startswith(("loop_norms.", "blocks.")):
            torch.testing.assert_close(unshared.state_dict()[name], tensor, atol=0, rtol=0)
    for block, norms in zip(unshared.blocks, shared.loop_norm_layers(), strict=True):
        for name, tensor in block.state_dict().items():
            prefix, _, key = name.partition(".")
            reference = {"norm1": norms[0], "norm2": norms[1]}.get(prefix)
            expected = shared.blocks[0].state_dict()[name] if reference is None else reference.state_dict()[key]
            torch.testing.assert_close(tensor, expected, atol=0, rtol=0)
    assert len({next(block.parameters()).data_ptr() for block in unshared.blocks}) == 4
    shape = (1, 3, 64, 96)
    image = torch.linspace(-1, 1, steps=3 * 64 * 96).reshape(shape)
    with torch.inference_mode():
        a = shared.eval().forward_depth_stages(image, diagnostic=True, native_geometry=True)
        b = unshared.eval().forward_depth_stages(image, diagnostic=True, native_geometry=True)
    assert a.keys() == b.keys() == {"stage1", "early", "stage3", "final"}
    for stage in a:
        torch.testing.assert_close(a[stage], b[stage], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("arm,total", [("shared", 12585434), ("unshared", 13917722)])
def test_cpu_hqr_qp_lcu_backward_through_backbone(arm, total):
    model, config = build(arm)
    assert sum(p.numel() for p in model.parameters()) == total
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == total
    target = fixture([(7.5, 8.5), (22, 27)], (16, 22), size=64, valid=(64, 64))
    target = {name: value.repeat(2, *((1,) * (value.ndim - 1))) for name, value in target.items()}
    diagnostic = {}
    loss = supervised_point_loss(model, torch.randn(2, 3, 64, 64), target, config, diagnostic)
    assert torch.isfinite(loss)
    assert "hqr_total_final_loss" in diagnostic and "qp_total_final_loss" in diagnostic
    loss.backward()
    for part in (model.p4, model.p5, model.fpn, *model.blocks, model.point_logits, model.coordinate_update):
        gradients = [p.grad for p in part.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g) for g in gradients)


def test_legacy_checkpoint_keys_and_strict_roundtrip(tmp_path):
    config = read_config(CONFIGS / "lc009e_qp_lcu.json")
    legacy = make_model(config, initialize=False)
    state = legacy.state_dict()
    assert sum(p.numel() for p in legacy.parameters()) == 1599706
    assert {"project.weight", "p2.0.weight", "p3.0.conv1.weight"} <= state.keys()
    assert not any(name.startswith(("fpn.", "p4.", "p5.")) for name in state)
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model": state, "config": config}, checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert "backbone_variant" not in payload["config"]
    restored = make_model(payload["config"], initialize=False)
    restored.load_state_dict(payload["model"], strict=True)
    torch.testing.assert_close(restored.state_dict(), state, rtol=0, atol=0)


def test_fpn_rejects_corrupt_pretrained_weights(monkeypatch, tmp_path):
    path = tmp_path / "resnet18-f37072fd.pth"
    monkeypatch.setattr("loopcrowd.model.pretrained_path", lambda: path)
    with pytest.raises(FileNotFoundError, match="exist locally"):
        LoopCrowd("shifted_shared_4", pretrained=True, backbone_variant="resnet18_fpn")
    path.write_bytes(b"not the approved weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        LoopCrowd("shifted_shared_4", pretrained=True, backbone_variant="resnet18_fpn")
