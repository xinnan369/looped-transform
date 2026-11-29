from pathlib import Path
import json

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, provenance, read_config
from loopcrowd.inference import autocast, predict_image, predict_image_depth
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.model.refinement import FinalScoreRefiner
from loopcrowd.targets import point_targets
from loopcrowd.training import fit, optimizer_for, supervised_point_loss

RECIPE = Path("configs/lc008b1_lcsr.json")
CPU = torch.device("cpu")


def models():
    config = read_config(RECIPE)
    legacy = {key: value for key, value in config.items() if key != "lcsr"}
    torch.manual_seed(42)
    base = make_model(legacy, initialize=False)
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    lcsr = make_model(config, initialize=False)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, lcsr.state_dict()[key], atol=0, rtol=0)
    return base, lcsr, config


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_initial_readouts_losses_and_common_gradients_are_exact(precision):
    torch.set_num_threads(2)
    base, lcsr, config = models()
    images = torch.rand((2, 3, 27, 35), generator=torch.Generator().manual_seed(81))
    target = point_targets(np.array([[2., 3.], [6.5, 7.5], [7.5, 7.8]]), 35, 27, valid_height=21)
    target = {key: value[None].expand(2, *value.shape) for key, value in target.items()}
    parts = []
    reference_stages = None
    for model in (base, lcsr):
        with autocast(CPU, precision):
            prediction = model.forward_depth_stages(images, diagnostic=True)
            loss_parts = {}
            loss = supervised_point_loss(model, images, target, config, loss_parts)
        if reference_stages is None:
            reference_stages = prediction
        else:
            assert prediction.keys() == reference_stages.keys()
            for stage, outputs in prediction.items():
                for key, value in outputs.items():
                    torch.testing.assert_close(value.float(), reference_stages[stage][key].float(), atol=0, rtol=0)
        parts.append((loss.detach(), loss_parts))
        loss.backward()
    assert parts[0][0] == parts[1][0]
    assert parts[0][1] == parts[1][1]
    params = dict(lcsr.named_parameters())
    for name, param in base.named_parameters():
        assert param.grad is not None
        torch.testing.assert_close(param.grad, params[name].grad, atol=0, rtol=0)
    adapter = lcsr.score_refiner
    assert not torch.count_nonzero(adapter.input.weight.grad)
    assert not torch.count_nonzero(adapter.input.bias.grad)
    assert torch.count_nonzero(adapter.output.weight.grad)
    assert torch.count_nonzero(adapter.output.bias.grad)
    for name, buffer in base.named_buffers():
        torch.testing.assert_close(buffer, dict(lcsr.named_buffers())[name], atol=0, rtol=0)


def test_fp32_refiner_has_aligned_inputs_no_history_gradient_and_no_saturation_clamp():
    adapter = FinalScoreRefiner()
    before = torch.tensor([-1e4, 1e4, 3.0, 5.0]).reshape(1, 2, 1, 2).requires_grad_()
    current = torch.tensor([-1e4, 1e4, 2.0, 2.0]).reshape(before.shape).requires_grad_()
    with autocast(CPU, "bf16"):
        assert torch.equal(adapter(before, current), current)
        with torch.no_grad():
            adapter.input.weight.fill_(0.125)
            adapter.input.bias.zero_()
            adapter.output.weight.fill_(0.125)
        refined = adapter(before, current)
    assert refined.dtype == torch.float32
    assert torch.isfinite(refined).all()
    assert refined[0, 1, 0, 0] < refined[0, 1, 0, 1]
    history, native = torch.autograd.grad(refined.sum(), (before, current), allow_unused=True)
    assert history is None
    assert torch.isfinite(native).all() and (native != 0).all()


def test_decode_paths_reuse_stage3_and_keep_native_xyz():
    torch.set_num_threads(2)
    _, model, _ = models()
    model.eval()
    with torch.no_grad():
        model.score_refiner.output.bias.fill_(.75)
    images = torch.rand(2, 3, 23, 41)
    seen, traces = [], []
    hooks = [layer.register_forward_hook(lambda mod, _, out: seen.append(mod))
             for layer in (model.fuse, model.point_logits, model.point_offsets)]
    callback = lambda native, refined, xy: traces.append((native, refined, xy))
    with torch.no_grad():
        final = model(images, score_trace=callback)
        assert [seen.count(m) for m in (model.fuse, model.point_logits, model.point_offsets)] == [2, 2, 1]
        seen.clear()
        paired = model.forward_depth_stages(images)
        assert [seen.count(m) for m in (model.fuse, model.point_logits, model.point_offsets)] == [3, 3, 2]
        seen.clear()
        all_stages = model.forward_depth_stages(images, diagnostic=True, score_trace=callback)
        assert [seen.count(m) for m in (model.fuse, model.point_logits, model.point_offsets)] == [4, 4, 4]
    for hook in hooks:
        hook.remove()
    for prediction in (final, paired["final"], all_stages["final"]):
        for key in final:
            torch.testing.assert_close(prediction[key], final[key], atol=0, rtol=0)
    for native, refined, xy in traces:
        torch.testing.assert_close(refined, native + .75, atol=0, rtol=0)
        assert torch.equal(xy, final["offsets"])


def test_perturbed_model_detaches_stage3_read_but_leaves_recurrent_gradients():
    torch.set_num_threads(2)
    _, model, _ = models()
    model.eval()
    with torch.no_grad():
        model.score_refiner.output.weight.fill_(.125)
    seen = []
    output = model.forward_depth_stages(torch.rand(1, 3, 31, 43), diagnostic=True,
                                        score_trace=lambda z, refined, xy: seen.append(z))
    stage3 = output["stage3"]["logits"]
    stage3.retain_grad()
    seen[0].retain_grad()
    output["final"]["logits"].square().mean().backward()
    assert stage3.grad is None
    assert torch.count_nonzero(seen[0].grad)
    assert torch.count_nonzero(model.loop_norm_layers()[2][0].weight.grad)


def test_tiled_native_read_preserves_slot_xy_and_ownership():
    torch.set_num_threads(2)
    base, model, config = models()
    model.eval()
    with torch.no_grad():
        model.point_logits.bias.fill_(.5)
        model.score_refiner.output.bias.fill_(.25)
    image = Image.new("RGB", (70, 21), (50, 120, 75))
    evaluation = config | dict(tile_size=32, tile_overlap=8, precision="fp32")
    native = []
    outputs, _ = predict_image_depth(model, image, evaluation, CPU, export_identity=True, native_final=native)
    final = outputs["final"]
    assert set(outputs) == {"stage1", "early", "stage3", "final"}
    assert len(native) == 1 and len(final.tiles) > 1 and len(final.candidates) > 0
    raw = native[0]
    np.testing.assert_array_equal(final.candidate_ids, raw.candidate_ids)
    np.testing.assert_array_equal(final.owned, raw.owned)
    np.testing.assert_array_equal(final.candidates[:, :2], raw.candidates[:, :2])
    assert (final.candidates[:, 2] > raw.candidates[:, 2]).all()
    np.testing.assert_array_equal(predict_image(model, image, evaluation, CPU).candidates, final.candidates)
    with pytest.raises(ValueError, match="requires an LCSR"):
        predict_image_depth(base.eval(), image, evaluation, CPU, native_final=[])


def test_opt_in_state_and_optimizer_ema_guards(tmp_path):
    base, model, config = models()
    path = tmp_path / "config.json"
    for flag in (False, 1):
        path.write_text(json.dumps(config | dict(lcsr=flag)))
        if flag is False:
            assert "lcsr" not in read_config(path)
        else:
            with pytest.raises(ValueError, match="LCSR"):
                read_config(path)
    with pytest.raises(ValueError, match="two-slot"):
        make_model(config | dict(slots=3), initialize=False)
    duplicate = make_model(config, initialize=False)
    duplicate.load_state_dict(model.state_dict())
    with pytest.raises(RuntimeError, match="score_refiner"):
        duplicate.load_state_dict(base.state_dict())
    with pytest.raises(RuntimeError, match="score_refiner"):
        base.load_state_dict(model.state_dict())
    optimizer = optimizer_for(model, config)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    named = dict(model.named_parameters())
    assert len(parameters) == len(named) == len({id(p) for p in parameters})
    assert {id(p) for p in parameters} == {id(p) for p in named.values()}
    assert sum(p.numel() for n, p in named.items() if n.startswith("score_refiner.")) == 65
    ema = ParameterEMA(model, config["ema_decay"])
    assert all(p.dtype == torch.float32 for p in ema.shadow.values())
    assert ema.shadow.keys() == named.keys()
    old_ema = ParameterEMA(base, config["ema_decay"])
    with pytest.raises(ValueError, match="parameter names"):
        ema.load_state_dict(old_ema.state_dict(), expected_step=0)
    bn = model.p2[1].running_mean
    with ema.use_shadow():
        assert model.p2[1].running_mean is bn
    assert not optimizer.state and ema.step == 0


@pytest.mark.parametrize("lcsr", [False, True])
def test_resume_rejects_another_score_head_before_any_update(tmp_path, monkeypatch, lcsr):
    recipe = read_config(RECIPE) | {"pretrained": False}
    baseline = {key: value for key, value in recipe.items() if key != "lcsr"}
    current, saved = (recipe, baseline) if lcsr else (baseline, recipe)
    manifest = tmp_path / "synthetic.jsonl"
    Image.new("RGB", (32, 32)).save(tmp_path / "synthetic.png")
    write_manifest(manifest, [Record(split, "fixture", split, "synthetic.png", 32, 32, [[4., 4.]])
                              for split in ("train", "val")])
    torch.save({"config": saved, "data_sha256": file_sha(manifest),
                "git_commit": provenance(current, CPU, manifest)["git_commit"]}, tmp_path / "last.pt")

    def refuse_step(*args, **kwargs):
        pytest.fail("resume mismatch must stop before any optimizer update")

    monkeypatch.setattr(torch.optim.AdamW, "step", refuse_step)
    with pytest.raises(ValueError, match="resume requires matching"):
        fit(current, manifest, tmp_path, CPU, resume=True)
