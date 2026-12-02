"""Freeze the LC-013A pair using local assets, metadata and synthetic CPU inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, make_model, read_config, state_sha, write_json
from loopcrowd.manifest import read_manifest
from loopcrowd.model import RESNET18_FPN_SHA256, pretrained_path
from scripts.prepare_lc007i import exposure
from scripts.profile import forward_costs


ARMS = ("shared", "unshared")
MANIFEST_SHA = "de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482"
COMMON_PREFIXES = ("p2.", "p3.", "p4.", "p5.", "fpn.", "fuse.", "point_", "coordinate_update.")


def accounting(model, arm):
    result = defaultdict(lambda: {"total": 0, "trainable": 0})
    for name, parameter in model.named_parameters():
        top = name.split(".")[0]
        if top in ("p2", "p3", "p4", "p5"):
            part = "resnet18"
        elif top == "loop_norms" or (top == "blocks" and name.split(".")[2] in ("norm1", "norm2")):
            part = "layer_norm"
        elif top == "blocks":
            part = "attention_ffn"
        else:
            part = {"fpn": "fpn", "fuse": "decoder_fusion", "point_logits": "heads",
                    "point_offsets": "heads", "coordinate_update": "heads"}[top]
        result[part]["total"] += parameter.numel()
        if parameter.requires_grad:
            result[part]["trainable"] += parameter.numel()
    expected = {"resnet18": 11176512, "fpn": 517056, "layer_norm": 3072, "decoder_fusion": 442752,
                "heads": 1946, "attention_ffn": 444096 if arm == "shared" else 1776384}
    if dict(result) != {key: {"total": value, "trainable": value} for key, value in expected.items()}:
        raise ValueError(f"{arm} parameter groups differ: {dict(result)}")
    return dict(result) | {"all": {"total": sum(expected.values()), "trainable": sum(expected.values())}}


def prepare(manifest, code_commit):
    if file_sha(manifest) != MANIFEST_SHA or file_sha(pretrained_path()) != RESNET18_FPN_SHA256:
        raise ValueError("frozen manifest or local pretrained asset hash differs")
    train = read_manifest(manifest, splits=("train",))
    val = read_manifest(manifest, splits=("val",))
    if (len(train), len(val)) != (360, 40):
        raise ValueError("expected the frozen 360/40 development split")
    plans, models, initialized, trajectories = {}, {}, {}, {}
    for arm in ARMS:
        path = Path(f"configs/lc013a_{arm}.json")
        config = read_config(path)
        torch.manual_seed(config["seed"])
        model = make_model(config, initialize=True).eval()
        models[arm] = model
        initialized[arm] = torch.get_rng_state()
        trajectories[arm] = list(exposure(train, manifest.parent, config))
        tile = torch.zeros((1, 3, 512, 512))
        plans[arm] = {"config_path": str(path), "file_sha256": file_sha(path), "config_sha256": json_digest(config),
                      "parameters": accounting(model, arm), "full_initial_state_sha256": state_sha(model),
                      "common_initial_state_sha256": state_sha(model, prefixes=COMMON_PREFIXES),
                      "cost_per_512_tile": {"final_only": forward_costs(model, tile),
                                            "four_readouts": forward_costs(model, tile, depth_staged=True)}}
    shared, unshared = (models[arm] for arm in ARMS)
    if not torch.equal(*initialized.values()) or trajectories["shared"] != trajectories["unshared"]:
        raise ValueError("initial RNG or planned data trajectories differ")
    if plans["shared"]["common_initial_state_sha256"] != plans["unshared"]["common_initial_state_sha256"]:
        raise ValueError("pretrained feature extractor, FPN or common heads differ")
    if plans["shared"]["cost_per_512_tile"] != plans["unshared"]["cost_per_512_tile"]:
        raise ValueError("same-computation arms have different nominal FLOPs")
    for block, norms in zip(unshared.blocks, shared.loop_norm_layers(), strict=True):
        reference = shared.blocks[0].state_dict() | {
            f"norm{number}.{name}": tensor
            for number, norm in enumerate(norms, 1) for name, tensor in norm.state_dict().items()
        }
        torch.testing.assert_close(block.state_dict(), reference, atol=0, rtol=0)
    fixture = torch.linspace(-1, 1, 3 * 64 * 96).reshape(1, 3, 64, 96)
    with torch.inference_mode():
        outputs = [model.forward_depth_stages(fixture, diagnostic=True, native_geometry=True) for model in models.values()]
    torch.testing.assert_close(*outputs, atol=1e-7, rtol=1e-6)
    return {"code_commit": code_commit, "dataset_manifest_sha256": MANIFEST_SHA,
            "pretrained_weight": str(pretrained_path()), "pretrained_weight_sha256": RESNET18_FPN_SHA256,
            "torch": torch.__version__, "development_image_counts": {"train": len(train), "val": len(val)},
            "arms": plans, "updates_per_arm": 7200, "order": list(ARMS),
            "synthetic_stage_max_abs_difference": {
                stage: max(float((value - outputs[1][stage][key]).abs().max()) for key, value in tensors.items())
                for stage, tensors in outputs[0].items()},
            "planned_paired_exposure_sha256": json_digest(trajectories["shared"]),
            "planned_paired_exposure": trajectories["shared"],
            "cpu_only": True, "gpu_authorized": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    torch.set_num_threads(2)
    write_json(args.output, prepare(args.manifest, args.code_commit))
