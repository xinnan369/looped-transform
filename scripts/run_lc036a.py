"""Seal the single-variable MDC GroupNorm run and dispatch the frozen trajectory."""

import argparse
from pathlib import Path
import subprocess

import torch
from torch import nn

from loopcrowd.calibration import json_digest
from loopcrowd.density_regression import BACKGROUND_FIELDS
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.model.mdc import GN_FIELDS, MDC64_GN
from loopcrowd.training import optimizer_for
from scripts.analysis_lc036a import ARM, MDC, PRIMARY, controls, freeze_limits
from scripts.prepare_lc007i import exposure
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import weight_binding
from scripts.run_lc033a import prior_mass, train
from scripts.run_lc034a import archive


BASE = "dc6f8c7d19e3ecd4defdafbf10f78b61582a9e86"
DEST = Path("reports/LC-036A")
FREEZE = DEST / "freeze.json"
CAP = 18000
SOURCES = ("scripts/run_lc036a.py", "scripts/eval_lc036a.py", "scripts/analysis_lc036a.py",
           "scripts/run_lc033a.py", "scripts/run_lc034a.py", "scripts/eval_lc033a.py",
           "src/loopcrowd/model/mdc.py", "src/loopcrowd/model/__init__.py", "src/loopcrowd/experiment.py",
           "src/loopcrowd/density_regression.py", "src/loopcrowd/training.py", "src/loopcrowd/inference.py")


def compare_initialized(base_plan, config):
    seed_all(42)
    baseline = make_model(base_plan["config"], initialize=True).eval()
    rng = torch.random.get_rng_state()
    seed_all(42)
    model = make_model(config, initialize=True).eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert state_sha(baseline) == base_plan["initial_sha256"]
    old, new = baseline.state_dict(), model.state_dict()
    bn = {name for name, layer in baseline.density_mdc.named_modules() if isinstance(layer, nn.BatchNorm2d)}
    gn = {name: layer for name, layer in model.density_mdc.named_modules() if isinstance(layer, nn.GroupNorm)}
    assert len(bn) == 7 and bn == gn.keys()
    assert sorted((v.num_groups, v.num_channels) for v in gn.values()) == [(8, 64)] * 6 + [(24, 192)]
    assert all(v.affine and v.eps == 1e-5 for v in gn.values())
    removed = {f"density_mdc.{p}.{k}" for p in bn for k in ("running_mean", "running_var", "num_batches_tracked")}
    assert old.keys() - new.keys() == removed and not (new.keys() - old.keys())
    assert all(torch.equal(t, old[k]) for k, t in new.items())
    assert torch.count_nonzero(model.density.weight) == 0
    params = list(model.parameters())
    n_params = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    old_trainable = sum(p.numel() for p in baseline.parameters() if p.requires_grad)
    assert n_params == trainable == old_trainable == 2216193
    optimizer = optimizer_for(model, config)
    covered = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert len(covered) == len(set(covered)) and set(covered) == {id(p) for p in params if p.requires_grad}
    assert not optimizer.state
    final = forward_costs(model, torch.zeros(1, 3, 512, 512))
    assert final == base_plan["final_only"] and final["dense_flops"] == 59288895488
    with torch.inference_mode():
        x = torch.randn(2, 3, 65, 79)
        for amp in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                assert torch.equal(baseline(x)["density"], model(x)["density"])
    plan = base_plan | {"config": config, "config_sha256": json_digest(config), "initial_sha256": state_sha(model),
                        "parameters": n_params, "trainable_parameters": trainable}
    proof = {"original_trainable_parameters": old_trainable, "new_trainable_parameters": trainable,
             "optimizer_parameter_tensors": len(covered), "removed_bn_buffers": sorted(removed),
             "nominal_final512_conv_flops": final["dense_flops"], "nominal_shortcut_adds_512": 3145728,
             "main_rng_unchanged": True, "all_common_state_exact": True}
    return plan, proof


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    assert not git("status", "--porcelain") and not FREEZE.exists()
    old = read(MDC / "freeze.json")
    base_plan = old["plans"][PRIMARY]
    previous = read(MDC / "evidence.json")
    assert previous["status"] == "READY_FOR_REVIEW"
    for name in ("freeze.json", "architecture.json", "training/sealed.json"):
        assert evidence_ref(MDC / name) == previous["files"][name]
    assert weight_binding() == old["weights"]
    inputs = Path(old["inputs"])
    asset = Path("reports/LC-032A/assets.json")
    manifest = inputs / "train.jsonl"
    assert evidence_ref(manifest) == old["derived_manifest"] and evidence_ref(asset) == old["assets"]
    records = read_manifest(manifest, preserve_order=True)
    assert len(records) == 3109 and all(r.split == "train" and r.dataset == "nwpu_crowd" for r in records)
    assert list(exposure(records, manifest.parent, base_plan["config"], expected_steps=389,
                         expected_warmup=1556)) == old["train_exposure"]
    assert all(old["prior"][k] == v for k,v in prior_mass(records, base_plan["config"], manifest.parent).items())
    assert base_plan["config"]["density_initial_bias"] == old["prior"]["initial_bias"] == -6.437008363206203
    arm, proof = compare_initialized(base_plan, base_plan["config"] | {"density_mdc": MDC64_GN})
    assert base_plan["trainable_parameters"] == 1637505
    seal = read(MDC / "training/sealed.json")[PRIMARY]
    assert seal["parameters"] == read(MDC / "architecture.json")["full_model"] == proof["original_trainable_parameters"]
    registered = {"control_archive": evidence_ref(Path("reports/LC-033A/evidence.json")),
                  "secondary_archive": evidence_ref(Path("reports/LC-032A/evidence.json")),
                  "background_archive": evidence_ref(Path("reports/LC-034A/evidence.json")),
                  "mdc_archive": evidence_ref(MDC / "evidence.json")}
    ids = [(r["id"], r["original_gt"]) for r in read(asset)["records"]["val"]]
    limits, stronger, stretch, measures = freeze_limits(controls(registered, ids))
    write_json(DEST / "control_metrics.json", measures)
    smi = "/usr/lib/wsl/lib/nvidia-smi"
    gpu = subprocess.check_output([smi, "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True).strip()
    busy = subprocess.check_output([smi, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    free = int(gpu.rsplit(",", 1)[1]) * 2**20
    assert "RTX 3090" in gpu and not busy and free >= 12*2**30 and free > seal["peak_reserved_bytes"] + 2**30
    (DEST / "lc035a_archival_correction.md").write_text(
        "# Archival correction · LC-035A trainable parameters\n\n"
        "The reviewed LC-035A freeze at dc6f8c7 records 1,637,505 in plans.BD-RC64.trainable_parameters. "
        "The correct number is 2,216,193. The original entry retained the BD-R count when building the MDC plan. "
        "The reviewed LC-035A architecture accounting and sealed training manifest both record 2,216,193 total parameters. "
        "Reconstructing its original configuration and summing parameters with requires_grad independently yields 2,216,193.\n\n"
        f"Original freeze SHA-256: {evidence_ref(MDC / 'freeze.json')['sha256']}. "
        "This note records the correction alongside the LC-036A run. The historical freeze remains the original execution record. "
        "LC-036A explicitly records the computed trainable count and audits optimizer coverage.\n",
        encoding="utf-8", newline="\n")
    (DEST / "diagnosis.md").write_text(
        "# LC-036A · High-count diagnosis\n\n"
        f"On the 90 public development images with GT >500, MDC64 MAE was {measures[PRIMARY]['high']['mae']:.4f}, "
        f"RMSE {measures[PRIMARY]['high']['rmse']:.4f}, and predicted-to-true mass ratio {measures[PRIMARY]['high']['mass_ratio']:.4f}. "
        f"These images contributed {measures[PRIMARY]['high']['sse_share']:.3%} of overall SSE. "
        f"The 410 remaining images had MAE {measures[PRIMARY]['low']['mae']:.4f}.\n\n"
        "Seven shared MDC BN stages each accumulated 62,240 batch updates across the two readouts. Batch composition, depth and deployment statistics "
        "are plausible factors. GroupNorm also removes some amplitude information and uses padded features in its spatial statistics. "
        "The run tests the normalization package with a fixed loss and topology. >500 describes image count, independently of image area. "
        "Training crop groups and validation image groups are evaluated separately.\n\n"
        "[Verified archived controls](control_metrics.json) · [LC-035A metadata correction](lc035a_archival_correction.md)\n",
        encoding="utf-8", newline="\n")
    frozen = {k: old[k] for k in ("inputs", "assets", "derived_manifest", "weights", "density_tertiles", "train_exposure", "prior")}
    frozen |= registered | {"issue": 127, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
              "tests": evidence_ref(tests), "plans": {ARM: arm}, "order": [ARM], "initialization": proof,
              "sources": {name: evidence_ref(Path(name)) for name in SOURCES},
              "thresholds": limits, "stronger": stronger, "stretch": stretch, "gpu_preflight_free_bytes": free,
              "budget_seconds": CAP, "max_updates": 31120, "validation_model_images": 500, "hidden_test_model_images": 0}
    write_json(FREEZE, frozen)
    print("Sealed MDC64 GN-only initialization, high/low cohorts, metrics and crop trajectories.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "archive"))
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze(args.tests)
    elif args.phase == "train":
        train(args.run, freeze_path=FREEZE, arm=ARM, cap=CAP)
    else:
        archive(args.run, destination=DEST, arm=ARM, extra_fields=BACKGROUND_FIELDS + GN_FIELDS)
