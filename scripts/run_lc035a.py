"""Freeze the reviewed LC-035A MDC-64 run and dispatch exactly one arm."""

import argparse
from pathlib import Path
import subprocess

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.model.mdc import MDC64, TELEMETRY_FIELDS
from scripts.prepare_lc007i import exposure
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import weight_binding
from scripts.run_lc033a import prior_mass, train
from scripts.run_lc034a import archive


BASE = "59d9cd072308534e343a8785bcf71156a56979b6"
RECOVERY = Path("reports/LC-033A")
EARLIER = Path("reports/LC-032A")
BACKGROUND = Path("reports/LC-034A")
DEST = Path("reports/LC-035A")
FREEZE = DEST / "freeze.json"
ARM = "BD-RC64"
CAP = 18000
SOURCES = ("scripts/run_lc035a.py", "scripts/eval_lc035a.py", "scripts/run_lc033a.py", "scripts/run_lc034a.py",
           "scripts/eval_lc033a.py", "scripts/eval_lc034a.py", "scripts/run_lc021a.py",
           "src/loopcrowd/training.py", "src/loopcrowd/experiment.py", "src/loopcrowd/model/mdc.py",
           "src/loopcrowd/model/__init__.py", "src/loopcrowd/density_regression.py", "src/loopcrowd/inference.py")


def initialization(plan, cfg):
    seed_all(42)
    baseline = make_model(plan["config"], initialize=True).eval()
    rng = torch.random.get_rng_state()
    seed_all(42)
    model = make_model(cfg, initialize=True).eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    old, new = baseline.state_dict(), model.state_dict()
    assert state_sha(baseline) == plan["initial_sha256"]
    assert old.keys() == {k for k in new if not k.startswith("density_mdc.")}
    assert all(torch.equal(old[k], new[k]) for k in old)
    assert torch.count_nonzero(model.density.weight) == 0
    mdc = model.density_mdc
    convolutions = [layer for layer in mdc.modules() if isinstance(layer, torch.nn.Conv2d)]
    n_first = sum(192 * 64 * k*k for k in (1, 3, 5))
    n_dilated, n_shortcut = 3*64*64*3*3, 192*192
    n_bn = 2*(6*64+192)
    n_conv = n_first + n_dilated + n_shortcut
    assert len(convolutions) == 7 and sum(layer.weight.numel() for layer in convolutions) == n_conv == 577536
    assert all(torch.count_nonzero(layer.weight) > 0 for layer in convolutions)
    added = n_conv + n_bn
    params = sum(p.numel() for p in model.parameters())
    assert sum(p.numel() for p in mdc.parameters()) == added == 578688 and params == 2216193
    x = torch.zeros(1, 3, 512, 512)
    final = forward_costs(model, x)
    midpoint = forward_costs(model, x, depth_midpoint=True)
    four = forward_costs(model, x, depth_staged=True)
    delta = 2 * n_conv * 128*128
    assert final["dense_flops"] == plan["final_only"]["dense_flops"] + delta == 59288895488
    assert midpoint["dense_flops"] == plan["training_midpoint_final"]["dense_flops"] + 2*delta
    assert four["dense_flops"] == plan["all_four_readouts"]["dense_flops"] + 4*delta
    with torch.inference_mode():
        samples = torch.randn(2, 3, 65, 79)
        for bf16 in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                assert torch.equal(model(samples)["density"], baseline(samples)["density"])
    accounting = {"first_convs": n_first, "dilated_convs": n_dilated, "shortcut_conv": n_shortcut,
                  "affine_bn": n_bn, "terminal_projection": 193, "head": added + 193, "added": added,
                  "full_model": params, "nominal_final512": final["dense_flops"],
                  "added_final512": delta, "shortcut_additions_final512": 192*128*128,
                  "added_midpoint_plus_final_crop768": 4*n_conv*192*192, "bd_r_state": state_sha(baseline),
                  "mdc_state": state_sha(mdc)}
    arm = plan | {"config": cfg, "config_sha256": json_digest(cfg), "initial_sha256": state_sha(model),
                  "parameters": params, "final_only": final, "training_midpoint_final": midpoint, "all_four_readouts": four}
    return arm, accounting


def memory_gate():
    smi = "/usr/lib/wsl/lib/nvidia-smi"
    device = subprocess.check_output([smi, "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()
    active = subprocess.check_output([smi, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    assert len(device) == 1 and "RTX 3090" in device[0] and not active, "GPU unavailable or occupied"
    free = int(device[0].rsplit(",", 1)[1]) * 2**20
    baseline = read(RECOVERY / "training/sealed.json")["BD-R"]["peak_reserved_bytes"]
    # Conservative activation allowance for both readouts plus 3 GiB of extra workspace.
    elements = 8*192*192
    estimate = baseline + 2*8*elements*(6*64 + 3*192) + 3*2**30
    assert free >= 12*2**30 and free > estimate, "insufficient preflight memory for MDC-64"
    return {"free_bytes": free, "BD-R_reserved_bytes": baseline, "conservative_estimate_bytes": estimate}


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    assert not git("status", "--porcelain") and not FREEZE.exists()
    old = read(RECOVERY / "freeze.json")
    assert weight_binding() == old["weights"]
    manifest = Path(old["inputs"]) / "train.jsonl"
    assert evidence_ref(manifest) == old["derived_manifest"] and evidence_ref(EARLIER / "assets.json") == old["assets"]
    records = read_manifest(manifest, preserve_order=True)
    assert len(records) == 3109 and all(r.split == "train" and r.dataset == "nwpu_crowd" for r in records)
    plan = old["plans"]["BD-R"]
    base = plan["config"]
    assert "density_background" not in base and base["density_initial_bias"] == -6.437008363206203
    assert list(exposure(records, manifest.parent, base, expected_steps=389, expected_warmup=1556)) == old["train_exposure"]
    prior = prior_mass(records, base, manifest.parent)
    assert all(old["prior"][k] == v for k, v in prior.items())
    arm, accounting = initialization(plan, base | {"density_mdc": MDC64})
    memory = memory_gate()
    write_json(DEST / "architecture.json", accounting)
    (DEST / "diagnosis.md").write_text(
        "# LC-035A · MDC-64 scope and diagnosis\n\n"
        "CCTrans Figure 1 and the regression head description specify three convolutional columns with subsequent dilation, "
        "BN and ReLU, concatenation, a shortcut and final 1×1 regression. MDC-64 uses our fixed 64-channel widths and 3×3 second kernels, "
        "alongside the original stride-four BD-R fusion. [CCTrans v1](https://arxiv.org/pdf/2109.14483v1).\n\n"
        "BD-R recovered counting overall while averaging 35.4566 predicted people on zero-GT public development images. "
        "BD-RB reduced this to 28.3455 and missed the practical jointly registered criteria. This experiment uses the BD-R prior and loss. "
        "Improved spatial density from the new head is a prospective hypothesis. The run has no equal-parameter single-scale control.\n\n"
        "The adaptation adds 578,688 parameters (35.34%) and 18,924,699,648 nominal final-512 FLOPs (46.88%). "
        "The latter excludes BN, ReLU, shortcut addition and traffic. See [operator accounting](architecture.json).\n",
        encoding="utf-8", newline="\n")
    for control in (RECOVERY, EARLIER, BACKGROUND):
        ledger = read(control / "evidence.json")
        assert ledger["status"] == "READY_FOR_REVIEW"
    payload = {k: old[k] for k in ("inputs", "assets", "derived_manifest", "weights", "density_tertiles", "train_exposure", "prior")}
    payload |= {"issue": 125, "base": BASE, "implementation_commit": revision, "torch": torch.__version__, "tests": evidence_ref(tests),
                "plans": {ARM: arm}, "order": [ARM], "sources": {n: evidence_ref(Path(n)) for n in SOURCES},
                "control_archive": evidence_ref(RECOVERY / "evidence.json"), "secondary_archive": evidence_ref(EARLIER / "evidence.json"),
                "background_archive": evidence_ref(BACKGROUND / "evidence.json"), "architecture": accounting, "memory_gate": memory,
                "max_updates": 31120, "budget_seconds": CAP, "validation_model_images": 500, "hidden_test_model_images": 0,
                "thresholds": {"e40_mass_ratio": .60, "e80_mass_ratio": .80, "empty_mean": 35.456636914209,
                               "mae": 114.65843876603287, "rmse": 545.8713497857701, "positive_mae": 120.61986471186908},
                "strict_gates": ["empty_mean", "mae", "rmse"],
                "stretch": {"mae": 107.88442574319392, "empty_mean": 10., "dense_mae": 4239.514786940113},
                "comparison_limitation": "The experiment cannot distinguish multi-scale receptive fields from added capacity without an equal-parameter single-scale control."}
    write_json(FREEZE, payload)
    print("Sealed MDC-64 topology, original train trajectory and preregistered development criteria.", flush=True)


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
        archive(args.run, destination=DEST, arm=ARM, extra_fields=TELEMETRY_FIELDS)
