"""Seal the single BD-RB repair and reuse the frozen NWPU training runner."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from loopcrowd.calibration import json_digest
from loopcrowd.density_regression import BACKGROUND, BACKGROUND_FIELDS, RECOVERY_FIELDS, RECOVERY_GROUPS, empty_count_residual
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from scripts.archive_lc014a import table
from scripts.prepare_lc007i import exposure
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import weight_binding
from scripts.run_lc033a import archive_train, prior_mass, read_csv, train


BASE = "3f29bd189c8d28e1ce2aeebdf23f08837761a8a4"
PREV = Path("reports/LC-033A")
DEST = Path("reports/LC-034A")
FREEZE = DEST / "freeze.json"
ARM = "BD-RB"
SOURCES = ("scripts/run_lc034a.py", "scripts/eval_lc034a.py", "scripts/run_lc033a.py",
           "scripts/eval_lc033a.py", "src/loopcrowd/training.py", "src/loopcrowd/experiment.py",
           "src/loopcrowd/density_regression.py", "src/loopcrowd/data.py",
           "src/loopcrowd/model/__init__.py", "src/loopcrowd/inference.py")
MASS_CASES = (0., .01, .32, 1., 2., 10., 35., 60., 100., 637., 5000.)


def gradient_proof():
    rows = []
    for mass in MASS_CASES:
        p = torch.tensor(mass, dtype=torch.float32, requires_grad=True)
        residual = empty_count_residual(p)
        loss = F.smooth_l1_loss(residual, torch.zeros_like(p))
        grad, = torch.autograd.grad(loss, p)
        expected = min(2 * mass / (math.sqrt(1 + mass) + 1), 1) / math.sqrt(1 + mass)
        assert math.isclose(grad.item(), expected, rel_tol=3e-7, abs_tol=1e-8)
        log = min(math.log1p(mass), 1) / (1 + mass)
        original = min(mass, 1)
        if mass >= 2:
            assert log < grad.item() < original
        rows.append({"predicted_mass": mass, "residual": residual.item(), "count_loss": loss.item(),
                     "derivative_reference": expected, "BD-RB_autograd": grad.item(),
                     "BD-R_derivative": log, "BD_derivative": original})
    return rows


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    assert not git("status", "--porcelain") and not FREEZE.exists()
    old = read(PREV / "freeze.json")
    evidence = read(PREV / "evidence.json")
    assert evidence["status"] == "READY_FOR_REVIEW" and weight_binding() == old["weights"]
    for filename in ("freeze.json", "validation.csv", "inference/per_image.csv"):
        assert evidence_ref(PREV / filename) == evidence["files"][filename]
    assert evidence_ref(Path("reports/LC-032A/assets.json")) == old["assets"]
    old_rows = read_csv(PREV / "inference/per_image.csv")
    positive = [abs(float(r["predicted"]) - int(r["original_gt"])) for r in old_rows if int(r["original_gt"]) > 0]
    assert len(old_rows) == len({r["id"] for r in old_rows}) == 500 and len(positive) == 465
    positive_mae = float(np.mean(positive))
    manifest = Path(old["inputs"]) / "train.jsonl"
    assert evidence_ref(manifest) == old["derived_manifest"]
    records = read_manifest(manifest, preserve_order=True)
    assert len(records) == 3109 and all(r.split == "train" and r.dataset == "nwpu_crowd" for r in records)
    plan = old["plans"]["BD-R"]
    baseline = plan["config"]
    config = baseline | {"density_background": BACKGROUND}
    assert baseline["density_initial_bias"] == old["prior"]["initial_bias"] == -6.437008363206203
    prior = prior_mass(records, baseline, manifest.parent)
    assert all(prior[k] == old["prior"][k] for k in prior)
    assert list(exposure(records, manifest.parent, baseline, expected_steps=389, expected_warmup=1556)) == old["train_exposure"]
    seed_all(42)
    prior_model = make_model(baseline, initialize=True).eval()
    rng = torch.random.get_rng_state()
    seed_all(42)
    model = make_model(config, initialize=True).eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert state_sha(prior_model) == state_sha(model) == plan["initial_sha256"]
    assert torch.count_nonzero(model.density.weight) == 0 and sum(p.numel() for p in model.parameters()) == 1637505
    assert forward_costs(model, torch.zeros(1, 3, 512, 512)) == plan["final_only"]
    assert plan["final_only"]["dense_flops"] == 40364195840
    with torch.inference_mode():
        sample = torch.arange(3 * 64 * 72, dtype=torch.float32).reshape(1, 3, 64, 72) / 10000.
        for bf16 in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                assert torch.equal(prior_model(sample)["density"], model(sample)["density"])
    table(DEST / "synthetic_gradient.csv", gradient_proof())

    lines = [
        "# LC-034A · Empty-crop diagnostic", "",
        "LC-033A recovered the training mass ratio but predicted a mean 35.4566 people on the 35 zero-GT development images. The total was 1240.9823, empty-image RMSE was 114.1859 and ID 3348 predicted 636.9691. Archived BD and BJ empty means were 1.7326 and 3.9634. This previously observed cohort sets the declared comparison.",
        "", "For an empty crop with predicted mass P, the new residual is 2P/(sqrt(1+P)+1). Its count-only SmoothL1 derivative is min(residual,1)/sqrt(1+P). At large mass it falls between the original BD and BD-R gradients. At P=0 it is zero. The detached prior and unchanged spatial term do not establish which intervention caused the observed training behavior.",
        "", f"The archived positive-only BD-R MAE is {positive_mae:.9f}. The allowed 5% increase sets a ceiling of {1.05*positive_mae:.9f}.",
        "", "ID 3348 is reported descriptively. No image-specific tuning, hidden-test evaluation, CPU optimizer update or real-image forward was used.",
        "", "[Synthetic count-gradient checks](synthetic_gradient.csv)",
    ]
    (DEST / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    frozen = {k: old[k] for k in ("inputs", "assets", "derived_manifest", "weights", "density_tertiles", "train_exposure", "prior")}
    frozen |= {"issue": 123, "base": BASE, "implementation_commit": revision, "torch": torch.__version__, "tests": evidence_ref(tests),
               "plans": {ARM: plan | {"config": config, "config_sha256": json_digest(config)}}, "order": [ARM],
               "sources": {name: evidence_ref(Path(name)) for name in SOURCES},
               "control_archive": evidence_ref(PREV / "evidence.json"),
               "secondary_archive": evidence_ref(Path("reports/LC-032A/evidence.json")),
               "max_updates": 31120, "budget_seconds": 12000, "validation_model_images": 500, "hidden_test_model_images": 0,
               "thresholds": {"e40_mass_ratio": .60, "e80_mass_ratio": .80, "empty_mean": 10.,
                              "mae": 114.65843876603287, "rmse": 545.8713497857701,
                              "prior_positive_mae": positive_mae, "positive_mae": positive_mae*1.05}}
    write_json(FREEZE, frozen)
    print("Sealed BD-RB initial state, original 80-epoch trajectory and predeclared gates.", flush=True)


def archive(run, *, destination=DEST, arm=ARM, extra_fields=BACKGROUND_FIELDS):
    archive_train(run, destination=destination, arm=arm, fields=RECOVERY_FIELDS + extra_fields)
    path = destination / "training/recovery_updates.csv"
    if not path.is_file():
        return
    rows = read_csv(path)
    epochs = []
    for start in range(0, len(rows), 389):
        batch = rows[start:start + 389]
        assert len(batch) == 389 and len({row["epoch"] for row in batch}) == 1
        summary = {"epoch": int(batch[0]["epoch"])}
        for stage in ("early", "final"):
            for group in RECOVERY_GROUPS:
                prefix = f"{stage}_{group}_"
                for name in ("crops", "true_mass", "predicted_mass", "count_loss_sum", "absolute_error_sum"):
                    field = prefix + name
                    if field in batch[0]:
                        summary[field] = sum(float(row[field]) for row in batch)
                n = summary[prefix + "crops"]
                if prefix + "absolute_error_sum" in summary:
                    summary[prefix + "mae"] = summary[prefix + "absolute_error_sum"] / n if n else None
        for field in ("head_bias_gradient", "head_weight_gradient_l2"):
            summary[field + "_mean"] = float(np.mean([float(row[field]) for row in batch]))
        for field in extra_fields:
            if field.startswith("mdc_"):
                summary[field + "_mean"] = float(np.mean([float(row[field]) for row in batch]))
                if field.startswith("mdc_bn"):
                    summary[field + "_end"] = float(batch[-1][field])
        epochs.append(summary)
    table(destination / "training/recovery_epochs.csv", epochs)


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
        train(args.run, freeze_path=FREEZE, arm=ARM)
    else:
        archive(args.run)
