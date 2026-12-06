"""CPU seal, single-arm execution and compact training archive for LC-033A."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.crops import crop_points
from loopcrowd.data import TrainingCrops
from loopcrowd.density_regression import RECOVERY, RECOVERY_FIELDS, density_loss
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from scripts.archive_lc014a import table
from scripts.prepare_lc007i import exposure
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, run_arms
from scripts.run_lc026a import archive_training
from scripts.run_lc032a import bound


BASE = "f5d647af56851831ba472b56c3163ed125604a5d"
PREV = Path("reports/LC-032A")
DEST = Path("reports/LC-033A")
FREEZE = DEST / "freeze.json"
ARM = "BD-R"
CAP = 12000
UPDATES = 31120
EPOCHS = (10, 20, 40, 60, 80)
SOURCES = ("scripts/run_lc033a.py", "scripts/eval_lc033a.py", "src/loopcrowd/training.py",
           "src/loopcrowd/experiment.py", "src/loopcrowd/density_regression.py", "src/loopcrowd/data.py",
           "src/loopcrowd/model/__init__.py", "src/loopcrowd/inference.py")


def prior_mass(records, cfg, manifest_dir):
    crops = TrainingCrops(records, manifest_dir, cfg, 1)
    cells = heads = empty = padded = pixels = 0
    smallest = None
    for r in records:
        pts = np.asarray(r.points, dtype=np.float64).reshape(-1, 2)
        x, y = crops.origin(r, pts)
        width, height = min(crops.size, r.image_width - x), min(crops.size, r.image_height - y)
        count = len(crop_points(pts, x, y, crops.size))
        valid = ((width + 3) // 4) * ((height + 3) // 4)
        cells += valid
        heads += count
        pixels += width * height
        empty += count == 0
        padded += (width, height) != (768, 768)
        if smallest is None or valid < smallest["cells"]:
            smallest = {"width": width, "height": height, "cells": valid}
    rho = heads / cells
    assert math.isfinite(rho) and rho > 0
    bias = rho + math.log(-math.expm1(-rho))
    return {"heads": heads, "cells": cells, "pixels": pixels, "empty_crops": empty, "padded_crops": padded,
            "smallest_valid_crop": smallest, "rho": rho, "initial_bias": bias}


def diagnostic(prior, old_bias, cfg):
    rows = []
    for init, bias in (("legacy", old_bias), ("prior", prior["initial_bias"])):
        for loss_name in ("legacy", "log1p"):
            for n, w, h in ((0, 768, 768), (1, 65, 153), (58, 768, 768), (500, 313, 603), (5000, 768, 768)):
                for situation, logit in (("init", bias), ("low", -25.), ("near_zero", -100.)):
                    logits = torch.full((1, 1, (h + 3)//4 + 2, (w + 3)//4 + 3), logit, requires_grad=True)
                    valid = torch.zeros_like(logits, dtype=torch.bool)
                    valid[:, :, : (h+3)//4, : (w+3)//4] = True
                    truth = torch.where(valid, float(n) / valid.sum(), 0.)
                    target = {"valid": valid, "gaussian_density": truth, "heads": truth.new_tensor([n])}
                    diag = {}
                    loss = density_loss(torch.nn.functional.softplus(logits), target, "final", diag, log_count=loss_name == "log1p")
                    grad, = torch.autograd.grad(loss, logits)
                    actual = float(diag["density_final_predicted_mass"])
                    expected = float(diag["density_final_target_mass"])
                    delta = math.log1p(actual) - math.log1p(expected) if loss_name == "log1p" else (actual - expected) / max(1., expected)
                    count_ref = .5 * delta**2 if abs(delta) < 1 else abs(delta) - .5
                    assert math.isclose(float(diag["density_final_count"]), count_ref, abs_tol=1e-6, rel_tol=3e-5)
                    assert torch.isfinite(grad).all() and torch.count_nonzero(grad[~valid]) == 0
                    rows.append({"initialization": init, "loss": loss_name, "case": situation, "width": w, "height": h,
                                 "gt": n, "predicted": actual, "spatial": float(diag["density_final_map"]),
                                 "count": float(diag["density_final_count"]), "signed_total_logit_grad": float(grad.sum())})

    gradients = []
    for log_count in (False, True):
        for dtype in ("fp32", "bf16"):
            for weight_value in (0., .001):
                seed_all(42)
                model = make_model(cfg, initialize=False).eval()
                torch.nn.init.constant_(model.density.bias, -math.log(256 / .32))
                torch.nn.init.constant_(model.density.weight, weight_value)
                image = torch.randn(1, 3, 64, 64)
                valid = torch.ones(1, 1, 16, 16, dtype=torch.bool)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == "bf16"):
                    pred = model(image)["density"]
                    diff = (torch.log1p(pred.sum()) - math.log1p(58.)) if log_count else (pred.sum() - 58.) / 58.
                    loss = torch.nn.functional.smooth_l1_loss(diff, torch.zeros_like(diff))
                grads = torch.autograd.grad(loss, (model.density.bias, model.density.weight, model.p2[0].weight))
                assert all(torch.isfinite(g).all() for g in grads) and float(grads[0].sum()) < 0
                gradients.append({"loss": "log1p" if log_count else "legacy", "precision": dtype,
                                  "head_test_weight": weight_value, "target": 58., "predicted": float(pred.sum().detach()),
                                  "signed_bias_grad": float(grads[0].sum()), "weight_grad_norm": float(grads[1].norm()),
                                  "backbone_grad_norm": float(grads[2].norm())})
    table(DEST / "synthetic_factorial.csv", rows)
    table(DEST / "synthetic_gradient.csv", gradients)


def initials(cfg, prior, old_plan):
    seed_all(42)
    old = make_model(old_plan["config"], initialize=True).eval()
    rng = torch.random.get_rng_state()
    seed_all(42)
    model = make_model(cfg, initialize=True).eval()
    assert torch.equal(rng, torch.random.get_rng_state()) and state_sha(old) == old_plan["initial_sha256"]
    old_state, new_state = old.state_dict(), model.state_dict()
    assert old_state.keys() == new_state.keys()
    assert [k for k in old_state if not torch.equal(old_state[k], new_state[k])] == ["density.bias"]
    assert torch.count_nonzero(model.density.weight) == 0
    flops = forward_costs(model, torch.zeros(1, 3, 512, 512))
    assert flops == old_plan["final_only"] and flops["dense_flops"] == 40364195840
    assert sum(p.numel() for p in model.parameters()) == 1637505
    for label, net in (("old", old), ("new", model)):
        bias = float(net.density.bias.detach())
        mass = float(torch.nn.functional.softplus(net.density.bias.detach()).item())
        autocast_bias = net.density.bias.detach().to(torch.bfloat16).float()
        bf_mass = float(torch.nn.functional.softplus(autocast_bias).item())
        prior[label] = {"bias": bias, "fp32_full": mass * 192**2, "bf16_full": bf_mass * 192**2,
                        "fp32_smallest": mass * prior["smallest_valid_crop"]["cells"],
                        "bf16_smallest": bf_mass * prior["smallest_valid_crop"]["cells"]}
    return old_plan | {"config": cfg, "config_sha256": json_digest(cfg), "initial_sha256": state_sha(model)}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def diagnosis(prior):
    old = read_csv(PREV / "training/epochs.csv")
    val = read_csv(PREV / "val_metrics.csv")
    lines = ["# LC-033A · Archived failure and CPU diagnosis", "",
             "LC-032A reports show early near-zero BD count mass despite positive targets. Initial overcount and weak recovery gradients at tiny mass are hypotheses. The two proposed changes are evaluated jointly.", "",
             "| Arm | Epoch | Target mean mass | Predicted mean mass |", "| --- | ---: | ---: | ---: |"]
    for item in old:
        if int(item["epoch"]) in EPOCHS:
            lines.append(f"| {item['arm']} | {item['epoch']} | {float(item['density_final_target_mass']):.3f} | "
                         f"{float(item['density_final_predicted_mass']):.3f} |")
    bd = next(r for r in val if r["arm"] == "BD" and r["group"] == "all")
    dense = next(r for r in val if r["arm"] == "BD" and r["group"] == ">5000")
    lines += ["", f"Historical BD development validation MAE {float(bd['mae']):.4f}, RMSE {float(bd['rmse']):.4f}, "
              f"bias {float(bd['bias']):.4f}. Its {dense['n']} highest-density images contribute "
              f"{float(dense['sse'])/float(bd['sse']):.2%} of SSE.", "",
              f"E1 train-only prior uses {prior['heads']:,} heads over {prior['cells']:,} valid cells "
              f"({prior['empty_crops']} empty and {prior['padded_crops']} padded crops). "
              f"FP32 initial full-crop count changes from {prior['old']['fp32_full']:.3f} to {prior['new']['fp32_full']:.3f}.",
              "See the [synthetic factorial](synthetic_factorial.csv) and [gradient probes](synthetic_gradient.csv). "
              "The FP32 and BF16 probes use no optimizer updates or real-image forwards. Numerically underflowed softplus provides no assured recovery gradient."]
    (DEST / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    assert not git("status", "--porcelain") and not FREEZE.exists()
    old = read(PREV / "freeze.json")
    manifest = Path(old["inputs"]) / "train.jsonl"
    assert evidence_ref(manifest) == old["derived_manifest"] and evidence_ref(PREV / "assets.json") == old["assets"]
    records = read_manifest(manifest, preserve_order=True)
    assert len(records) == 3109 and all(r.dataset == "nwpu_crowd" and r.split == "train" for r in records)
    old_plan = old["plans"]["BD"]
    observed = list(exposure(records, manifest.parent, old_plan["config"], expected_steps=389, expected_warmup=1556))
    assert observed == old["train_exposure"]
    prior = prior_mass(records, old_plan["config"], manifest.parent)
    assert (prior["heads"], prior["pixels"]) == (observed[0]["sampled_gt"], observed[0]["valid_crop_pixels"])
    cfg = old_plan["config"] | {"density_recovery": RECOVERY, "density_initial_bias": prior["initial_bias"]}
    plan = initials(cfg, prior, old_plan)
    diagnostic(prior, prior["old"]["bias"], cfg)
    diagnosis(prior)
    frozen = {k: old[k] for k in ("inputs", "assets", "derived_manifest", "weights", "density_tertiles")}
    frozen |= {"issue": 121, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
               "tests": evidence_ref(tests), "plans": {ARM: plan}, "order": [ARM], "train_exposure": observed,
               "prior": prior, "sources": {n: evidence_ref(Path(n)) for n in SOURCES},
               "control_archive": evidence_ref(PREV / "evidence.json"), "budget_seconds": CAP,
               "max_updates": UPDATES, "validation_model_images": 500, "hidden_test_model_images": 0}
    write_json(FREEZE, frozen)
    print("Frozen single BD-R with exact NWPU trajectories and a train-only density prior.", flush=True)


def train(run, *, freeze_path=FREEZE, arm=ARM, cap=CAP):
    frozen = read(freeze_path)
    manifest, commit, _ = bound(frozen, ("train",))
    (run / "budget.start").write_text(str(perf_counter()) + "\n", encoding="ascii")
    run_arms(run, frozen, commit, derived=manifest, arms=(arm,), train_images=3109,
             dataset="nwpu_crowd", min_gib=12, freeze_path=freeze_path, budget_seconds=cap)


def archive_train(run, *, destination=DEST, arm=ARM, fields=RECOVERY_FIELDS):
    archive_training(run, destination=destination, train_images=3109, arms=(arm,))
    path = run / "training" / arm / "history.json"
    if not path.is_file():
        return
    rows = []
    for epoch in read(path):
        values = np.asarray(epoch["density_recovery_updates"])
        assert values.shape == (389, len(fields)) and np.isfinite(values).all()
        for i, update in enumerate(values, 1):
            rows.append({"epoch": epoch["epoch"], "batch": i, **dict(zip(fields, update, strict=True))})
    if rows:
        table(destination / "training/recovery_updates.csv", rows)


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
        train(args.run)
    else:
        archive_train(args.run)
