"""Verify the archived model, dataset and benchmark registry for LC-037A."""

from pathlib import Path

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import state_sha
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.eval_lc021a import verified_official as shb_assets
from scripts.eval_lc022a import verified_official as sha_assets
from scripts.eval_lc028a import POINT_KEYS, deploy, parity
from scripts.eval_lc032a import labels
from scripts.nwpu_lc032a import ROOT
from scripts.profile import forward_costs
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc022a import SOURCE as SHA_SOURCE
from scripts.run_lc028a import SOURCE as SHB_SOURCE
from scripts.run_lc033a import read_csv


BASE = "60571b1e999f8d7a22bfb6dfe428e2dd993cda1b"
DEST = Path("reports/LC-037A")
FREEZE = DEST / "freeze.json"
CAP = 5400
ARMS = ("BD", "UD", "BJ", "UJ")
DATASETS = ("SHA", "SHB", "NWPU")
REPORTS = Path("reports")
SHA = REPORTS / "LC-026A"
SHB = REPORTS / "LC-028A"
NW = REPORTS / "LC-032A"
F30 = REPORTS / "LC-030A"
UD_WORKTREE = Path("../lc027a-worktree")
UD = UD_WORKTREE / "reports/LC-027A"
ZERO_WORKTREE = Path("../lc031a-worktree")
ZERO = ZERO_WORKTREE / "reports/LC-031A"
PR_REFS = {
    108: ("bb60a6c38f1d4e5a34cc055570af40cb48f3d044", SHA),
    110: ("025809ec311d7fb4cd8c1227f63ed088115eaa14", UD),
    112: ("429bd416a03d6be272607b0b9f28d7c25b409620", SHB),
    116: ("cc769b97e7a8b818fb9275050b5b6ce563a5160b", F30),
    119: ("cf4c46758208e71ff7763e52680c71d11cac0b7f", ZERO),
    120: ("f5d647af56851831ba472b56c3163ed125604a5d", NW),
}
SEALS = {
    "SHA": {"BD": (SHA, "D"), "BJ": (SHA, "J"), "UD": (UD, "UD"), "UJ": (F30 / "SHA", "UJ")},
    "SHB": {"BD": (SHB, "D"), "BJ": (SHB, "J"), "UD": (F30 / "SHB", "UD"), "UJ": (F30 / "SHB", "UJ")},
    "NWPU": {arm: (NW, arm) for arm in ARMS},
}


def reference_archive():
    out = {}
    for pr, (revision, root) in PR_REFS.items():
        if pr in (110, 119):
            tree, subset = (UD_WORKTREE, "LC-027A") if pr == 110 else (ZERO_WORKTREE, "LC-031A")
            assert git("-C", str(tree), "rev-parse", "HEAD") == revision
            assert not git("-C", str(tree), "diff", "--name-only", revision, "--", f"reports/{subset}")
        else:
            git("merge-base", "--is-ancestor", revision, BASE)
            assert not git("diff", "--name-only", revision, "--", str(root))
        out[str(pr)] = {"revision": revision, "report": str(root), "freeze": evidence_ref(root / "freeze.json"),
                        "review": "pending independent review" if pr == 110 else "bound archived source"}
    return out


def sealed_models():
    models, evidence = {}, {}
    for ds, reg in SEALS.items():
        models[ds], evidence[ds] = {}, {}
        for arm, (root, label) in reg.items():
            frozen = read(root / "freeze.json")
            meta = read(root / "training/sealed.json")[label]
            if ds != "NWPU":
                evaluation = read(root / "evaluation_freeze.json")["models"][label]
                assert evaluation["model_state_sha256"] == meta["model_state_sha256"] and evaluation["checkpoint"] == meta["checkpoint"]
            config = frozen["plans"][label]["config"]
            path = Path(meta["checkpoint_path"])
            assert path.is_file(), f"required local checkpoint missing: {path}"
            assert not {"density_recovery", "density_background", "density_mdc"} & config.keys()
            assert config["seed"] == 42 and config["epochs"] == 80 and config["tile_size"] == 512
            assert config["tile_overlap"] == 128 and config["precision"] == "bf16"
            assert config["variant"] == ("shared_4" if arm.startswith("B") else "unshared_4")
            assert config["density_regression"] == ("dual" if arm.endswith("J") else "density")
            if arm == "BJ":
                assert all(config.get(k) is True for k in ("hqr", "qp_lcu", "qpc", "loop_norm", "continuous_time"))
            endpoint = {"epoch": 80, "ema_step": {"SHA": 3040, "SHB": 4000, "NWPU": 31120}[ds]}
            model, _ = reconstruct({"path": str(path), "config_sha256": meta["config_sha256"],
                                    **meta["checkpoint"], **endpoint}, config, frozen["derived_manifest"]["sha256"],
                                   meta["training_commit"], endpoint, require_validation=False)
            assert state_sha(model) == meta["model_state_sha256"] and json_digest(config) == meta["config_sha256"]
            models[ds][arm] = model, config
            evidence[ds][arm] = meta | {"recipe": config, "freeze": evidence_ref(root / "freeze.json"),
                                      "archive_seal": evidence_ref(root / "training/sealed.json"),
                                      "archive_dir": str(root), "training_manifest": frozen["derived_manifest"]}
    return models, evidence


def make_deployments(models, *, probes=False):
    pruned, deployed = {}, {}
    x = torch.zeros(1, 3, 512, 512)
    for ds, arms in models.items():
        pruned[ds], deployed[ds] = {}, {}
        for name in ("BJ", "UJ"):
            base = "BD" if name == "BJ" else "UD"
            model, old_cfg = arms[name]
            recipe = arms[base][1]
            single = deploy(model, recipe)
            deploy_parameters = sum(p.numel() for p in single.parameters())
            assert deploy_parameters == (1637505 if name == "BJ" else 2969793)
            assert not hasattr(single, "point_logits") and single.coordinate_update is None
            facts = {"config": recipe, "config_sha256": json_digest(recipe), "source": state_sha(model),
                     "state": state_sha(single), "deploy_parameters": deploy_parameters,
                     "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                     "scored_parameters": sum(p.numel() for p in model.parameters()) if (ds, name) == ("SHA", "BJ") else deploy_parameters}
            if probes:
                assert forward_costs(single, x)["dense_flops"] == 40364195840
                full_cost = forward_costs(model, x)["dense_flops"]
                assert full_cost == 54948315136
                facts |= {"pruned_dense_flops": 40364195840, "full_dense_flops": full_cost,
                          "scored_dense_flops": full_cost if (ds, name) == ("SHA", "BJ") else 40364195840,
                          "removed": sorted(POINT_KEYS)}
                if name == "BJ":
                    facts["pruning_probes"] = parity(model, single, recipe)
                    results = []
                    with torch.inference_mode():
                        for precision in ("fp32", "bf16"):
                            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
                                sample = torch.arange(3*64*72, dtype=torch.float32).reshape(1, 3, 64, 72)/10000.
                                staged = single.forward_depth_stages(sample)
                                final = single(sample)["density"]
                                assert set(staged) == {"early", "final"} and torch.equal(staged["final"]["density"], final)
                                assert all(torch.isfinite(v["density"]).all() for v in staged.values())
                                results.append({"precision": precision, "forwards": 2, "equal": True})
                    facts["fixed_k4_probes"] = results
            pruned[ds][name] = single, recipe
            deployed[ds][name] = facts
    return pruned, deployed


def local_cohorts():
    out = {}
    for ds, verify, root, source in (("SHA", sha_assets, SHA, SHA_SOURCE), ("SHB", shb_assets, SHB, SHB_SOURCE)):
        cohort, assets = verify(source, read(root / "freeze.json"))
        out[ds] = [(r.image_id, Path(r.image_path), r.image_width, r.image_height, len(original),
                    np.asarray(r.points).reshape(-1, 2)) for r, original in cohort]
        assert all(p.is_absolute() for _, p, *_ in out[ds])
    asset = NW / "assets.json"
    assert evidence_ref(asset) == read(NW / "freeze.json")["assets"]
    ledger = read(asset)
    assert evidence_ref(ROOT / "val.txt") == ledger["splits"]["val"]
    val = ledger["records"]["val"]
    known = labels(val)
    assert all(evidence_ref(ROOT / row["path"]) == row["image"] for row in val)
    out["NWPU"] = [(r["id"], ROOT / r["path"], r["width"], r["height"], r["original_gt"], known[r["id"]]) for r in val]
    assert [len(out[k]) for k in DATASETS] == [182, 316, 500]
    return out


def historical_counts(ds):
    if ds == "NWPU":
        rows = read_csv(NW / "inference/BJ/val/per_image.csv")
        return {r["id"]: (int(r["original_gt"]), float(r["predicted"])) for r in rows}
    rows = read_csv(F30 / ds / "results/per_image.csv")
    return {r["image_id"]: (int(r["official_gt"]), float(r["predicted"])) for r in rows if r["arm"] == "BJ"}


def select_examples(rows):
    ordered = sorted((truth, image_id) for image_id, _, _, _, truth, _ in rows if truth > 0)
    chosen = {}
    for label, values in zip(("low", "mid", "high"), np.array_split(np.arange(len(ordered)), 3), strict=True):
        chosen[label] = ordered[int(values[len(values)//2])][1]
    empty = sorted(r[0] for r in rows if r[4] == 0)
    if empty:
        chosen["empty"] = empty[0]
    return chosen
