"""Freeze and score the one registered hybrid, then review the saved SHB ledgers."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.benchmark import image_metrics
from loopcrowd.calibration import count_match_metrics
from loopcrowd.experiment import file_sha, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import count_metrics, image_matches, point_nap, point_spacing
from scripts.archive_lc014a import save_gzip, table
from scripts.archive_lc015b import GROUPS, ledger, measured
from scripts.archive_lc018a import geometry_hits
from scripts.eval_lc012a_loopcrowd import evaluate_models
from scripts.eval_lc017a import prior_cohort
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc017a import gpu_gate
from scripts.run_lc018a import ordered_cohort, synthetic
from scripts.run_lc019a import ARM, BASE, DEST, FREEZE, UPDATES, binding, development, verify_training


EVAL_FREEZE = DEST / "evaluation_freeze.json"
PRIOR = Path("reports/LC-017A-official")
ARMS = (ARM, "F4", "U4")
METRICS = ("official_mae", "official_rmse", "local_nap")
EFFECTS = {f"{ARM}-{arm}": {ARM: 1, arm: -1} for arm in ARMS[1:]}
FP_TYPES = ("duplicate_fp", "near_localization_fp", "background_fp")


def cohort_binding(manifest):
    cohort, _ = prior_cohort(manifest)
    old = read(PRIOR / "freeze.json")
    audit = read(Path("reports/LC-012A/data_audit.json"))["annotation_sha256"]
    need([r.image_id for r, _ in cohort] == [r["id"] for r in old["images"]]
         and (old["original_gt"], old["cleaned_gt"], old["oob"]) == (39208, 39121, 87),
         "LC-017A official cohort/policies differ")
    ordered = [dict(row, image_sha256=old["image_sha256"][row["id"]], annotation_sha256=audit[row["id"]])
               for row in old["images"]]
    return cohort, ordered


def historical(cohort):
    root = PRIOR / "results"
    evidence = read(root / "evidence.json")
    previous = read(PRIOR / "freeze.json")["models"]
    need(evidence["status"] == "COMPLETE / READY_FOR_REVIEW", "historical official archive is incomplete")
    registry = {}
    for arm, prior in (("F4", "F4"), ("U4", "U")):
        source = root / prior
        meta = previous[prior]
        source_metadata = read(source / "source.json")["checkpoint"]
        keys = ("checkpoint_sha256", "config_sha256", "model_state_sha256")
        need(all(meta[k] == source_metadata[k] for k in keys), f"{arm}: historical checkpoint binding changed")
        for name in ("official_per_image.csv", "cleaned_per_image.csv", "predictions.jsonl", "source.json"):
            need(evidence_ref(source / name) == evidence["files"][f"{prior}/{name}"], f"{arm}: {name} changed")
        index = [json.loads(line) for line in (source / "predictions.jsonl").read_text().splitlines()]
        for i, (entry, (record, _)) in enumerate(zip(index, cohort, strict=True), 1):
            name = f"{i:03}.npz"
            need(entry["image_id"] == record.image_id and entry["file"] == name
                 and evidence_ref(source / "native" / name) ==
                 evidence["files"][f"{prior}/native/{name}"] == {k: entry[k] for k in ("bytes", "sha256")},
                 f"{arm}: historical native file {i} differs")
        registry[arm] = meta | {"source": str(source), "index_sha256": file_sha(source / "predictions.jsonl"), "images": 316}
    return registry


def reconstruct(run):
    model, config, facts, _ = verify_training(run)
    archive = read(DEST / "training/evidence.json")
    need(archive["status"] == "COMPLETE" and archive["model"] == facts and archive["run"] == str(run)
         and evidence_ref(DEST / "training/last.pt") == facts["checkpoint"],
         "training archive or published E40 checkpoint differs")
    return model, config, facts


def freeze(manifest, run):
    rev = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, rev)
    need(not git("status", "--porcelain") and not EVAL_FREEZE.exists(), "evaluation needs a clean completed training archive")
    model, config, facts = reconstruct(run)
    cohort, order = cohort_binding(manifest)
    registry = historical(cohort)
    costs = read(FREEZE)["flops_512"]
    registry[ARM] = facts | {"dense_final_only": costs["final_only"]["dense_flops"],
        "dense_four_readout": costs["all_four_readouts"]["dense_flops"]}
    parity = [synthetic(model, config, "F", precision) for precision in ("fp32", "bf16")]
    _, dev = ordered_cohort(manifest)
    write_json(EVAL_FREEZE, {"issue": 93, "training_archive_commit": rev, "training_freeze_sha256": file_sha(FREEZE),
        "torch": torch.__version__, "manifest": evidence_ref(manifest), "ordered_shb_official": order,
        "ordered_shb_internal": dev, "order": list(ARMS), "max_new_official_images": 316, "max_new_internal_images": 40,
        "original_gt": 39208, "cleaned_gt": 39121, "oob": 87, "count_strict": .30, "raw_strict": .05,
        "tile": 512, "overlap": 128, "precision": "bf16", "models": registry, "synthetic": parity,
        "downloads": 0, "optimizer_updates": 0, "sha_official": "sealed", "bootstrap": {"draws": 2000, "seed": 2000}})


def evaluate(manifest, run):
    frozen = read(EVAL_FREEZE)
    rev = binding(read(FREEZE))
    git("merge-base", "--is-ancestor", frozen["training_archive_commit"], rev)
    need(frozen["training_freeze_sha256"] == file_sha(FREEZE) and frozen["manifest"] == evidence_ref(manifest)
         and frozen["torch"] == torch.__version__ and frozen["order"] == list(ARMS), "evaluation gate differs")
    model, config, facts = reconstruct(run)
    need(all(frozen["models"][ARM][k] == v for k, v in facts.items()), "frozen evaluation model state differs")
    cohort, order = cohort_binding(manifest)
    records, dev = ordered_cohort(manifest)
    need(order == frozen["ordered_shb_official"] and dev == frozen["ordered_shb_internal"], "frozen cohorts differ")
    device = gpu_gate()
    root = run / "eval"
    root.mkdir()
    write_json(root / "binding.json", {"commit": rev, "freeze_sha256": file_sha(EVAL_FREEZE), "order": [ARM],
        "max_new_official_images": 316, "max_new_internal_images": 40, "downloads": 0, "optimizer_updates": 0})
    model.to(device)
    development(model, config, records, manifest, root / "internal", facts["internal_e40"], device)
    model.cpu()
    need(state_sha(model) == facts["model_state_sha256"], "internal evaluation changed model state")
    official = root / "official"
    official.mkdir()
    evaluate_models(official, manifest, rev, {ARM: (model, config)}, cohort)
    need(state_sha(model) == facts["model_state_sha256"], "official evaluation changed model state")


def fp_breakdown(points, detected):
    order, gt = image_matches(points, detected, (.50,))
    xy = detected[order, :2]
    fp = gt[0] < 0
    scale = point_spacing(points)
    within_half, _ = geometry_hits(points, xy, scale, .50)
    within_one, _ = geometry_hits(points, xy, scale, 1.)
    return dict(zip(FP_TYPES, map(int, ((fp & within_half).sum(), (fp & ~within_half & within_one).sum(),
                                     (fp & ~within_one).sum())), strict=True))


def local_reviewer(target, cohort, metrics, raw_rows, registry):
    """Recompute fixed cohort point estimates independently from the bootstrap reducer."""
    outcomes, fp_rows = [], []
    for arm in ARMS:
        errors, game, pool, meta = [], [], [], []
        folder = target / arm / "native"
        for i, ((record, original), old) in enumerate(zip(cohort, raw_rows[arm], strict=True), 1):
            with np.load(folder / f"{i:03}.npz", allow_pickle=False) as archived:
                gt = archived["cleaned_gt"]
                raw, ownership = archived["final_xy_score"], archived["final_owned"]
                active = raw[ownership & (raw[:, 2] > .30)]
            current, = count_match_metrics(gt, active, (.30,))
            fp = fp_breakdown(gt, active)
            need(sum(fp.values()) == old["local_fp"] == current["local_fp"]
                 and all(old[key] == v for key, v in current.items()), f"{arm}: owned count/FP breakdown differs")
            group = old["group"]
            errors.append((len(active), len(original), len(gt)))
            game.append(image_metrics(gt, record.image_width, record.image_height, predictions=active[:, :2]))
            pool.append((gt, raw))
            meta.append(group)
            fp_rows.append({"arm": arm, "image_id": record.image_id, "group": group,
                            "tp": current["local_tp"], "fp": current["local_fp"], "fn": current["local_fn"], **fp})
        errors = np.asarray(errors)
        for group in GROUPS:
            ids = [i for i, density in enumerate(meta) if group in ("all", density)]
            count = errors[ids]
            official, cleaned = count_metrics(count[:, 0], count[:, 1]), count_metrics(count[:, 0], count[:, 2])
            outcomes.append({"model": arm, "group": group, "images": len(ids), "official_mae": official["mae"],
                "official_rmse": official["rmse"], "cleaned_mae": cleaned["mae"], "cleaned_rmse": cleaned["rmse"],
                "local_nap": point_nap([pool[i] for i in ids])["nap"],
                **{f"game{k}": float(np.mean([game[i][f"game{k}"] for i in ids])) for k in range(4)}})
    with (target / "official_metrics.csv").open() as stream:
        primary = {(row["model"], row["group"]): row for row in csv.DictReader(stream)}
    for r in outcomes:
        reference = primary[r["model"], r["group"]]
        for key in ("official_mae", "official_rmse", "cleaned_mae", "cleaned_rmse", "local_nap", "game0", "game1", "game2", "game3"):
            need(abs(float(reference[key]) - r[key]) <= 1e-12, f"CPU review differs for {r['model']}/{r['group']}/{key}")
    fp_totals = [{"arm": arm, "group": group, **{key: sum(r[key] for r in fp_rows if r["arm"] == arm
                  and group in ("all", r["group"])) for key in ("tp", "fp", "fn", *FP_TYPES)}}
                 for arm in ARMS for group in GROUPS]
    table(target / "fp_per_image.csv", fp_rows)
    table(target / "fp_by_density.csv", fp_totals)
    table(target / "technical_recomputation.csv", outcomes)
    prior = read(PRIOR / "results/evidence.json")["result"]
    for arm, source in (("F4", "F4"), ("U4", "U")):
        np.testing.assert_allclose([metrics[arm][k] for k in METRICS], [prior[source][k] for k in METRICS],
                                   atol=1e-12, rtol=0)
        need(file_sha(target / arm / "predictions.jsonl") == registry[arm]["index_sha256"],
             f"{arm}: reused index differs")
    return fp_totals


def result_report(target, metrics, fp, facts):
    with (target / "paired_bootstrap.csv").open() as stream:
        intervals = {(r["contrast"], r["metric"]): r for r in csv.DictReader(stream) if r["group"] == "all"}
    row_keys = ("official_mae", "official_rmse", "cleaned_mae", "cleaned_rmse", "game0", "game1", "game2", "game3", "local_nap")
    hybrid = metrics[ARM]
    gates = {arm: hybrid["official_mae"] < metrics[arm]["official_mae"] and hybrid["official_rmse"] < metrics[arm]["official_rmse"]
             and hybrid["local_nap"] > metrics[arm]["local_nap"] for arm in ARMS[1:]}
    lines = ["# LC-019A · S3+U1 official SHB comparison", "",
        "**COMPLETE / READY_FOR_REVIEW**. The only fresh arm completed 40 epochs and 7,200 updates. "
        "One E40 EMA plus live BN native pass covered 40 internal images and one official pass covered 316 images. "
        "F4 and U4 reuse historical predictions. SHA official remains sealed.", "",
        f"Three-metric point-estimate win against F4 **{'PASS' if gates['F4'] else 'FAIL'}** and against U4 "
        f"**{'PASS' if gates['U4'] else 'FAIL'}**.", "",
        "| Arm | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        lines.append(f"| {arm} | " + " | ".join(f"{metrics[arm][k]:.6f}" for k in row_keys) + " |")
    lines.extend(["", "| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |",
                  "|---|---:|---:|---:|"])
    for arm in ARMS[1:]:
        r = [intervals[f"{ARM}-{arm}", k] for k in METRICS]
        lines.append(f"| {ARM}−{arm} | " + " | ".join(f"{float(x['estimate']):+.6f} "
            f"[{float(x['q025']):+.6f}, {float(x['q975']):+.6f}]" for x in r) + " |")
    lines.extend(["", "| Arm | Parameters | Nominal final-only FLOPs, 512 tile | Nominal four-readout FLOPs, 512 tile |",
                  "|---|---:|---:|---:|"])
    for arm in ARMS:
        row = metrics[arm]
        lines.append(f"| {arm} | {row['parameters']:,} | {row['nominal_dense_final_only_flops_512']:,} | "
                     f"{row['nominal_dense_four_readout_flops_512']:,} |")
    lines.extend(["", "| Arm | High TP | High FP | High FN | Duplicate FP | Near-localization FP | Background FP |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for r in fp:
        if r["group"] == "high":
            lines.append(f"| {r['arm']} | " + " | ".join(str(r[k]) for k in ("tp","fp","fn",*FP_TYPES)) + " |")
    dev = facts["internal_e40"]
    late = facts["internal_e36_40"]
    lines.extend(["", f"E40 internal MAE, RMSE and Local nAP are {dev['count']['mae']:.6f}, {dev['count']['rmse']:.6f} and "
        f"{dev['nap_local_v1']['nap']:.6f}. E36–40 averages are {late['mae']:.6f}, {late['rmse']:.6f} and {late['local_nap']:.6f}.",
        "", "Original MAE/RMSE use 39,208 labels. Cleaned metrics and GAME remove 87 audited out-of-bounds labels. "
        "Local nAP uses the raw candidate pool with cleaned GT. Paired intervals use 2,000 image resamples with seed 2000 and recompute pooled AP. "
        "The single training seed and previously exposed SHB benchmark limit these results to architecture screening.",
        "", "[Training freeze](freeze.json) · [Evaluation freeze](evaluation_freeze.json) · [Exact E40 archive](training/evidence.json) · "
        "[All metrics by density and bias](results/official_metrics.csv) · [FP categories](results/fp_by_density.csv) · "
        "[Bootstrap](results/paired_bootstrap.csv) · [Technical recomputation](results/technical_recomputation.csv) · "
        "[Native evidence](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gates


def archive(run, manifest):
    target = DEST / "results"
    target.mkdir()
    source = run / "eval"
    for name in ("eval.exit", "eval.started_at", "eval.ended_at"):
        copyfile(run / name, target / name)
    save_gzip(run / "eval.log", target / "eval.log.gz")
    if (source / "binding.json").is_file():
        copyfile(source / "binding.json", target / "binding.json")
    success = (run / "eval.exit").read_text().strip() == "0"
    results, gates = {}, {}
    if success:
        frozen = read(EVAL_FREEZE)
        bound = read(source / "binding.json")
        official = source / "official"
        internal = source / "internal"
        execution = read(official / "execution.json")
        need(bound["freeze_sha256"] == file_sha(EVAL_FREEZE) and execution["ordered_models"] == [ARM]
             and execution["commit"] == bound["commit"] and execution["training_updates"] == execution["downloads"] == 0
             and len(list((official / ARM).glob("*.npz"))) == 316 and len(list(internal.glob("*.npz"))) == 40,
             "actual sweeps differ from the frozen official and internal budgets")
        copyfile(official / "execution.json", target / "execution.json")
        copytree(internal, target / "internal")
        cohort, _ = cohort_binding(manifest)
        registry = frozen["models"]
        recovered = {}
        for arm in ARMS:
            reuse = arm != ARM
            directory = Path(registry[arm]["source"]) if reuse else official / ARM
            recovered[arm] = ledger(arm, directory, target / arm, cohort, registry,
                                    native=directory / "native" if reuse else None, reused=reuse)
        results = measured(recovered, registry, target, arms=ARMS, contrasts=EFFECTS, write_internal=False)
        fp = local_reviewer(target, cohort, results, {arm: v[0] for arm, v in recovered.items()}, registry)
        gates = result_report(target, results, fp, registry[ARM])
    else:
        for name in ("internal", "official"):
            if (source / name).is_dir():
                copytree(source / name, target / f"partial_{name}")
        (DEST / "results.md").write_text("# LC-019A official SHB comparison\n\n**PARTIAL / STOP**. See the archived execution log.\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "PARTIAL / STOP",
        "new_official_images": 316 if success else None, "new_internal_images": 40 if success else None,
        "result": results, "joint_wins": gates, "files": {p.relative_to(target).as_posix(): evidence_ref(p)
                  for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    if a.phase == "archive":
        archive(a.run, a.manifest)
    else:
        {"freeze": freeze, "gpu": evaluate}[a.phase](a.manifest, a.run)
