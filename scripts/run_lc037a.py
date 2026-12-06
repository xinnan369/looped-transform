"""Freeze submission evidence and compose paper tables from verified archives."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.lc037a_registry import (ARMS, BASE, CAP, DATASETS, DEST, F30, FREEZE, NW, PR_REFS, ZERO,
                                   historical_counts, local_cohorts, make_deployments, reference_archive,
                                   sealed_models, select_examples)
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc033a import read_csv


SOURCES = ("scripts/run_lc037a.py", "scripts/eval_lc037a.py", "scripts/lc037a_registry.py", "scripts/archive_lc037a.py",
           "src/loopcrowd/model/__init__.py", "src/loopcrowd/inference.py", "src/loopcrowd/data.py",
           "src/loopcrowd/density_regression.py", "src/loopcrowd/training.py", "scripts/eval_lc028a.py")


def checked(root, name):
    files = read(root / "evidence.json")["files"]
    path = root / name
    assert evidence_ref(path) == files[name], f"archived file differs: {path}"
    return read_csv(path)


def paper_tables():
    matrix, rowset = [], []
    for ds in ("SHA", "SHB"):
        meta = checked(F30, f"{ds}/results/metrics.csv")
        raw = checked(F30, f"{ds}/results/per_image.csv")
        for arm in ARMS:
            m, = [r for r in meta if r["group"] == "all" and r["arm"] == arm]
            rows = [r for r in raw if r["arm"] == arm]
            assert len(rows) == len({r["image_id"] for r in rows}) == int(m["images"])
            error = np.array([float(r["predicted"])-int(r["official_gt"]) for r in rows])
            assert np.allclose([float(m["mae"]), float(m["rmse"])], [np.abs(error).mean(), np.sqrt((error**2).mean())])
            rowset.append({"protocol": f"{ds} official test", "arm": arm, "n": len(rows),
                           "mae": float(m["mae"]), "rmse": float(m["rmse"]), "game3": float(m["GAME3"])})
    for root, file, protocol in ((NW, "val_metrics.csv", "NWPU-trained public dev val"),
                                (ZERO, "metrics.csv", "SHA→NWPU zero-shot public val")):
        for r in checked(root, file):
            if r["group"] == "all" and r.get("cohort", "all500") == "all500":
                rowset.append({"protocol": protocol, "arm": r["arm"], "n": int(r["n"]), "mae": float(r["mae"]),
                               "rmse": float(r["rmse"]), "game3": float(r["game3"])})
    signed = NW / "official_test/submission_binding.json"
    official = NW / "official_test/table_3.csv"
    inventory = read(NW / "evidence.json")["files"]
    for path in (signed, official):
        assert evidence_ref(path) == inventory[path.relative_to(NW).as_posix()]
    binding = read(signed)["submissions"]
    ids = {r["sid"]: r["arm"] for r in binding}
    assert ids == {3587: "BD", 3588: "BJ", 3589: "UD", 3590: "UJ"}
    assert all(evidence_ref(NW/r["prediction"]) == {k: r[k] for k in ("sha256", "bytes")} for r in binding)
    with official.open(encoding="utf-8-sig", newline="") as stream:
        results = list(csv.DictReader(stream))
    assert len(results) == 4 and {int(r["sid"]) for r in results} == set(ids)
    table(DEST / "historical_matched_counts.csv", rowset)
    lines = ["# LC-037A · Paper tables from archived experiments", "",
             "All model rows use the original seed-42 E80 checkpoints. MAE and RMSE use original count labels. GAME(3) uses cleaned points.",
             "SHA BJ is the historical full-dual scored graph. SHB and NWPU BJ were scored with the density head deployed. "
             "Pruning conclusions come from the separate LC-037A parity sweep.", "",
             "## B-Aux (BJ) main results", "", "| Protocol | N | MAE | RMSE | GAME(3) |", "| --- | ---: | ---: | ---: | ---: |"]
    for r in rowset:
        if r["arm"] == "BJ":
            lines.append(f"| {r['protocol']} | {r['n']} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['game3']:.2f} |")
    lines += ["", "## Matched sharing × auxiliary supervision", "",
              "BD and UD use density supervision. BJ and UJ also receive point supervision. B shares the core and U uses four independent cores. "
              "The cross-domain rows reuse SHA checkpoints on NWPU public validation.", "",
              "| Protocol | Arm | MAE | RMSE | GAME(3) |", "| --- | --- | ---: | ---: | ---: |"]
    for r in rowset:
        lines.append(f"| {r['protocol']} | {r['arm']} | {r['mae']:.2f} | {r['rmse']:.2f} | {r['game3']:.2f} |")
    lines += ["", "## NWPU-trained official hidden test", "",
              "CrowdBenchmark export with owner-confirmed order. Platform labels are retained and these aggregates have no paired hidden-test uncertainty estimate.", "",
              "| Arm | SID | O_MAE | O_MSE | O_NAE |", "| --- | ---: | ---: | ---: | ---: |"]
    for r in results:
        sid = int(r["sid"])
        lines.append(f"| {ids[sid]} | {sid} | {r['O_MAE']} | {r['O_MSE']} | {r['O_NAE']} |")
    lines += ["", "These observations are mixed. BJ improves SHA MAE against BD and UJ; BJ has worse SHB MAE than BD, "
              "and worse official NWPU hidden-test scores than UJ. The SHA→NWPU zero-shot release is a separate evaluation protocol."]
    (DEST / "paper_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for pr, (revision, root) in PR_REFS.items():
        claim = {108: "SHA BD/BJ and original dual-scored BJ", 110: "SHA UD archive and frozen endpoint",
                 112: "SHB BD/BJ and strict density deployment", 116: "SHA/SHB matched factorial and UJ/UD provenance",
                 119: "SHA-trained NWPU zero-shot", 120: "NWPU trained factorial and official SID scores"}[pr]
        path = f"reports/{root.name}" if pr in (110, 119) else root.as_posix()
        matrix.append({"claim": claim, "source_pr": pr, "commit": revision, "path": path,
                       "protocol": "archived seed42 E80", "metrics": "MAE/RMSE/GAME and exact seals; official NWPU as exported",
                       "limitation": "independent review pending" if pr == 110 else "one seed, protocol-specific"})
    for tag, file, why in (
        ("LC-012A", "official_test_report.md", "E40 point-regression comparisons across different architecture/protocol"),
        ("LC-015B", "results.md", "K/readout comparisons without a matched BJ density-plus-point checkpoint"),
        ("LC-017A", "training.md", "variable-depth/time schedule predates the fixed K4 BJ objective"),
        ("LC-018A", "results.md", "S3+U1 refinement alters both structure and objective"),
        ("LC-021A", "results.md", "SHB architecture selection precedes the final BJ recipe"),
        ("LC-024A", "results.md", "SHA E80 point results use an earlier objective"),
        ("LC-025A", "results.md", "QPC evidence on point-only configurations, not a factorial density-plus-point ablation"),
    ):
        path = Path("reports") / tag / file
        assert path.is_file()
        matrix.append({"claim": f"{tag} exploratory context", "source_pr": "", "commit": BASE, "path": str(path),
                       "protocol": "historical non-matched", "metrics": "see source report", "limitation": why})
    table(DEST / "evidence_matrix.csv", matrix)


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    assert not git("status", "--porcelain") and not FREEZE.exists()
    archives = reference_archive()
    models, endpoints = sealed_models()
    _, deployments = make_deployments(models, probes=True)
    cohort = local_cohorts()
    selection = {ds: select_examples(rows) for ds, rows in cohort.items()}
    for ds in DATASETS:
        archived = historical_counts(ds)
        assert len(archived) == len(cohort[ds]) and all(archived[r[0]][0] == r[4] for r in cohort[ds])
    paper_tables()
    probes = sum(sum(2 if "shape" in item else item["synthetic_tiles"] for item in deployments[ds]["BJ"]["pruning_probes"]) +
                 sum(item["forwards"] for item in deployments[ds]["BJ"]["fixed_k4_probes"]) for ds in DATASETS)
    write_json(FREEZE, {"issue": 129, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
                        "sources": {n: evidence_ref(Path(n)) for n in SOURCES}, "tests": evidence_ref(tests),
                        "archives": archives, "checkpoints": endpoints, "deployments": deployments,
                        "cohort": {ds: [[r[0], str(r[1]), r[2], r[3], r[4], len(r[5])] for r in cohort[ds]] for ds in DATASETS},
                        "figures": selection, "figure_policy": "deterministic median original GT among positive count thirds; first empty",
                        "budget_seconds": CAP, "map_max_abs": 1e-6, "count_max_abs": 1e-4, "real_model_images": 1180,
                        "synthetic_profile_forwards": 2160, "synthetic_cpu_parity_and_readout_forwards": probes,
                        "synthetic_cpu_cost_forwards": 12, "optimizer_updates": 0, "hidden_test_images": 0, "downloads": 0})
    print("Sealed archived B-Aux checkpoints, SHA/SHB/NWPU cohorts and draft paper evidence.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    freeze(args.tests)
