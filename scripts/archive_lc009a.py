"""Archive one authorized HQR run under the stronger U768 joint gate."""

import argparse
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.hqr import HQR_LOSS_FIELDS, RANK_WEIGHT
from loopcrowd.lcsr_diagnostic import HQR_SCHEMA, evidence_ref
from scripts.archive_lc007d import close_out, endpoint, verify_case
from scripts.archive_lc008a import GROUPS, STAGES
from scripts.archive_lc008b2 import bound_ledger, decision
from scripts.archive_lc008f import historical_tables, native_diagnostic
from scripts.prepare_lc007k import assert_paired_exposure
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import git, read_json
from scripts.run_lc008a import read_csv
from scripts.run_lc009a import ARM, CASE, FREEZE, LEDGER, SCREEN, authorize, lcpr_records


def strict_checks(candidate, stability, rules):
    return dict(rmse=candidate["rmse"] < rules["u768_rmse"], fp=candidate["fp"] < rules["u768_fp"],
                fn=candidate["fn"] < rules["u768_fn"],
                cv_below_u=stability["sample_mae_cv"] is not None and stability["sample_mae_cv"] < rules["u768_mae_cv"])


def hqr_decision(training, metrics, historical, rules):
    result = decision(training, metrics, historical, rules)
    reference = result["historical_stability"]["U768"]
    if (not isclose(reference["sample_mae_cv"],rules["u768_mae_cv"],abs_tol=1e-12)
            or not isclose(abs(reference["relative_final_loss_change"]),rules["u768_absolute_loss_drift"],abs_tol=1e-12)):
        raise ValueError("HQR frozen U768 stability reference differs")
    result["checks"].update(strict_checks(result["candidate"],result["stability"],rules))
    result["decision"] = "pass" if all(result["checks"].values()) else "fail"
    total = {int(row["epoch"]):float(row["hqr_total_final_loss"]) for row in training}
    before, after = (mean(total[e] for e in rules[k]) for k in ("loss_reference_epochs","analysis_epochs"))
    result["total_final_objective"] = dict(reference=before,late=after,relative_change=(after-before)/before if before else None)
    result["u768_stability_deltas"] = {
        "sample_mae_cv": result["stability"]["sample_mae_cv"]-reference["sample_mae_cv"]
        if result["stability"]["sample_mae_cv"] is not None else None,
        "absolute_loss_drift": abs(result["stability"]["relative_final_loss_change"])-abs(reference["relative_final_loss_change"])
        if result["stability"]["relative_final_loss_change"] is not None else None,
    }
    result["next_execution"] = "STOP"
    return result


def rank_evidence(history, rows):
    for recorded, row in zip(history,rows,strict=True):
        parts = {key:recorded[key] for key in HQR_LOSS_FIELDS}
        if (not all(isfinite(v) for v in parts.values())
                or not isclose(recorded["final_loss"] + RANK_WEIGHT*parts["hqr_rank_loss"],
                               parts["hqr_total_final_loss"],rel_tol=1e-5,abs_tol=1e-6)
                or not 0 <= parts["hqr_selected_background"] <= min(parts["hqr_eligible_background"],parts["hqr_positive_slots"])+1e-6
                or not 0 <= parts["hqr_residual_abs_mean"] <= .5):
            raise ValueError("HQR training statistics or loss decomposition differ")
        row.update(parts)


def archive(root, manifest, output, *, plan_path=SCREEN, freeze_path=FREEZE, arm=ARM, case_label=CASE,
            bind_owner=authorize, decide=hqr_decision, add_telemetry=None, extra_references=None,
            diagnostic=native_diagnostic, candidate="HQR"):
    output.mkdir()
    plan = read_json(plan_path)
    run, case = root/"run", root/"run/train"/case_label
    evidence = dict(next_execution="STOP",max_additional_attempts=0)
    try:
        owner, progress, phases, runtime = close_out(root,plan,config_path=plan_path,allow_truncated_tail=True)
        revision = owner["code_commit"]
        bind_owner(owner,plan,file_sha(plan_path),revision,git("rev-parse",f"{revision}^{{tree}}"),file_sha(freeze_path))
        evidence.update(execution=runtime|progress,phases=phases)
        done = progress["execution"] == "completed"
        audit = read_json(run/"preflight_cpu.json")
        if audit["plan_sha256"] != file_sha(plan_path) or progress["source_tree"] != owner["source_tree"]:
            raise ValueError("HQR archive plan or source differs")
        verified, training, metrics, images, _ = verify_case(case,42,arm,plan,audit,audit["exposure"],done,revision,depth_calls=4)
        evidence["case"] = verified
        if training:
            assert_paired_exposure(audit["exposure"][:len(training)],training)
            for name, table in (("training",training),("metrics",metrics),("images",images)):
                write_csv(output/f"{name}.csv",table)
            history = read_json(case/"history.json")
            rank_evidence(history,training)
            if add_telemetry is not None:
                add_telemetry(history, training)
            write_csv(output/"training.csv",training)
        if not done or not training:
            raise ValueError("the only authorized HQR attempt ended incomplete")
        path, files, seal = bound_ledger(case,history,audit,plan,revision,name=LEDGER,schema=HQR_SCHEMA,history_key="hqr_ledger_index")
        evidence["e40_sealed_ledger"] = seal
        historical = historical_tables()
        historical["LCPR"] = {name: read_csv(lcpr_records(f"{name}.csv")) for name in ("training","metrics")}
        oracles = (lcpr_records("e40_nested_oracle.csv"),)
        if extra_references is not None:
            extra_tables, extra_oracles = extra_references()
            historical.update(extra_tables)
            oracles += extra_oracles
        rules = plan["decision"]
        outcome = decide(training,metrics,historical,rules)
        write_json(output/"decision.json",outcome)
        tables = {arm:metrics}|{model:table["metrics"] for model,table in historical.items()}
        write_csv(output/"endpoints.csv",[dict(arm=arm,window=window,policy="ema",stage=stage,density_group=group)
                  |endpoint(table,epochs,"ema",stage,group) for arm,table in tables.items()
                  for window,epochs in (("E36-40",rules["analysis_epochs"]),("E40",[40]))
                  for stage in STAGES for group in GROUPS])
        official = {name:{(row["stage"],row[key]):row for row in table if row["epoch"] == 40 and row["policy"] == "ema"}
                    for name,key,table in (("metrics","density_group",metrics),("images","image_id",images))}
        evidence["unavailable_historical"] = diagnostic(path,files,history[-1],official,plan,manifest,output,
                    candidate=candidate,pair_stages=("final",),extra_oracles=oracles)
        evidence.update(status="COMPLETE / READY_FOR_REVIEW",scientific_stop="ONE_SEED_PASS" if outcome["decision"] == "pass" else "JOINT_GATE_FAIL")
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
        evidence.update(status="BLOCKED / PARTIAL_EVIDENCE_ARCHIVED",scientific_stop="INCOMPLETE",reason=f"{type(error).__name__}: {error}")
    finally:
        evidence["available_run_evidence"] = {p.relative_to(root).as_posix():evidence_ref(p) for p in (
            root/"runner.log",root/"exit_status.txt",run/"queue_progress.json",run/"gpu_phases.jsonl",
            case/"history.json",case/"interrupted.pt",case/LEDGER/"progress.json",case/LEDGER/"images.jsonl") if p.is_file()}
        evidence["archived_files"] = {p.name:evidence_ref(p) for p in output.iterdir() if p.is_file()}
        write_json(output/"evidence.json",evidence)
    return evidence["status"].startswith("COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run-root","manifest","output"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    args = parser.parse_args()
    if not archive(args.run_root,args.manifest,args.output):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
