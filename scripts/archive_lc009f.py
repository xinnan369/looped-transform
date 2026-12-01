"""Archive the QPR attempt using the frozen QP-LCU gates and diagnostics."""

import argparse
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from loopcrowd.qpr import CASES, QPR_FIELDS, REASONS, WEIGHT
from scripts.archive_lc009a import archive
from scripts.archive_lc009b import objective_drift
from scripts.archive_lc009e import (
    decision as qp_decision, diagnostic as qp_diagnostic, references as qp_references, telemetry as qp_telemetry,
)
from scripts.run_lc008a import read_csv
from scripts.run_lc009f import ARM, CASE, FREEZE, SCREEN, authorize, qp_record


NAME = "QPR"


def decision(training,metrics,history,rules):
    result=qp_decision(training,metrics,history,rules)
    result["qpr_total_final_objective"]=objective_drift(training,"qpr_total_final_loss",rules)
    late=[row for row in training if int(row["epoch"]) in rules["analysis_epochs"]]
    result["qpr_pair_signal"]={
        case:dict(nonzero_epochs=sum(float(r[f"qpr_{case}"])>0 for r in training),
                  mean_eligible_late=mean(float(r[f"qpr_{case}"]) for r in late),
                  mean_violating_late=mean(float(r[f"qpr_{case}_violating"]) for r in late))
        for case in CASES
    }
    result["qp_preservation_diagnostics"]={key:result["deltas"]["QP-LCU"][key] for key in ("mae","fp")}
    result["qp_preservation_diagnostics"]["sample_mae_cv"]=(
        result["stability"]["sample_mae_cv"]-result["historical_stability"]["QP-LCU"]["sample_mae_cv"])
    return result


def telemetry(history,rows):
    qp_telemetry(history,rows)
    for rec,row in zip(history,rows,strict=True):
        fields={key:rec[key] for key in QPR_FIELDS}
        if (not all(isfinite(value) for value in fields.values())
                or not isclose(fields["qpr_total_final_loss"],rec["qp_total_final_loss"]+WEIGHT*fields["qpr_loss"],
                               rel_tol=1e-5,abs_tol=1e-6)
                or not isclose(fields["qpr_anchors"],sum(fields[f"qpr_{reason}"] for reason in REASONS),abs_tol=.01)
                or not 0<=fields["qpr_inactive_crops"]<=1.00001):
            raise ValueError("QPR objective, anchor reason or inactive crop denominator differs")
        for case in CASES:
            selected=fields[f"qpr_{case}"]
            if not 0<=fields[f"qpr_{case}_violating"]<=selected+.001:
                raise ValueError("QPR violating denominator differs")
            for stage in ("stage3","final"):
                if not isclose(selected,sum(fields[f"qpr_{case}_{stage}_tier_{i}"] for i in range(11)),abs_tol=.002):
                    raise ValueError("QPR selected quality histograms differ")
        row.update(fields)


def references():
    tables,oracles=qp_references()
    tables["QP-LCU"]={key:read_csv(qp_record(f"{key}.csv")) for key in ("training","metrics")}
    return tables,(*oracles,qp_record("e40_nested_oracle.csv"))


def qp_groups(name,missing):
    return [] if "QP-LCU" in missing else [
        row for row in read_csv(qp_record(f"e40_qp_{name}.csv")) if row["model"]=="QP-LCU"
    ]


def diagnostic(*args,**kwargs):
    return qp_diagnostic(*args,extra_groups=qp_groups,**kwargs)


def close_out(root,manifest,output):
    return archive(root,manifest,output,plan_path=SCREEN,freeze_path=FREEZE,arm=ARM,case_label=CASE,
                   bind_owner=authorize,decide=decision,add_telemetry=telemetry,extra_references=references,
                   diagnostic=diagnostic,candidate=NAME)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("run-root","manifest","output"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    args=parser.parse_args()
    return 0 if close_out(args.run_root,args.manifest,args.output) else 2


if __name__=="__main__":
    raise SystemExit(main())
