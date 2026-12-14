"""Strict componentwise gate. Rebuild the receipt from disk before allowing BW on NWPU."""
import math
from pathlib import Path

ARM="BJ-P-BW"
KEYS=("mae","rmse","game3")
LIMITS={"SHA":[71.23845997877689,115.8438216181973,122.94272666308295],
        "SHB":[9.89254722041381,18.127997140934124,32.016913260916795]}
A=["SHB-"+ARM,"SHA-"+ARM]
B="NWPU-"+ARM


def decisions(scores):
    return [dict(dataset=t,metric=k,limit=v,value=scores[t][k],
                 passed=bool(math.isfinite(scores[t][k]) and 0<=scores[t][k]<v))
            for t in LIMITS for k,v in zip(KEYS,LIMITS[t],strict=True)]


def allowed(receipt,arm):
    try:
        return bool(arm==ARM and receipt["complete"] is True and receipt["limits"]==LIMITS
                    and receipt["scope"]==[7040,55920,498] and receipt["caps_ok"] is True
                    and receipt["checks"]==decisions(receipt["scores"])
                    and all(c["passed"] for c in receipt["checks"]))
    except (KeyError,TypeError,ValueError):
        return False


def require_pass(output,config):
    from loopcrowd.lcsr_diagnostic import evidence_ref
    from scripts.run_lc049a import receipt, FREEZE, read, git
    if not output or Path(output).parts[-3:]!=(B,"training",ARM):
        raise ValueError("Missing LC-049A stage A authorization")
    run=Path(output).parents[2]
    path=run/"stage_a_decision.json"
    if not path.is_file():
        raise ValueError("Missing LC-049A stage A receipt")
    f=read(FREEZE)
    record=read(path)
    inventory=read(run/"stage_a_inventory.json")
    snapshot=run/"stage_a_archive"
    if (not allowed(record,ARM) or record["decision"]!="PASS"
            or inventory["status"]!="READY_FOR_REVIEW" or inventory!=read(snapshot/"evidence.json")
            or read(snapshot/"stage_a_decision.json")!=record
            or not {"metrics.csv","results.md","stage_a_decision.json","mass_trajectory.csv"} <= inventory["files"].keys()
            or any(evidence_ref(snapshot/name)!=ref for name,ref in inventory["files"].items())
            or config!=f["datasets"]["NWPU"]["plans"][ARM]["config"]
            or record!=receipt(run,f,git("rev-parse","HEAD"))):
        raise ValueError("Stage A did not authorize NWPU BW")
