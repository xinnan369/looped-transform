"""Offline CPU recheck of the supplied exact rows. No original image, label file, GPU or model needed.
Run 'python reports/LC-056A/plgd-results/recompute.py' from the full repository
checkout with NumPy installed. Historical LC-054A/055A seed-42 data are read directly.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math,tempfile
import numpy as np

def read(p):
    with Path(p).open(encoding="utf8",newline="") as s:return list(csv.DictReader(s))
def independent(per,m,b,out):
    hist=[z for z in read("reports/LC-054A/per_image.csv") if z["seed"]=="42" and z["arm"] in ("BJ-P","UJ-P")]+read("reports/LC-055A/per_image.csv")
    results=[]
    for d,n in (("SHA",182),("SHB",316),("NWPU",500)):
        for p in ("native512","adaptive"):
            draws=np.random.default_rng(2000).choice(np.arange(n),(2000,n),replace=True)
            rows={}
            for q in hist+per:
                if (q["dataset"],q["protocol"])!=(d,p):continue
                u=rows.setdefault(q["arm"],{})
                assert q["id"] not in u;u[q["id"]]=q
            ids=sorted(rows["BJ-P"]);assert len(ids)==n
            pts={};boot={}; signed={}
            for a,by in rows.items():
                assert sorted(by)==ids
                e=np.array([float(by[i]["predicted"])-int(by[i]["original_gt"]) for i in ids])
                game=np.array([float(by[i]["game3"]) for i in ids])
                assert all(by[i]["original_gt"]==rows["BJ-P"][i]["original_gt"] for i in ids)
                signed[a]=e
                pts[a]=[np.mean(abs(e)),np.sqrt(np.mean(e**2)),np.mean(game)]
                boot[a]=np.stack([abs(e[draws]).mean(axis=1),np.sqrt((e[draws]**2).mean(axis=1)),game[draws].mean(axis=1)],axis=1)
                for j,h in enumerate(("mae","rmse","game3")):np.testing.assert_allclose(pts[a][j],float(m[d,p,a][h]),rtol=0,atol=1e-10)
            for a in ("BJ-PLG","BJ-P"):
                for j,h in enumerate(("mae","rmse","game3")):
                    val=pts["BJ-PLG-D"][j]-pts[a][j];ci=np.quantile(boot["BJ-PLG-D"][:,j]-boot[a][:,j],[.025,.975])
                    u=b[d,p,"D - PLG" if a=="BJ-PLG" else "BJ-PLG-D minus BJ-P",h]
                    np.testing.assert_allclose([val,*ci],[float(u[k]) for k in ("estimate","low95","high95")],rtol=0,atol=1e-9)
                    results.append(dict(dataset=d,protocol=p,metric=h,arm="BJ-PLG-D",versus=a,arm_estimate=pts["BJ-PLG-D"][j],control_estimate=pts[a][j],delta=val,low95=ci[0],high95=ci[1],percent_reduction=100*(1-pts["BJ-PLG-D"][j]/pts[a][j]),abs_error_win_fraction=(abs(signed["BJ-PLG-D"])<abs(signed[a])).mean(),status="MATCH"))
    with (out/"independent_checks.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator="\n");writer.writeheader();writer.writerows(results)
    return results

def main():
    out=Path(__file__).resolve().parent;sha=out.parent/"sha-stage"
    evidence=json.loads((out/"evidence.json").read_text())
    for rel,ref in evidence["files"].items():
        with (out/rel).open("rb") as f:dig=hashlib.file_digest(f,"sha256").hexdigest()
        assert (out/rel).stat().st_size==ref["bytes"] and dig==ref["sha256"],rel
    for rel,ref in evidence["source_controls"].items():
        with Path(rel).open("rb") as f:dig=hashlib.file_digest(f,"sha256").hexdigest()
        assert Path(rel).stat().st_size==ref["bytes"] and dig==ref["sha256"],rel
    assert hashlib.sha256((sha/"evidence.json").read_bytes()).hexdigest()==evidence["sha_stage_manifest"]["sha256"]
    sha_ref=json.loads((sha/"evidence.json").read_text())["files"]["per_image.csv"]
    assert hashlib.sha256((sha/"per_image.csv").read_bytes()).hexdigest()==sha_ref["sha256"]
    per=read(sha/"per_image.csv")+read(out/"groups/SHB/per_image.csv")+read(out/"groups/NWPU/per_image.csv")
    assert len(per)==3088
    m={(z["dataset"],z["protocol"],z["arm"]):z for z in read(out/"matrix.csv")}
    b={(z["dataset"],z["protocol"],z["contrast"],z["metric"]):z for z in read(out/"paired.csv")}
    with tempfile.TemporaryDirectory() as t:
        rr=independent(per,m,b,Path(t));orig=read(out/"independent_checks.csv");assert len(rr)==len(orig)==36
        for u,v in zip(rr,orig,strict=True):
            for k in u:
                if isinstance(u[k],str):assert u[k]==v[k]
                else:np.testing.assert_allclose(u[k],float(v[k]),rtol=0,atol=1e-9)
    print("PASS 3088 rows; 36 direct/common paired contrasts; manifest and source anchors verified.")
if __name__=="__main__":main()
