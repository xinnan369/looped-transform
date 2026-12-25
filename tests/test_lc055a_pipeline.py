from datetime import datetime,timezone,timedelta
import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from loopcrowd.manifest import Record
from loopcrowd.lc055a_loss import target8
from scripts.lc055a_train import FactorialCrops
from scripts.prepare_lc055a import newplan,ref,ARMS
from scripts.run_lc055a import verify_clock,category,remaining,BOUNDS
from scripts.stats_lc055a import matched,C,gate,stats
from scripts.prepare_lc054a import csvrows
from scripts.stats_lc054a import calc

def test_actual_dataset_pipeline_no_real_images(tmp_path):
    p=tmp_path/"synthetic.png";Image.new("RGB",(301,177),(3,5,7)).save(p)
    pts=[[0.,0.],[95.999,96.],[96.,96.],[96.,96.],[96.,96.],[300.,176.]]
    r=Record("fixture","fixture","train",p.name,301,177,pts)
    for a in ARMS:
        c=newplan("SHA",a)["config"];rgb,t=FactorialCrops([r],tmp_path,c,1)[0]
        assert rgb.shape==(3,768,768) and t["heads"]==6 and t["overflow"]>0
        if a=="BJ-PL":assert "lc055_region_counts" not in t; continue
        assert torch.equal(t["lc055_region_counts"],target8(pts,301,177))
        assert int(t["lc055_region_counts"].sum())==int(t["heads"])

def test_22_beijing_boundary_and_measured_budget():
    cut=datetime(2026,12,25,14,tzinfo=timezone.utc)
    with pytest.raises(ValueError):verify_clock(cut-timedelta(microseconds=1))
    verify_clock(cut)
    rows=[dict(dataset="NWPU",arm="BJ-PL",charged_seconds=3000),dict(dataset="SHB",arm="BJ-PG",charged_seconds=400)]
    assert remaining(rows,"NWPU","BJ-PL")==7800 and remaining(rows,"NWPU","BJ-PG")==10800
    assert remaining(rows,"SHA","BJ-PLG")==15800
    assert [category(x) for x in ("CUDA out of memory","nonfinite training loss","GPU deadline","headroom gate","missing trained manifest")]==["OOM","NONFINITE","TIMEOUT","DEVICE_CONFLICT","SHARED_ERROR"]

def test_nonlinear_interaction_and_missing_cell():
    vals={a:np.array([float(k*k)]) for a,k in zip(("BJ-P",*ARMS),(1,2,4,8))}
    assert matched(vals,C["interaction"])[0]==45
    del vals["BJ-PG"]
    assert matched(vals,C["interaction"]) is None and matched(vals,C["PLG-PL"])[0]==60
    a=np.array([[0,2,2,2,2,2],[10,9,1,1,1,1]],float)
    assert calc(a,np.array([0,0,1]))[1]==pytest.approx(np.sqrt(3.))
    b=np.array([10,10,0,0,0,0,0,10.])
    assert gate(b*np.array([.97,1.01,1,1,1,1,1,1.01]),b,2,False)
    assert not gate(b,b,2,False)

def test_partial_archiving_never_fills_an_interaction(tmp_path):
    allrows=csvrows("reports/LC-054A/per_image.csv");rr=[r for r in allrows if (r["dataset"],r["seed"],r["arm"])==("SHA","42","BJ-P")]
    assert len(rr)==364
    synthetic=[r|{"arm":"BJ-PL"} for r in rr]
    out=stats(synthetic,[],tmp_path)
    x=[r for r in out["paired"] if (r["dataset"],r["protocol"],r["contrast"],r["metric"])==("SHA","native512","PL-P","rmse")][0]
    assert x["low95"]==x["high95"]==x["estimate"]==0
    assert all(r["estimate"]=="" and not r["resamples"] for r in out["paired"] if r["contrast"]=="interaction")
    assert all(r["candidate"]=="" for r in out["cross_domain"])
    assert len([r for r in out["matrix"] if r["status"]=="SCORED"])==2 and len(out["matrix"])==30
