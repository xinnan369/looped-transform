import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from loopcrowd.data import TrainingCrops
from loopcrowd.manifest import Record
from loopcrowd.lc055a_loss import KEY
from scripts.lc055a_train import FactorialCrops
from scripts.prepare_lc055a import newplan,ARMS,DS,N,ORDER
from scripts.prepare_lc054a import write,csvrows
from scripts.stats_lc055a import stats
from scripts.run_lc055a import BOUNDS

def test_no_schedule_or_image_changes_across_loss_cells(tmp_path):
    im=np.random.default_rng(55).integers(0,256,(845,805,3),dtype=np.uint8)
    Image.fromarray(im).save(tmp_path/"toy.png")
    coords=[[4.,6.],[768.,640.],[510.,16.],[417.,46.],[428.,730.],[444.,600.],[128.,600.]]
    r=Record("test","fixture","train","toy.png",805,845,coords)
    c=newplan("SHA","BJ-PL")["config"];base={k:v for k,v in c.items() if k!=KEY}
    for epoch in (1,55,80):
        rgb,targets=TrainingCrops([r],tmp_path,base,epoch)[0]
        for a in ARMS:
            x,y=FactorialCrops([r],tmp_path,newplan("SHA",a)["config"],epoch)[0]
            assert torch.equal(rgb,x) and set(y)-set(targets)==({"lc055_region_counts"} if a!="BJ-PL" else set())
            assert all(torch.equal(y[k],t) for k,t in targets.items())
            if a!="BJ-PL":assert y["lc055_region_counts"].sum()==targets["heads"]

def test_shared_pool_skip_does_not_open_cuda_or_another_group(tmp_path,monkeypatch):
    import scripts.run_lc055a as r
    monkeypatch.setattr(r,"ROOT",tmp_path);monkeypatch.setattr(r,"idle",lambda:pytest.fail("no GPU"))
    ledger=[dict(dataset="SHA",arm="BJ-PL",phase="train",charged_seconds=16200.)]
    fact=r.stage("SHB","BJ-PG","train","synthetic",ledger)
    assert fact["status"]=="NO_DOMAIN_BUDGET" and fact["charged_seconds"]==0 and r.remaining(ledger,"NWPU","BJ-PG")==10800

def test_full_synthetic_factorial_statistics_original_gt_counts(tmp_path):
    # Reuse archived controls as synthetic all-equal fixture: no new model inference.
    base=[r for r in csvrows("reports/LC-054A/per_image.csv") if (r["arm"],r["seed"])==("BJ-P","42")]
    raw=[r|{"arm":a} for a in ARMS for r in base]
    assert len(raw)==5988
    out=stats(raw,[],tmp_path)
    assert len(out["paired"])==288
    for x in out["paired"]:
        assert abs(x["estimate"])<1e-11
        if x["metric"] in ("rmse","mae","game3"):assert x["resamples"]==2000 and abs(x["low95"])<1e-11 and abs(x["high95"])<1e-11
    assert all(x["candidate"]==0 and x["technical_coverage"]==3 for x in out["cross_domain"])
    assert [q["n"] for q in out["nwpu"] if q["arm"]=="BJ-PL" and q["protocol"]=="native512" and q["group"]=="empty"]==[35]
    assert all(r["beats_both"]==0 for r in out["fusion"])

def test_early_block_archived_without_fabricated_results(tmp_path,monkeypatch):
    import scripts.archive_lc055a as ar
    root=tmp_path/"run";root.mkdir();dest=tmp_path/"report";dest.mkdir()
    monkeypatch.setattr(ar,"ROOT",root);monkeypatch.setattr(ar,"DEST",dest)
    fp=dest/"freeze.json";write(fp,{"synthetic":True});monkeypatch.setattr(ar,"FREEZE",fp)
    write(root/"terminal.json",dict(status="BLOCKED",reason="synthetic shared error",training={},charged_seconds=0))
    ar.archive()
    ev=json.loads((dest/"evidence.json").read_text())
    assert ev["new_predictions"]==0 and ev["technical"]=="BLOCKED" and len(csvrows(dest/"groups.csv"))==9
    assert all(r["training"]=="NOT_RUN" for r in csvrows(dest/"groups.csv")) and not csvrows(dest/"per_image.csv")
