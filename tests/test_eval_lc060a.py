"""Synthetic-only tests: no local cohorts, models, network, checkpoints or CUDA."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import eval_lc060a as e


def seal(a,s):
    g=dict(arm=a,seed=s,epoch=80,steps=4000,training_commit="a"*40,
           deployment_parameters=e.DEPLOY[a],training_parameters=e.DEPLOY[a]+1946)
    for k in ("config_sha256","checkpoint_sha256","joint_sha256","deployment_sha256"):
        g[k]="d"*64
    return g


def bundle():
    return dict(status="ALL_TRAINING_SEALED",parent=e.PARENT,freeze_sha256="f"*64,
                groups={e.group_name(a,s):seal(a,s) for a,s in e.ORDER})


def rows(n=7):
    rr=[]
    for s in e.SEEDS:
        for ai,a in enumerate(e.ARMS):
            for i in range(n):
                orig=27+i
                clean=orig-int(i==0)
                pred=orig+((i+2)*(ai+2)+(s-42))%13-6
                g0=abs(pred-clean)
                rr.append(dict(dataset="SHB",arm=a,seed=s,id=f"test/IMG_{i+1}",protocol="native512",
                    source="measured",width=1024,height=768,original_gt=orig,cleaned_gt=clean,tiles=6,
                    tile_size=512,physical_tiles=6,mass_error=0,predicted=pred,
                    game0=g0,game1=g0+1,game2=g0+2,game3=g0+3))
    return rr


ALL={(a,s) for a in e.ARMS for s in e.SEEDS}


class TestScoring(unittest.TestCase):
    def test_all_nine_before_eval(self):
        b=bundle()
        self.assertEqual(len(e.check_bundle(b,"f"*64)),9)
        for key,val in (("epoch",79),("steps",3999),("seed",41),("deployment_parameters",0),
                        ("joint_sha256","abc"),("training_commit","unknown")):
            bad=deepcopy(b);bad["groups"]["s44-E3"][key]=val
            with self.subTest(key=key), self.assertRaises(ValueError):
                e.check_bundle(bad,"f"*64)
        for key,val in (("parent","old"),("status","PARTIAL"),("freeze_sha256","a"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                e.check_bundle(dict(b,**{key:val}),"f"*64)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); f=root/"freeze.json"; e.write_json_x(f,{})
            b["freeze_sha256"]=e.digest(f); del b["groups"]["s44-E3"]
            e.write_json_x(root/"all_training_sealed.json",b)
            with patch.object(e,"historical",side_effect=AssertionError("read before barrier")), self.assertRaises(ValueError):
                e.evaluate(root,root/"unavailable",f)

    def test_registration_and_alignment(self):
        r=rows();e.indexed(r,ALL,7)
        bads=[r[:-1],r+[r[0]],[v for v in r if not(v["arm"]=="U" and v["seed"]==44)]]
        for k,v in (("arm","BJ-P"),("protocol","adaptive"),("id","C:/case/foo"),("source","copied"),
                    ("physical_tiles",0),("tile_size",1024),("width",1000),("predicted",float("nan")),
                    ("game2",float("inf")),("mass_error",2),("game0",7),("game3",-1)):
            z=list(r);z[0]=dict(r[0],**{k:v});bads.append(z)
        for z in bads:
            with self.subTest(zlen=len(z)), self.assertRaises((ValueError,KeyError)):
                e.indexed(z,ALL,7)
        cells=e.indexed(r,ALL,7);cells.pop(("U",44))
        with self.assertRaises(ValueError):
            e.paired_stats(cells,n=7)

    def test_core_numbers(self):
        arr=np.array([[-3.,4.,5.,6.,7.],[1.,1.,2.,3.,4.]])
        self.assertTrue(np.allclose(e.measure(arr),[2.,math.sqrt(5.),2.5,3.5,4.5,5.5,-1.]))
        cells=e.indexed(rows(),ALL,7)
        t=e.paired_stats(cells,n=7)
        self.assertEqual([len(t[x]) for x in ("per_image","seed_metrics","summary","paired","mae_ci")],
                         [15*7,15,35,140,20])
        self.assertFalse(any({"predicted","original_gt","cleaned_gt","path"} & r.keys() for r in t["per_image"]))
        raw=[r["mae"] for r in t["seed_metrics"] if r["arm"]=="E1"]
        sd=next(r["sample_sd"] for r in t["summary"] if r["arm"]=="E1" and r["metric"]=="mae")
        self.assertAlmostEqual(sd,math.sqrt(sum((x-sum(raw)/3)**2 for x in raw)/2))
        # Predicted-original vs cleaned: first row has a removed point, so GAME0 != abs error.
        p=t["per_image"][0]
        self.assertNotEqual(abs(p["signed_error"]),p["game0"])

    def test_exact_paired_indices_bootstrap_order_and_direction(self):
        r=rows();cells=e.indexed(r,ALL,7); tables=e.paired_stats(cells,n=7)
        shuffled=e.paired_stats(e.indexed(list(reversed(r)),ALL,7),n=7)
        self.assertEqual(tables,shuffled)
        ids=sorted(cells["B",42])
        for l,rr,role in e.CONTRASTS:
            dv=np.asarray([[abs(cells[l,s][i][1][0])-abs(cells[rr,s][i][1][0]) for i in ids] for s in e.SEEDS])
            rng=np.random.Generator(np.random.PCG64(2000))
            manual=[]
            for _ in range(2000):
                ix=rng.integers(7,size=7);manual.append([float(np.mean(x[ix])) for x in dv])
            manual=np.asarray(manual)
            for z,s in enumerate((*e.SEEDS,"seed_mean")):
                row=next(q for q in tables["mae_ci"] if q["contrast"]==l+"-"+rr and q["seed"]==s)
                self.assertEqual(row["role"],role)
                sample=manual[:,z] if z<3 else manual.mean(axis=1)
                self.assertTrue(np.allclose([row["lo"],row["hi"]],np.quantile(sample,[.025,.975]),rtol=0,atol=1e-12))
                self.assertAlmostEqual(row["estimate"],dv[z].mean() if z<3 else dv.mean())

    def test_complexity_and_five_row_table(self):
        groups=bundle()["groups"]
        fact={a:dict(training_parameters=e.DEPLOY[a]+1946,deployment_parameters=e.DEPLOY[a],
                     dense_flops=40364195840 if a in ("B","U") else 123456789) for a in e.ARMS}
        t=e.paired_stats(e.indexed(rows(),ALL,7),7)
        t["complexity"]=e.complexity_rows({"complexity":fact},groups)
        self.assertEqual(t["complexity"][0]["delta_deploy_vs_B"],528)
        tab=e.paper_table(t)
        self.assertEqual(len([l for l in tab.splitlines() if l.startswith("| ")]),6)
        self.assertIn("conditional on the fitted models",tab)
        bad=deepcopy(fact);bad["B"]["dense_flops"]=12
        with self.assertRaises(ValueError):
            e.complexity_rows(bad,groups)


if __name__=="__main__":
    unittest.main()
