"""CPU seed-control and checkpoint audit. Only hash existing checkpoint bytes."""
from scripts.prepare_lc053a import (Path, DATASETS, OLD, REF, read, json_digest, init, state_sha,
                                    history, evidence_ref, torch)


def main():
    legacy=read(Path("reports/LC-037A/freeze.json"))
    for ds in DATASETS:
        tag=ds.tag
        old=read(OLD/"freeze.json")["datasets"][tag]
        total=0
        seals=[]
        for a in ("BJ","UJ"):
            p=old["legacy_initialization"][a]
            m,rng=init(p["config"])
            assert state_sha(m)==p["initial_sha256"] and json_digest(rng.tolist())==p["rng_sha256"]
            seal=legacy["checkpoints"][tag][a]
            assert seal["training_manifest"]==old["derived_manifest"]
            assert state_sha(init(seal["recipe"])[0])==p["initial_sha256"]
            seals.append(seal)
        for k,p in old["plans"].items():
            m,rng=init(p["config"])
            assert state_sha(m)==p["initial_sha256"] and json_digest(rng.tolist())==p["rng_sha256"]
            history(ds,k,p,old)
            seals.append(read(OLD/tag/"training/sealed.json")[k])
        for n,k in (("040","BJ-P"),("046","UJ-P")):
            root=Path("reports/LC-"+n+"A")
            f=read(root/"freeze.json")["datasets"][tag]
            p=f["plans"][k]
            m,rng=init(p["config"])
            assert state_sha(m)==p["initial_sha256"] and json_digest(rng.tolist())==p["rng_sha256"]
            seal=read(root/tag/"training/sealed.json")[k]
            assert f["derived_manifest"]==old["derived_manifest"] and seal["config_sha256"]==json_digest(p["config"])
            seals.append(seal)
        parent=Path("reports/LC-052A")
        for k in ("BJ-P43","BJ-P44"):
            seal=read(parent/(tag+"-"+k)/"training/sealed.json")[k]
            plan=read(parent/"freeze.json")["datasets"][tag]["plans"][k]
            assert seal["config_sha256"]==json_digest(plan["config"])
            seals.append(seal)
        for s in seals:
            path=Path(s["checkpoint_path"])
            assert s["epoch"]==80 and s["ema_step"]==ds.steps*80 and len(s["model_state_sha256"])==64
            if path.is_file():
                assert evidence_ref(path)==s["checkpoint"]
                total+=1
        print(tag,"ten archived states and seals PASS, local checkpoint bytes verified",total,"of",len(seals))


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
