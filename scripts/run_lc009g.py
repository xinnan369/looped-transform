"""Run the owner-directed batch-8 LC-009G arms using the existing fit path."""

import argparse
import hashlib
from pathlib import Path
import shutil

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.data import training_spacings
from loopcrowd.experiment import file_sha, read_config, write_json
from loopcrowd.manifest import read_manifest
from loopcrowd.model import pretrained_path
from loopcrowd.training import fit
from scripts.prepare_lc007i import exposure
from scripts.run_lc007d import ScreenBudget, background_snapshot, git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc007i import EXPOSURE_FIELDS
from scripts.run_lc008a import SCREEN, data_inputs
from scripts.run_lc008b2 import require_clean_checkout


SCOPE = "LC009G_two_fresh_seed43_batch8_QPR_U768_GPU_training"
PARENT = "a458d57476a73638665eb4ef91b3de6164d6c0be"
DIRECTIVE = "https://github.com/xinnan369/looped-transform/issues/69#issuecomment-7314244118"
ARMS = ("QPR", "Unshared")
RECIPES = {arm:Path(f"configs/lc009g_{arm.lower()}.json") for arm in ARMS}
QPR_PLAN = Path("configs/lc009f_launch.json")
HEADROOM = 4 * 1024**3
EPOCHS, STEPS = 160, 45
TOTAL = EPOCHS * STEPS


class PairedBudget(ScreenBudget):
    def check(self, operation=None):
        if operation == "train_batch" and self.updates >= self.limits["total_updates"]:
            raise RuntimeError("LC-009G successful-update cap reached")
        if self.active and torch.cuda.mem_get_info(self.device)[0] < HEADROOM:
            raise RuntimeError("LC-009G physical CUDA free memory fell below 4 GiB")


def bound_recipes():
    plan = read_json(SCREEN)
    spec = plan["cases"]["U768"]
    original = Path(spec["path"])
    reference = Path(spec["archive"])/"run_evidence.json"
    require_file(reference,spec["evidence_sha256"])
    evidence=read_json(reference)
    manifest=evidence["case"]["manifest"]
    original_manifest=original.with_name("run_manifest.json")
    if original_manifest != Path(manifest["path"]):
        raise ValueError("historical Unshared manifest location differs")
    require_file(original_manifest,manifest["sha256"],manifest["bytes"])
    require_file(original,spec["sha256"],spec["bytes"])
    historical=read_json(original_manifest)
    old_qpr=read_config(Path("configs/lc009f_qpr.json"))
    old_u=historical["config"]
    if (historical["git_commit"]!=spec["source_commit"] or historical["config_sha256"]!=json_digest(old_u)
            or historical["data"]["sha256"]!=plan["manifest_sha256"]
            or historical["weight_initialization"]["sha256"]!=read_json(QPR_PLAN)["weight_sha256"]):
        raise ValueError("historical Unshared recipe provenance differs")
    originals=dict(QPR=old_qpr,Unshared=old_u)
    recipes={arm:read_config(path) for arm,path in RECIPES.items()}
    for arm,recipe in recipes.items():
        if recipe != originals[arm]|{"seed":43,"batch_size":8,"epochs":EPOCHS}:
            raise ValueError(f"{arm} differs from the historical recipe plus the three owner overrides")
    excluded={"variant","loop_norm","hqr","qp_lcu","qpr"}
    if {k:v for k,v in old_qpr.items() if k not in excluded} != {k:v for k,v in old_u.items() if k not in excluded}:
        raise ValueError("The original paired common recipes differ")
    return recipes,evidence,dict(manifest=manifest,checkpoint_sha256=spec["sha256"],
                                recipe_sha256=historical["config_sha256"],execution_commit=spec["source_commit"])


def authorize(owner):
    revision,tree=git("rev-parse","HEAD"),git("rev-parse","HEAD^{tree}")
    git("merge-base","--is-ancestor",PARENT,revision)
    expected=dict(code_commit=revision,source_tree=tree,scope=SCOPE,directive=DIRECTIVE,
                  epochs=EPOCHS,updates_per_arm=TOTAL,arms=list(ARMS),
                  legacy_wall_cap_waived=True)
    if any(owner.get(key)!=value for key,value in expected.items()) or not owner.get("authorized_at"):
        raise ValueError("owner direction does not bind the exact LC-009G launch")
    require_clean_checkout()
    return revision


def execute(arm, manifest, output, owner_path, paired_root):
    owner=read_json(owner_path)
    revision=authorize(owner)
    output.mkdir()
    device=torch.device("cuda:0")
    budget=PairedBudget({"total_updates":TOTAL},output/"gpu_phases.jsonl",device)
    budget.case=arm
    status=dict(execution="in_progress",code_commit=revision,external_download_bytes=0)
    try:
        recipes,old_u,provenance=bound_recipes()
        old_qpr=read_json(Path("reports/LC-009F/training_results/evidence.json"))["execution"]
        reference=old_qpr if arm=="QPR" else old_u["execution"]
        projection=4*reference["peak_reserved_bytes"]
        expected_config=owner["recipe_sha256"][arm]
        if expected_config!=file_sha(RECIPES[arm]):
            raise ValueError("owner record and selected recipe bytes disagree")
        qpr_plan=read_json(QPR_PLAN)
        require_file(pretrained_path(),qpr_plan["weight_sha256"])
        plan=read_json(SCREEN)
        val,_=data_inputs(manifest,plan)
        train=read_manifest(manifest,splits=("train",))
        if (len(train),len(val))!=(360,40) or any(not (manifest.parent/r.image_path).is_file() for r in (*train,*val)):
            raise ValueError("the locally cached ShanghaiTech B cohort is unavailable")
        spacing=hashlib.sha256()
        values=training_spacings(train)
        for row,distances in zip(train,values,strict=True):
            spacing.update(bytes.fromhex(json_digest([row.dataset,row.image_id,len(distances)])))
            spacing.update(distances.astype("<f8",copy=False).tobytes())
        if sum(map(len,values))!=44856 or spacing.hexdigest()!=qpr_plan["spacing_sha256"]:
            raise ValueError("original training spacing changed")
        recipe=recipes[arm]
        planned=list(exposure(train,manifest.parent,recipe,expected_steps=STEPS,expected_warmup=360))
        expected=dict(trajectory=[(r["crop_order_sha256"],r["learning_rates_sha256"]) for r in planned],
                      crop_exposure=[{k:r[k] for k in EXPOSURE_FIELDS} for r in planned])
        if arm=="Unshared":
            other=paired_root/"QPR/run"
            qpr=read_json(other/"train/run_manifest.json")
            if qpr["execution"]!="completed" or qpr["global_step"]!=TOTAL or read_json(other/"exposure.json")!=planned:
                raise ValueError("completed QPR and planned Unshared exposure differ")
            expected["initial_backbone_sha256"]=qpr["paired_initialization"]["backbone_sha256"]
        write_json(output/"exposure.json",planned)
        write_json(output/"launch_inputs.json",dict(arm=arm,recipe=recipe,config_sha256=json_digest(recipe),
                   manifest_sha256=plan["manifest_sha256"],weight_sha256=qpr_plan["weight_sha256"],
                   original_training_spacing_sha256=spacing.hexdigest(),historical_unshared=provenance,
                   ordinary_launch_checks=True,cpu_preflight="SKIPPED_BY_OWNER"))
        with budget.phase("device_preflight"):
            if shutil.disk_usage(output).free < 3*1024**3:
                raise RuntimeError("insufficient disk for local checkpoints and metrics")
            if (torch.cuda.device_count()!=1 or "3090" not in torch.cuda.get_device_name(device)
                    or not torch.cuda.is_bf16_supported()):
                raise RuntimeError("the scoped RTX 3090 BF16 device is unavailable")
            free,total=torch.cuda.mem_get_info(device)
            write_json(output/"device_memory_start.json",dict(free_bytes=free,total_bytes=total,
                historical_peak_scaled_x4_bytes=projection,required_free_bytes=projection+HEADROOM))
            (output/"background_start.txt").write_text(background_snapshot(),encoding="utf-8")
            if free < projection+HEADROOM:
                raise RuntimeError("insufficient free memory for the historical batch scaling proxy plus 4 GiB")
            budget.active=True
        require_clean_checkout()
        run=fit(recipe,manifest,output/"train",device,guard=budget,expected=expected,capture_paired=True)
        if (run["execution"],run["completed_epochs"],run["global_step"],budget.updates)!=("completed",EPOCHS,TOTAL,TOTAL):
            raise ValueError("completed optimizer or epoch denominator differs")
        for epoch in (40,EPOCHS):
            ledger=read_json(output/"train"/f"paired_e{epoch}_ema"/"progress.json")
            if (ledger["status"],ledger["ema_step"],ledger["collected_images"])!=("complete",epoch*STEPS,40):
                raise ValueError(f"scheduled E{epoch} seal is incomplete")
        with budget.phase("cleanup"):
            free,total=torch.cuda.mem_get_info(device)
            write_json(output/"device_memory_end.json",dict(free_bytes=free,total_bytes=total))
            (output/"background_end.txt").write_text(background_snapshot(),encoding="utf-8")
        status["execution"]="completed"
    except BaseException as error:
        status.update(execution="stopped",reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output/"queue_progress.json",status|budget.totals())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=ARMS,required=True)
    for key in ("manifest","output","authorization","paired-root"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    execute(args.arm,args.manifest,args.output,args.authorization,args.paired_root)


if __name__=="__main__":
    main()
