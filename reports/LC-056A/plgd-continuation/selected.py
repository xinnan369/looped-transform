"""Owner-selected two-cell continuation; calls only the previously frozen LC-056A stages."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from shutil import disk_usage

import numpy as np
import torch
from scripts import run_lc056a as frozen
from scripts.prepare_lc054a import SIZES
from scripts.prepare_lc056a import N, STEPS

PUB = Path(__file__).resolve().parents[3]
REL = "reports/LC-056A/plgd-continuation"
BASE = "e35b2cb150f967e6d43d639cfbf5548ad0390da8"
EXEC = "4c1b0c8407b6ff9b4b43e01b57b12237c608cbd0"
TARGET = (("SHB", "BJ-PLG-D"), ("NWPU", "BJ-PLG-D"))
KEYS = tuple("/".join(cell) for cell in TARGET)
SCOPE = "LC-056A-R2-OWNER-PLGD-2"
ROOT = frozen.ROOT
need, read, put, ref = frozen.need, frozen.loadnow, frozen.receipt, frozen.ref
EXPECTED = {
    "sha-checkpoint.json": "ce01830b6778262e5c1e283dae2b58e8f1dc430bae8b80ff6a491e003c240f3b",
    "awaiting-owner.json": "f966f93972969722aabf073e101820dcf1bb631e78a894182606254e54d55e97",
    "sha_training_sealed.json": "1114ce4cda112a1e02d87a5040477104cb3f04f543ee0df8d2e28d8bc4faf983",
    "training-status.json": "22a299b78fafff7862f472e1d6cfe207d17f1d5671df2b73a5adc4fa39a9b449",
    "eval-status.json": "22a299b78fafff7862f472e1d6cfe207d17f1d5671df2b73a5adc4fa39a9b449",
    "resources.json": "bc7c4a14f4dbaa334204148df6a291b610d5754190313de99201f766fa149fe9",
}
IMMUTABLE = ("sha-checkpoint.json", "awaiting-owner.json", "sha_training_sealed.json")
OK_END = {"COMPLETED", "NONFINITE", "OOM", "TIMEOUT", "NO_DOMAIN_BUDGET"}


def pubgit(*args):
    return subprocess.check_output(["git", *args], cwd=PUB, text=True).strip()


def probe(release):
    need(re.fullmatch("[0-9a-f]{40}", release) and pubgit("rev-parse", "HEAD") == release, "scope release mismatch")
    need(pubgit("rev-parse", "HEAD^") == BASE, "wrong parent for amendment")
    need(not pubgit("status", "--porcelain", "--", REL), "amendment dirty")
    need(set(pubgit("diff", "--name-only", BASE, release).splitlines()) ==
         {REL + "/" + n for n in ("selected.py", "worker.sh", "README.md")}, "release changes not scope-only")
    need(disk_usage(ROOT.parent).free > 3 * 2**30, "less than 3 GiB runtime headroom")
    need(not torch.cuda.is_initialized(), "preflight must not initialize CUDA")
    f, revision = frozen.verified_revision()
    need(revision == EXEC and int(frozen.CAP) == 64800, "execution commit or budget changed")
    old = {s: ref(ROOT / s)["sha256"] for s in EXPECTED}
    need(old == EXPECTED, "published SHA gate snapshot changed")
    for s in ("terminal.json", "stopped_dispositions.json", "all_training_sealed.json", "owner-continuation.json",
              "continuation-claimed.json", "selected-continuation.json", "selected-scope-held-snapshot.json"):
        need(not (ROOT / s).exists(), "unexpected existing claim/barrier: " + s)
    allkeys = ["/".join(c) for c in frozen.ORDER]
    sha = {k for k in allkeys if k.startswith("SHA/")}
    excluded = [k for k in allkeys if k not in sha and k not in KEYS]
    need(len(sha) == 4 and len(excluded) == 6 and len(allkeys) == 12, "original matrix changed")
    for ds, arm in frozen.ORDER:
        if ds != "SHA":
            need(not (ROOT / (ds + "_" + arm)).exists(), "non-SHA worker already exists")
    train, ev, ledger = (read(ROOT / p) for p in ("training-status.json", "eval-status.json", "resources.json"))
    head = read(ROOT / "sha_training_sealed.json")
    need(train == ev == {k: "COMPLETED" for k in sha} and head["training"] == train and set(head["successful_seals"]) == sha, "SHA coverage incomplete")
    need(len(ledger) == 8 and {(r["dataset"] + "/" + r["arm"], r["phase"]) for r in ledger} ==
         {(k, p) for k in sha for p in ("train", "eval")} and all(r["status"] == "COMPLETED" for r in ledger), "SHA ledger incomplete")
    for r in ledger:
        folder = ROOT / (r["dataset"] + "_" + r["arm"])
        need(read(folder / (r["phase"] + "-exit.json")) == r and ref(folder / (r["phase"] + ".log")) == r["log"], "prior exit or log changed")
    hold, score = read(ROOT / "awaiting-owner.json"), read(ROOT / "sha-checkpoint.json")
    need(hold["status"] == "HELD_AFTER_SHA" and hold["unstarted"] == 8 and hold["checkpoint"] == ref(ROOT / "sha-checkpoint.json"), "wrong hold")
    need(score["results"] == frozen.sha_checkpoint(ev)["results"] and score["proceed_automatically"] is False, "original SHA gate changed")
    ready, adm = read(frozen.READY / "ready.json"), read(ROOT / "admission.json")
    need(ready["revision"] == adm["revision"] == EXEC and ready["freeze"] == adm["freeze"] == ref(frozen.FREEZE) and
         ready["private_cohort_refs"] == adm["private_cohort_refs"], "cohort or freeze reference mismatch")
    for ds in frozen.DS:
        need(ref(ROOT / ("private-" + ds + ".npz")) == adm["private_cohort_refs"][ds] == ref(frozen.READY / ("private-" + ds + ".npz")), "private cache changed")
    details = {}
    for ds, arm in TARGET:
        key = ds + "/" + arm
        manifest = frozen.manifest(ds)
        plan = frozen.newplan(ds, arm)
        need(plan["config"]["seed"] == 42 and plan["config_sha256"] == f["init"][key]["config_sha256"], "seed/config drift")
        count = 0
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item.get("split") != "train":
                    continue
                path = Path(item["image_path"])
                need((path if path.is_absolute() else manifest.parent / path).is_file(), "selected train image not accessible")
                count += 1
        with np.load(ROOT / ("private-" + ds + ".npz"), allow_pickle=False) as data:
            paths = data["paths"]
            need(len(paths) == SIZES[ds] and all(Path(str(p)).is_file() for p in paths), "evaluation images not accessible")
        need(count == N[ds], "train count drift")
        details[key] = dict(train_images=count, evaluation_images=SIZES[ds], epochs=80, seed=42,
                            optimizer_steps=80 * STEPS[ds], config_sha256=plan["config_sha256"])
    return dict(scope=SCOPE, release=release, frozen_execution=EXEC, held_checkpoint=EXPECTED["sha-checkpoint.json"],
                train_order=list(KEYS), eval_order=list(KEYS), sent_to_worker=details, excluded=excluded,
                hidden_test=False, prior_gpu_seconds=sum(r["charged_seconds"] for r in ledger),
                prior_ledger_sha256=EXPECTED["resources.json"], no_all_eight_release=True)


def run(plan, owner_message):
    need(isinstance(owner_message, str) and re.fullmatch("Sentinel_[a-zA-Z0-9_]+", owner_message), "owner authorization missing")
    # Same pre-admission guard as the original held-mode scheduler.
    for i in range(3):
        frozen.idle()
        if i < 2:
            time.sleep(2)
    with (ROOT / "continuation-claimed.json").open("x", encoding="utf8") as fp:
        json.dump(dict(scope=SCOPE, release=plan["release"], supervisor=os.getpid(), at=frozen.timestamp(),
                       owner_message_id=owner_message, allowed=list(KEYS), full_eight_authorized=False), fp)
    train, ev, ledger = (read(ROOT / p) for p in ("training-status.json", "eval-status.json", "resources.json"))
    seals = dict(read(ROOT / "sha_training_sealed.json")["successful_seals"])
    put(ROOT / "selected-scope-held-snapshot.json", dict(raw_receipt_hashes=EXPECTED, training=dict(train), evaluation=dict(ev), resources=list(ledger)))
    put(ROOT / "selected-continuation.json", plan | dict(accepted=frozen.timestamp(), supervisor=os.getpid()))
    excluded = {k: "NOT_RUN_OWNER_SCOPE" for k in plan["excluded"]}
    ranks = ["/".join(x) for x in frozen.ORDER]
    train.update(excluded)
    ev.update(excluded)

    def immutable():
        need(all(ref(ROOT / s)["sha256"] == EXPECTED[s] for s in IMMUTABLE), "original held evidence changed")
        need(all(not (ROOT / k.replace("/", "_")).exists() for k in excluded), "excluded cell unexpectedly exists")

    def selected_stage(ds, arm, phase):
        k = ds + "/" + arm
        need((ds, arm) in TARGET and not any(r["dataset"] == ds and r["arm"] == arm and r["phase"] == phase for r in ledger), "outside allowlist or duplicate stage")
        immutable()
        dest = train if phase == "train" else ev
        need(k not in dest and not (ROOT / (ds + "_" + arm) / (phase + "-request.json")).exists(), "phase already requested")
        item = frozen.stage(ds, arm, phase, EXEC, ledger)
        dest[k] = item["status"]
        put(ROOT / ("training-status.json" if phase == "train" else "eval-status.json"), dest)
        need(item["status"] in OK_END, item["error"] or "shared execution stop")
        if item["status"] != "COMPLETED":
            frozen.idle()

    try:
        for ds, arm in TARGET:
            selected_stage(ds, arm, "train")
        for ds, arm in TARGET:
            k = ds + "/" + arm
            if train[k] == "COMPLETED":
                model, seal = frozen.deployed(ds, arm)
                seals[k] = seal
                del model
        need(set(train) == set(ranks) and not (ROOT / "all_training_sealed.json").exists(), "incomplete/duplicate disposition barrier")
        put(ROOT / "all_training_sealed.json", dict(scope=SCOPE, complete_training_dispositions=len(train),
            training=dict(train), successful_seals=dict(seals), excluded_owner_scope=sorted(excluded),
            actual_complete_training=len(seals), sealed_at=frozen.timestamp()))
        for ds, arm in TARGET:
            k = ds + "/" + arm
            if k in seals:
                selected_stage(ds, arm, "eval")
            else:
                ev[k] = "NOT_RUN_NO_TRAIN_SEAL"
        immutable()
        put(ROOT / "eval-status.json", ev)
        result = "COMPLETE_SELECTED" if all(train[k] == ev[k] == "COMPLETED" for k in KEYS) else "PARTIAL_SELECTED"
        terminal = dict(status="PARTIAL", selected_scope_status=result, scope=SCOPE, scope_release=plan["release"],
                        training=train, evaluation=ev, prior_hold_retained=True, charged_seconds=sum(r["charged_seconds"] for r in ledger), ended=frozen.timestamp())
        put(ROOT / "terminal.json", terminal)
        print("SELECTED_TERMINAL", result, terminal["ended"], flush=True)
    except BaseException as exc:
        status = {k: train.get(k, "NOT_RUN_SHARED_STOP") for k in ranks}
        put(ROOT / "stopped_dispositions.json", dict(scope=SCOPE, training=status, successful_seals=seals,
            further_scoring_permitted=False, ended=frozen.timestamp()))
        put(ROOT / "terminal.json", dict(status="BLOCKED", scope=SCOPE, reason=type(exc).__name__ + ": " + str(exc),
            training=status, evaluation=ev, charged_seconds=sum(r["charged_seconds"] for r in ledger), ended=frozen.timestamp()))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "run"))
    parser.add_argument("release")
    parser.add_argument("owner_message", nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan = probe(args.release)
    print("SELECTED_CPU_CHECK", json.dumps(plan, sort_keys=True), flush=True)
    if args.mode == "run":
        run(plan, args.owner_message)
