"""Experiment configuration, provenance and checkpoint utilities."""

import hashlib
import json
import math
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models import ResNet18_Weights

from .ema import validate_decay
from .data import PHOTOMETRIC
from .density_regression import BACKGROUND, RECOVERY
from .model import (
    CHANNEL_GATES, DEPTH8_VARIANTS, DEPTH_VARIANTS, SHIFTED_DEPTH4_VARIANTS, LoopCrowd, VARIANTS, WEIGHTS, pretrained_path,
)
from .model.refinement import REFINEMENT_MODES
from .model.mdc import MDC64, MDC64_GN, MDC64Features

DEFAULT_CONFIG = {
    "variant": "cnn_only", "seed": 42, "slots": 2, "pretrained": False,
    "density_weight": 0, "loop_embedding": False, "gradient_checkpointing": False,
    "tile_size": 512, "tile_overlap": 128, "crop_mode": "random", "batch_size": 2,
    "workers": 0, "precision": "fp32", "epochs": 1, "patience": 0, "lr": 0.0002,
    "weight_decay": 0.01, "count_threshold": 0.30, "localization_min_score": 0.05,
    "stage": "smoke_only", "label_policy": "synthetic",
    "lr_schedule": "constant", "min_lr": 0.00002, "warmup_fraction": 0.05,
    "fixed_training_horizon": False,
    "backbone_bn": "train",
    "early_loss_weight": None,
    "audit_training": False,
}


def qp_architecture(config):
    return (config.get("loop_norm") is True and config.get("depth_screen") is True
            and (config["variant"] in ("shared_4", "shifted_shared_4") or (
                 config["variant"] == "unshared_4" and density_regression_mode(config) == "dual"))
            and config["slots"] == 2
            and config["early_loss_weight"] == .25 and not any(
                config.get(key) for key in ("lcsr", "qacs", "dqs", "lcpr", "prs", "refinement")))


ABLATION = "lc042a_nwpu_arm"
LOG_TRANSFER = "lc045a_log_count_dataset"


def transfer_dataset(config):
    if LOG_TRANSFER not in config:
        return None
    dataset = config[LOG_TRANSFER]
    recipe = {k: v for k, v in config.items() if k != LOG_TRANSFER}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Both original ShanghaiTech BJ recipes have the same digest.
    if (dataset not in ("shanghaitech_a", "shanghaitech_b") or
            digest != "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2"):
        raise ValueError("LC-045A requires the original ShanghaiTech BJ recipe")
    return dataset


UJ_PROGRESSIVE = "lc046a_uj_progressive_dataset"
UJ_REPLICA = "lc053a_ujp_dataset"


def uj_dataset(config):
    if UJ_REPLICA in config:
        recipe = {k: v for k, v in config.items() if k != UJ_REPLICA}
        digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        expected = {43: "14908dff43be6f18ebba44fdccbdbfada64b9cf66e8b8ae8ca7eb1155d0900f1",
                    44: "d435e25d9c6de693a08e35a7c35e46a56daae9fe9683d665f3e9df0f27f91e0a"}
        if digest != expected.get(config.get("seed")) or config[UJ_REPLICA] not in ("shanghaitech_a", "shanghaitech_b"):
            raise ValueError("LC-053A requires an exact ShanghaiTech UJ seed 43/44 recipe")
        return config[UJ_REPLICA]
    if UJ_PROGRESSIVE not in config:
        return None
    dataset = config[UJ_PROGRESSIVE]
    recipe = {k: v for k, v in config.items() if k != UJ_PROGRESSIVE}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Both original ShanghaiTech UJ recipes have the same digest.
    if (dataset not in ("shanghaitech_a", "shanghaitech_b") or
            digest != "8b5550d3d988af8150e8ea8e79334db90d781e7670c24a2893eac29c391dc636"):
        raise ValueError("LC-046A requires the original ShanghaiTech UJ recipe")
    return dataset


MATRIX = "lc047a_dataset"
MATRIX_BIAS = {"shanghaitech_a": -4.078655882358092, "shanghaitech_b": -5.958219010372886}


def matrix_arm(config):
    if MATRIX not in config:
        return None
    name = config[MATRIX]
    recipe = {k: v for k, v in config.items() if k != MATRIX}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest == "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2":
        if name in ("shanghaitech_a", "shanghaitech_b"):
            return "BJ-R"
        if name == "nwpu_crowd":
            return "BJ-P"
    if name == "nwpu_crowd" and digest == "8b5550d3d988af8150e8ea8e79334db90d781e7670c24a2893eac29c391dc636":
        return "UJ-P"
    raise ValueError("LC-047A requires a registered dataset and exact seed-42 recipe")


PRIOR_BIAS = -6.437008363206203


def ablation_arm(config):
    if ABLATION not in config:
        return None
    recipe = {k: v for k, v in config.items() if k != ABLATION}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (config[ABLATION] not in ("BJ-I", "BJ-L", "BJ-LH", "BJ-LS") or
            digest != "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2"):
        raise ValueError("NWPU ablations require a registered arm on frozen BJ")
    return config[ABLATION]


CAPACITY = "lc048a_capacity"
CAPACITY_DATA = "lc048a_training_dataset"


L3S = "lc051a_lateral_role"
L3 = "lc050a_layer3_role"
FUSION = "lc049a_bw_role"


def capacity_arm(config):
    if L3S in config:
        role = config[L3S]
        recipe = {k: v for k, v in config.items() if k != L3S}
        digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        expected = ("094c6a37bc7a3121100b8e200c3bc3c3947fe09e7870bc5271851f07dbca823e" if role == "deploy"
                    else "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2")
        if digest != expected or role not in ("deploy", "shanghaitech_a", "shanghaitech_b"):
            raise ValueError("LC-051A requires a registered L3S role and seed-42 recipe")
        return "L3S"
    if L3 in config:
        role = config[L3]
        recipe = {k: v for k, v in config.items() if k != L3}
        digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        expected = ("094c6a37bc7a3121100b8e200c3bc3c3947fe09e7870bc5271851f07dbca823e" if role == "deploy"
                    else "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2")
        if digest != expected or role not in ("deploy", "shanghaitech_a", "shanghaitech_b"):
            raise ValueError("LC-050A requires a registered L3 role and seed-42 recipe")
        return "L3"
    if FUSION in config:
        role = config[FUSION]
        recipe = {k: v for k, v in config.items() if k != FUSION}
        digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        expected = ("094c6a37bc7a3121100b8e200c3bc3c3947fe09e7870bc5271851f07dbca823e" if role == "deploy"
                    else "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2")
        if digest != expected or role not in ("deploy", "shanghaitech_a", "shanghaitech_b", "nwpu_crowd"):
            raise ValueError("LC-049A requires a registered BW role and seed-42 recipe")
        return "BW"
    if CAPACITY not in config and CAPACITY_DATA not in config:
        return None
    recipe = {k: v for k, v in config.items() if k not in (CAPACITY, CAPACITY_DATA)}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    training = CAPACITY_DATA in config
    expected = ("39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2" if training else
                "094c6a37bc7a3121100b8e200c3bc3c3947fe09e7870bc5271851f07dbca823e")
    if digest != expected or config.get(CAPACITY) not in ("B", "W") or (
            training and config[CAPACITY_DATA] not in ("shanghaitech_a", "shanghaitech_b")):
        raise ValueError("LC-048A requires an exact registered capacity recipe")
    return config[CAPACITY]


def density_regression_mode(config):
    capacity_arm(config)
    matrix_arm(config)
    ablation_arm(config)
    transfer_dataset(config)
    uj_dataset(config)
    mode = config.get("density_regression")
    recovery = config.get("density_recovery")
    bias = config.get("density_initial_bias")
    background = config.get("density_background")
    mdc = config.get("density_mdc")
    if mdc is not None and (mdc not in (MDC64, MDC64_GN) or recovery != RECOVERY or background is not None):
        raise ValueError("LC-035A MDC-64 requires density-only BD-R without empty-crop recovery")
    if background is not None and (background != BACKGROUND or recovery != RECOVERY):
        raise ValueError("invalid LC-034A empty-crop recovery configuration")
    if recovery is not None or bias is not None:
        if mode == "dual":
            recipe = {k: v for k, v in config.items() if k not in ("density_recovery", "density_initial_bias")}
            digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if (recovery != RECOVERY or bias != -6.437008363206203 or
                    digest != "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2"):
                raise ValueError("LC-041A requires the original NWPU BJ recipe and frozen E1 prior")
        elif (recovery != RECOVERY or mode != "density" or config["variant"] != "shared_4"
                or type(bias) not in (int, float) or not math.isfinite(bias)):
            raise ValueError("invalid LC-033A density recovery configuration")
    if mode is None:
        return None
    dual = mode == "dual"
    if (mode not in ("density", "dual") or config["variant"] not in ("shared_4", "unshared_4") or config["slots"] != 2
            or config["early_loss_weight"] != .25 or config.get("backbone_bn") != "train"
            or not all(config.get(k) is True for k in ("loop_norm", "depth_screen", "continuous_time", "full_shb_train_only"))
            or any(config.get(k) for k in ("density_weight", "refinement", "lcsr", "qacs", "dqs", "lcpr", "prs",
                                           "qpr", "loop_embedding", "gradient_checkpointing", "photometric",
                                           "scale_diversity", "independent_final_block", "depth_readout_start_epoch"))
            or not all(config.get(k, False) is dual for k in ("hqr", "qp_lcu", "qpc"))):
        raise ValueError("invalid registered density or dual F4-B configuration")
    return mode


def full_shb_mode(config):
    enabled = config.get("full_shb_train_only", False)
    if type(enabled) is not bool:
        raise ValueError("full_shb_train_only must be a boolean")
    if enabled:
        shared = (qp_architecture(config) and config.get("continuous_time") is True
                  and config.get("qp_lcu") is True and type(config.get("hqr", False)) is bool)
        unshared = config["variant"] == "shifted_unshared_4" and not any(
            config.get(key) for key in ("loop_norm", "hqr", "qp_lcu", "continuous_time", "lcsr", "qacs", "dqs",
                                        "lcpr", "prs", "refinement"))
        if not (shared or unshared or density_regression_mode(config) == "density") or any(config.get(key) for key in
                ("independent_final_block", "qpr", "photometric", "scale_diversity", "loop_embedding",
                 "gradient_checkpointing", "density_weight", "depth_readout_start_epoch")):
            raise ValueError("full SHB mode requires one of the registered LC-021A architectures")
    return enabled


def continuous_time_mode(config):
    enabled = config.get("continuous_time", False)
    if type(enabled) is not bool or (enabled and density_regression_mode(config) != "density" and not (
        qp_architecture(config) and config.get("qp_lcu") is True
        and (full_shb_mode(config) or (config["variant"] == "shifted_shared_4" and config.get("hqr") is True))
        and not any(config.get(key) for key in ("qpr", "photometric", "scale_diversity"))
    )):
        raise ValueError("continuous time requires the original shifted HQR + QP-LCU recipe")
    return enabled


def independent_final_mode(config):
    enabled = config.get("independent_final_block", False)
    if type(enabled) is not bool or (enabled and (full_shb_mode(config) or not continuous_time_mode(config))):
        raise ValueError("S3+U1 requires the original shifted continuous-time HQR + QP-LCU recipe")
    return enabled


PROGRESSIVE_AUX = "lc040a_progressive_aux_v1"
BJ_REPLICA = "lc052a_bjp_dataset"


def bjp_dataset(config):
    if BJ_REPLICA not in config:
        return None
    recipe = {k: v for k, v in config.items() if k != BJ_REPLICA}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    expected = {43: "e4ee975640b11e9da9734a93d90a1e0c5157c9a4d57e7360a7f5750b32cae9a9",
                44: "6964c41a4110a71dc4df8557a4a28415bdba6fc8eb55787d696ae1a6f051c897"}
    if digest != expected.get(config.get("seed")) or config[BJ_REPLICA] not in ("shanghaitech_a", "shanghaitech_b"):
        raise ValueError("LC-052A requires a matched BJ seed 43/44 and ShanghaiTech split")
    return config[BJ_REPLICA]


def progressive_aux(config):
    if PROGRESSIVE_AUX not in config:
        return False
    # LC-026A and LC-028A share this exact seed-42 BJ configuration.
    recipe = {k: v for k, v in config.items() if k != PROGRESSIVE_AUX}
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if config[PROGRESSIVE_AUX] is not True or digest != "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2":
        raise ValueError("LC-040A requires the archived seed-42 BJ recipe")
    return True


def read_config(path, variant=None):
    overrides = json.loads(path.read_text(encoding="utf-8"))
    optional = {"ema_decay", "depth_screen", "depth_readout_start_epoch", "refinement", "loop_norm", "train_crop_size",
                "lcsr", "qacs", "dqs", "lcpr", "hqr", "prs", "qp_lcu", "qpr", "photometric", "continuous_time",
                "independent_final_block", "full_shb_train_only", "qpc", "density_regression",
                "density_recovery", "density_initial_bias", "density_background", "density_mdc", PROGRESSIVE_AUX, ABLATION,
                LOG_TRANSFER, UJ_PROGRESSIVE, MATRIX, CAPACITY, CAPACITY_DATA, FUSION, L3, L3S}
    if BJ_REPLICA in overrides:
        optional.update((BJ_REPLICA, "density_seed_replication"))
    if UJ_REPLICA in overrides:
        optional.update((UJ_REPLICA, "density_seed_replication"))
    unknown = overrides.keys() - DEFAULT_CONFIG.keys() - optional
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    config = DEFAULT_CONFIG | overrides
    if config.get("photometric") not in (None, PHOTOMETRIC):
        raise ValueError("unknown photometric policy")
    if config.get("photometric") is None:
        config.pop("photometric", None)
    if variant is not None:
        config["variant"] = variant
    if config["variant"] not in VARIANTS:
        raise ValueError("unknown model variant")
    early = config["early_loss_weight"]
    depth = config.get("depth_screen", False)
    refinement = config.get("refinement")
    if refinement is not None and (refinement not in REFINEMENT_MODES or config["variant"] not in SHIFTED_DEPTH4_VARIANTS
                                   or not depth):
        raise ValueError("refinement requires the shifted K=4 depth screen")
    loop_norm = config.get("loop_norm", False)
    unshifted_qp = config["variant"] == "shared_4" and config.get("qp_lcu") is True and qp_architecture(config)
    if type(loop_norm) is not bool or (loop_norm and (not (config["variant"] == "shifted_shared_4" or unshifted_qp
                                                         or density_regression_mode(config) in ("density", "dual"))
                                                     or not depth or refinement is not None)):
        raise ValueError("loop_norm requires an ungated shifted shared K=4 depth screen")
    lcsr = config.get("lcsr", False)
    if type(lcsr) is not bool or (lcsr and (not loop_norm or config["slots"] != 2)):
        raise ValueError("LCSR requires the two-slot loop-normalized depth screen")
    if not lcsr:
        config.pop("lcsr", None)
    qacs = config.get("qacs", False)
    if type(qacs) is not bool or (qacs and (not loop_norm or lcsr or config["slots"] != 2)):
        raise ValueError("QACS requires the two-slot loop-normalized depth screen without LCSR")
    if not qacs:
        config.pop("qacs", None)
    dqs = config.get("dqs", False)
    if type(dqs) is not bool or (dqs and (not loop_norm or lcsr or qacs or config["slots"] != 2)):
        raise ValueError("DQS requires the two-slot loop-normalized depth screen without LCSR or QACS")
    if not dqs:
        config.pop("dqs", None)
    lcpr = config.get("lcpr", False)
    if type(lcpr) is not bool or (lcpr and (not loop_norm or lcsr or qacs or dqs or config["slots"] != 2)):
        raise ValueError("LCPR requires the original two-slot loop-normalized depth screen")
    if not lcpr:
        config.pop("lcpr", None)
    hqr = config.get("hqr", False)
    if type(hqr) is not bool or (hqr and (not loop_norm or lcsr or qacs or dqs or lcpr or config["slots"] != 2)):
        raise ValueError("HQR requires the original two-slot loop-normalized depth screen")
    if not hqr:
        config.pop("hqr", None)
    prs = config.get("prs", False)
    if type(prs) is not bool or (prs and not hqr):
        raise ValueError("PRS requires HQR")
    if not prs:
        config.pop("prs", None)
    qp_lcu = config.get("qp_lcu", False)
    if type(qp_lcu) is not bool or (qp_lcu and not qp_architecture(config)):
        raise ValueError("QP-LCU requires a two-slot, ungated shared K=4 depth screen with LoopNorm and without PRS")
    if not qp_lcu:
        config.pop("qp_lcu", None)
    qpr = config.get("qpr", False)
    if type(qpr) is not bool or (qpr and (not (qp_lcu and hqr) or config["variant"] != "shifted_shared_4")):
        raise ValueError("QPR requires QP-LCU with HQR and without PRS")
    if not qpr:
        config.pop("qpr", None)
    if type(depth) is not bool or (depth and (
        config["variant"] not in (*DEPTH_VARIANTS, *SHIFTED_DEPTH4_VARIANTS) or early != .25 or config["loop_embedding"]
        or config["density_weight"] or config["gradient_checkpointing"]
    )):
        raise ValueError("depth_screen requires a supported fixed-window variant with frozen midpoint supervision")
    if config["variant"] in DEPTH8_VARIANTS and depth:
        start = config.get("depth_readout_start_epoch")
        if type(start) is not int or type(config["epochs"]) is not int or not 1 <= start <= config["epochs"]:
            raise ValueError("K=8 depth readout start must be within the training horizon")
    elif "depth_readout_start_epoch" in config:
        raise ValueError("depth_readout_start_epoch requires the K=8 screen")
    two_call = ("shared_2", "unshared_2", *(name for name in CHANNEL_GATES if name not in DEPTH_VARIANTS))
    if early is not None and (
        (not depth and config["variant"] not in two_call) or type(early) not in (int, float)
        or not math.isfinite(early) or early < 0
    ):
        raise ValueError("early_loss_weight requires a supported fixed-window model and a finite nonnegative value")
    if type(config["audit_training"]) is not bool:
        raise ValueError("audit_training must be a boolean")
    if config.get("ema_decay") is not None:
        validate_decay(config["ema_decay"])
    for name in ("slots", "tile_size", "batch_size", "epochs"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("workers", "patience", "tile_overlap"):
        if type(config[name]) is not int or config[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if config["tile_size"] < 16 or config["tile_overlap"] >= config["tile_size"]:
        raise ValueError("tile size must be at least 16 and greater than overlap")
    if "train_crop_size" in config and (type(config["train_crop_size"]) is not int or config["train_crop_size"] < 16):
        raise ValueError("train_crop_size must be an integer of at least 16")
    if not 0 <= config["localization_min_score"] <= config["count_threshold"] <= 1:
        raise ValueError("localization score floor must be no greater than the count threshold")
    if config["crop_mode"] not in ("random", "density-biased"):
        raise ValueError("unsupported crop policy")
    if config["precision"] not in ("fp32", "bf16", "fp16"):
        raise ValueError("unsupported precision")
    if config["backbone_bn"] not in ("train", "frozen"):
        raise ValueError("unsupported backbone batch normalization policy")
    if config["stage"] not in ("smoke_only", "pilot", "full_train"):
        raise ValueError("unsupported execution stage")
    if not config["label_policy"] or config["density_weight"] < 0:
        raise ValueError("set a label policy and nonnegative density weight")
    if config["lr_schedule"] not in ("constant", "warmup_cosine"):
        raise ValueError("unsupported learning-rate schedule")
    if type(config["fixed_training_horizon"]) is not bool:
        raise ValueError("fixed_training_horizon must be a boolean")
    if not math.isfinite(config["lr"]) or config["lr"] < 0:
        raise ValueError("lr must be finite and nonnegative")
    if config["lr_schedule"] == "warmup_cosine":
        if not 0 < config["min_lr"] <= config["lr"] or not 0 < config["warmup_fraction"] < 1:
            raise ValueError("warmup cosine requires 0 < min_lr <= lr and 0 < warmup_fraction < 1")
    if config["patience"] and (config["fixed_training_horizon"] or config["lr_schedule"] != "constant"):
        raise ValueError("fixed training horizons cannot use early stopping")
    if not continuous_time_mode(config):
        config.pop("continuous_time", None)
    if not independent_final_mode(config):
        config.pop("independent_final_block", None)
    if not full_shb_mode(config):
        config.pop("full_shb_train_only", None)
    if type(config.get("qpc", False)) is not bool:
        raise ValueError("qpc must be a boolean")
    if not config.get("qpc", False):
        config.pop("qpc", None)
    progressive_aux(config)
    bjp_dataset(config)
    capacity_arm(config)
    matrix_arm(config)
    ablation_arm(config)
    transfer_dataset(config)
    uj_dataset(config)
    return config


def make_model(config, initialize):
    bjp_dataset(config)
    if config.get("qpr") and (not (config.get("qp_lcu") and config.get("hqr"))
                              or config["variant"] != "shifted_shared_4"):
        raise ValueError("QPR requires QP-LCU with HQR and without PRS")
    if config.get("qp_lcu") and not qp_architecture(config):
        raise ValueError("QP-LCU requires a two-slot, ungated shared K=4 depth screen with LoopNorm and without PRS")
    if config.get("prs") and not config.get("hqr"):
        raise ValueError("PRS requires HQR")
    if config.get("dqs") and (config.get("qacs") or config.get("early_loss_weight") != .25):
        raise ValueError("DQS requires the original midpoint loss and excludes QACS")
    if config.get("lcpr") and (config.get("qacs") or config.get("early_loss_weight") != .25):
        raise ValueError("LCPR requires the original midpoint loss and excludes QACS")
    if config.get("hqr") and (config.get("qacs") or config.get("early_loss_weight") != .25):
        raise ValueError("HQR requires the original midpoint loss and excludes QACS")
    replication = config.get("density_seed_replication", False)
    if replication and (replication is not True or config["seed"] not in (42, 43, 44)
                        or density_regression_mode(config) != "dual"):
        raise ValueError("density seed replication requires a registered dual recipe and seed 42, 43 or 44")
    extra = {}
    if capacity_arm(config):
        extra["capacity"] = capacity_arm(config)
    if replication and config["variant"] == "unshared_4":
        extra["unshared_density_seeds"] = tuple(1000 * config["seed"] + i for i in (2, 3, 4))
    model = LoopCrowd(
        config["variant"], slots=config["slots"], pretrained=config["pretrained"] and initialize,
        density=config["density_weight"] > 0, loop_embedding=config["loop_embedding"],
        gradient_checkpointing=config["gradient_checkpointing"],
        freeze_backbone_bn=config.get("backbone_bn", "train") == "frozen",
        depth_screen=config.get("depth_screen", False),
        refinement=config.get("refinement"), loop_norm=config.get("loop_norm", False), lcsr=config.get("lcsr", False),
        dqs=config.get("dqs", False), lcpr=config.get("lcpr", False), hqr=config.get("hqr", False),
        qp_lcu=config.get("qp_lcu", False), continuous_time=continuous_time_mode(config),
        independent_final_block=independent_final_mode(config),
        full_shb_train_only=full_shb_mode(config),
        density_mode=density_regression_mode(config),
        **extra,
    )
    if initialize and matrix_arm(config) == "BJ-R":
        torch.nn.init.constant_(model.density.bias, MATRIX_BIAS[config[MATRIX]])
    if initialize and config.get("density_recovery") == RECOVERY:
        torch.nn.init.constant_(model.density.bias, config["density_initial_bias"])
    if initialize and config.get(ABLATION) == "BJ-I":
        torch.nn.init.constant_(model.density.bias, PRIOR_BIAS)
    if config.get("density_mdc") in (MDC64, MDC64_GN):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config["seed"])
            model.density_mdc = MDC64Features(group_norm=config["density_mdc"] == MDC64_GN)
    return model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha(model, *, prefixes=None):
    """Hash the exact tensor contents, including buffers, independent of checkpoint packaging."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if prefixes is not None and not name.startswith(prefixes):
            continue
        tensor = value.detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), tuple(tensor.shape)], separators=(",", ":"))
        digest.update(header.encode("utf-8") + b"\n")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def write_json(path, result):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _git(*args):
    process = subprocess.run(["git", *args], text=True, capture_output=True, check=False)
    return process.stdout.strip() if process.returncode == 0 else None


def weight_provenance(config, loaded):
    result = {"requested": WEIGHTS if config["pretrained"] else "random", "loaded": loaded}
    if loaded:
        url = ResNet18_Weights[WEIGHTS].url
        path = pretrained_path()
        result.update(url=url, cache_path=str(path.resolve()), sha256=file_sha(path))
    return result


def provenance(config, device, manifest=None):
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "tracked_changes": _git("status", "--porcelain", "--untracked-files=no"),
        "command": [sys.executable, *sys.argv],
        "cwd": str(Path.cwd()),
        "seed": config["seed"],
        "status": config["stage"],
        "environment": {
            "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "numpy": np.__version__, "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "data": None if manifest is None else {"manifest": str(manifest.resolve()), "sha256": file_sha(manifest)},
        "label_policy": config["label_policy"],
        "config": config,
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "lr_schedule": config.get("lr_schedule", "constant"),
        "weight_initialization": {"requested": WEIGHTS if config["pretrained"] else "random"},
        "eval_protocol": {
            "inference": "native-scale tiles with source tile and midpoint ownership",
            "count": "ownership-only candidates, strict score cutoff, no radius suppression",
            "localization": "nap_local_v1 on all in-frame tile candidates above the score floor",
            "p2pnet_nap_parity": "unavailable_upstream_evaluator",
            "nwpu_official_f1": "not_ready",
        },
    }


def checkpoint(path, payload):
    partial = path.with_suffix(".tmp")
    torch.save(payload, partial)
    partial.replace(path)


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=True)
