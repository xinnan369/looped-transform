"""Bound the single E40 EMA same-forward LCSR candidate ledger to its checkpoint."""

import json

import numpy as np

from .experiment import file_sha, write_json

STAGES = ("stage1", "early", "stage3", "final", "native_final")
SCHEMA = "lc008b2-e40-score-union-v1"
QACS_SCHEMA = "lc008c-e40-four-stage-v1"
DQS_SCHEMA = "lc008e-e40-presence-quality-v1"
LCPR_SCHEMA = "lc008f-e40-recurrent-coordinate-v1"
HQR_SCHEMA = "lc009a-e40-native-anchored-coordinate-v1"
EPOCH, EMA_STEP = 40, 7200


def capture_due(enabled, epoch, policy):
    return enabled and epoch == EPOCH and policy == "ema"


def evidence_ref(path):
    return {"sha256": file_sha(path), "bytes": path.stat().st_size}


def views_from_union(pair, ids, valid, owned, floor, cutoff):
    for column in (2, 3):
        raw = pair[:, column] > float(np.float32(floor))
        inside = raw & valid
        yield inside, inside & owned & (pair[:, column] > cutoff), ids[raw & ~valid]


class LCSRLedger:
    schema = SCHEMA
    ema_step = EMA_STEP
    epoch = EPOCH

    def __init__(self, directory, records, run, step):
        if step != self.ema_step:
            raise ValueError(f"diagnostic requires EMA step {self.ema_step}")
        directory.mkdir()
        self.directory = directory
        self.expected = [row.image_id for row in records]
        self.items = []
        self.metadata = {"schema": self.schema, "epoch": self.epoch, "policy": "ema", "ema_step": step,
                         "code_commit": run["git_commit"], "config_sha256": run["config_sha256"],
                         "manifest_sha256": run["data"]["sha256"], "ordered_image_ids": self.expected}
        self.status("collecting")

    def status(self, state, **extra):
        write_json(self.directory / "progress.json", self.metadata | {
            "status": state, "collected_images": len(self.items), **extra})

    def append(self, record, group, stages, native, outside, pairs, config):
        if tuple(stages) != STAGES[:-1] or len(native) != 1 or len(pairs) != len(stages["final"].tiles):
            raise ValueError("missing native/four-stage readout or paired tile")
        stages = stages | {"native_final": native[0]}
        if set(outside) != set(STAGES) or any(len(outside[s]) != len(pairs) for s in STAGES):
            raise ValueError("missing out-of-frame tile identity ledger")
        pair, ids, valid, owned = map(np.concatenate, zip(*pairs, strict=True))
        for stage, score_col, (mask, _, excluded) in zip(
            ("native_final", "final"), (2, 3), views_from_union(
                pair, ids, valid, owned, config["localization_min_score"], config["count_threshold"]), strict=True
        ):
            view = stages[stage]
            if (not np.array_equal(view.candidate_ids, ids[mask])
                    or not np.array_equal(view.candidates, pair[mask][:, [0, 1, score_col]])
                    or not np.array_equal(view.owned, owned[mask])
                    or not np.array_equal(np.concatenate(outside[stage]), excluded)):
                raise ValueError("the score union does not reconstruct the original final views")
        self.write_image(record, group, stages, outside, dict(
            pair_xy_scores=pair, pair_ids=ids, pair_in_frame=valid, pair_owned=owned))

    def write_image(self, record, group, stages, outside, extra):
        if len(self.items) >= len(self.expected) or record.image_id != self.expected[len(self.items)]:
            raise ValueError("candidate ledger image order or coverage differs")
        tiles = stages["final"].tiles
        arrays = dict(points=np.asarray(record.points, dtype=float).reshape(-1, 2),
                      tile_bounds=np.asarray([tile["image_xyxy"] for tile in tiles]),
                      ownership_bounds=np.asarray([tile["ownership_xyxy"] for tile in tiles])) | extra
        for stage, predictions in stages.items():
            arrays[f"{stage}_xy_score"] = predictions.candidates
            arrays[f"{stage}_ids"] = predictions.candidate_ids
            arrays[f"{stage}_owned"] = predictions.owned
            arrays[f"{stage}_out_of_frame_ids"] = np.concatenate(outside[stage])
        name = f"{len(self.items):02}.npz"
        path = self.directory / name
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
        row = {"image_id": record.image_id, "density_group": group, "gt": len(record.points),
               "tiles": len(tiles), "path": name, **evidence_ref(path)}
        with (self.directory / "images.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.items.append(row)
        self.status("collecting")

    def validate(self):
        if not self.expected or [item["image_id"] for item in self.items] != self.expected:
            raise ValueError("incomplete LCSR E40 diagnostic")
        path = self.directory / "images.jsonl"
        if [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] != self.items:
            raise ValueError("LCSR E40 image ledger differs")
        self.status("awaiting_checkpoint")
        return evidence_ref(path)

    def seal(self, checkpoint_path, epoch, step, history_ref):
        if epoch != self.epoch or step != self.ema_step:
            raise ValueError("LCSR ledger checkpoint epoch or EMA step differs")
        index = self.directory / "images.jsonl"
        if (len(self.items) != len(self.expected) or evidence_ref(index) != history_ref
                or any(evidence_ref(self.directory / row["path"]) !=
                       {key: row[key] for key in ("sha256", "bytes")} for row in self.items)):
            raise ValueError("LCSR image index or candidate artifact changed after validation")
        self.status("complete", image_index=history_ref, checkpoint=evidence_ref(checkpoint_path))


class QACSLedger(LCSRLedger):
    """The same epoch/checkpoint seal with four ordinary native readouts."""

    schema = QACS_SCHEMA

    def append(self, record, group, stages, native, outside, pairs, config):
        self.require_native_views(stages, native, outside, pairs)
        self.write_image(record, group, stages, outside, {})

    def require_native_views(self, stages, native, outside, pairs):
        if (tuple(stages) != STAGES[:-1] or native or pairs or set(outside) != set(stages)
                or any(len(outside[stage]) != len(stages[stage].tiles) or stages[stage].candidate_ids is None
                       for stage in stages)):
            raise ValueError("diagnostic requires four ordinary native tile/slot ledgers")


class DQSLedger(QACSLedger):
    """Seal final q and fused scores in exactly the original final p population."""

    schema = DQS_SCHEMA

    def append(self, record, group, stages, native, outside, pairs, config):
        self.require_native_views(stages, native, outside, pairs)
        final = stages["final"]
        fused = final.fused_candidates()
        q = final.quality_scores
        if (q.dtype != np.float32 or not np.isfinite(q).all() or np.any((q < 0) | (q > 1))
                or np.any(final.candidates[:, 2] <= float(np.float32(config["localization_min_score"])))):
            raise ValueError("invalid DQS quality or changed raw population")
        self.write_image(record, group, stages, outside, dict(final_quality=q, final_fused_score=fused[:, 2]))


class LCPRLedger(QACSLedger):
    schema = LCPR_SCHEMA
    pair_stages = {"stage3", "final"}
    additional_fields = ()

    def append(self, record, group, stages, native, outside, pairs, config):
        self.require_native_views(stages, native, outside, None)
        if pairs is None or set(pairs) != self.pair_stages:
            raise ValueError("coordinate diagnostic has incomplete same-forward stage views")
        extra = {}
        for stage, tiles in pairs.items():
            if len(tiles) != len(stages[stage].tiles):
                raise ValueError("LCPR paired tiles have incomplete coverage")
            xy, p, ids, visible, owned, *extra_fields = map(np.concatenate, zip(*tiles, strict=True))
            inside = visible[:, 0]
            actual = stages[stage]
            if (not np.array_equal(actual.candidates, np.column_stack((xy[inside, 0], p[inside])))
                    or not np.array_equal(actual.candidate_ids, ids[inside])
                    or not np.array_equal(actual.owned, owned[inside, 0])
                    or not np.array_equal(np.concatenate(outside[stage]), ids[~inside])):
                raise ValueError("LCPR coordinate union does not reconstruct the official view")
            extra.update({f"{stage}_pair_{k}": v for k, v in dict(xy=xy, p=p, ids=ids, visible=visible, owned=owned).items()})
            extra.update({f"{stage}_pair_{key}": value for key, value in
                          zip(self.additional_fields, extra_fields, strict=True)})
        self.write_image(record, group, stages, outside, extra)


class HQRLedger(LCPRLedger):
    schema = HQR_SCHEMA
    pair_stages = {"final"}
    additional_fields = ("native_logits", "residual_logits", "refined_offsets")


class PairedLedger:
    def __init__(self, directory, records, run, step, *, epoch):
        if epoch not in (40, 160):
            raise ValueError("LC-009G capture is restricted to E40 and E160")
        self.epoch, self.ema_step = epoch, epoch * 45
        super().__init__(directory, records, run, step)


class PairedHQRLedger(PairedLedger, HQRLedger):
    pass


class PairedNativeLedger(PairedLedger, QACSLedger):
    pass


class SHADevelopmentLedger(QACSLedger):
    schema = "lc014a-sha-e40-native-v1"
    epoch, ema_step = 40, 5400


class SHBAblationLedger(QACSLedger):
    schema = "lc015b-shb-m0-e40-native-v1"
    epoch, ema_step = 40, 7200


class SHBFactorialLedger(QACSLedger):
    schema = "lc016a-shb-factorial-e40-native-v1"
    epoch, ema_step = 40, 7200
