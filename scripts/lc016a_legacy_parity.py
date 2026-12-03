"""Fingerprint deterministic legacy code paths in either the base or current checkout."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.data import TrainingCrops
from loopcrowd.experiment import make_model, read_config, state_sha
from loopcrowd.manifest import Record
from loopcrowd.qp_lcu import selection
from loopcrowd.targets import point_targets
from loopcrowd.training import supervised_point_loss
from scripts.run_lc015b import local_case
from test_lc009e import single


def fingerprint(pairs):
    digest = hashlib.sha256()
    for name, value in pairs:
        tensor = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode() + b"\n")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def digests():
    torch.set_num_threads(2)
    evidence = {}
    x = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64)
    configs = {arm: json.loads((local_case(arm) / "run_manifest.json").read_text())["config"]
               for arm in ("M1", "M2", "M3", "M4", "U")}
    configs["M0"] = configs["M1"] | {"variant": "shared_4"}
    for arm, config in configs.items():
        torch.manual_seed(42)
        model = make_model(config, initialize=False).eval()
        with torch.inference_mode():
            native = model.forward_depth_stages(x, diagnostic=True)
            final = model(x)
        evidence[arm] = {"config_sha256": json_digest(config), "state_sha256": state_sha(model),
            "stage_sha256": fingerprint((f"{stage}/{key}", value) for stage, values in native.items()
                                        for key, value in values.items()),
            "final_sha256": fingerprint(final.items()), "params": sum(p.numel() for p in model.parameters())}
    config = read_config(Path("configs/lc009e_qp_lcu.json"))
    evidence["A_resolved_sha256"] = json_digest(config)
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "fixture.png"
        Image.new("RGB", (81, 69), (83, 135, 47)).save(path)
        r = Record("train/fixture", "shanghaitech_b", "train", str(path), 81, 69, [[3.8, 5.], [45.3, 37.2]])
        tile, target = TrainingCrops([r], path.parent, config | {"train_crop_size": 64}, 1)[0]
        evidence["A_sample_sha256"] = fingerprint([("tile", tile), *sorted(target.items())])
        target = {key: torch.stack((value, value)) for key, value in target.items()
                  if key not in ("crop_identity", "valid_pixels")}
        torch.manual_seed(42)
        model = make_model(config, initialize=False)
        diagnostics = {}
        loss = supervised_point_loss(model, x, target, config, diagnostics)
        loss.backward()
        evidence["A_loss_and_diagnostics_sha256"] = fingerprint([("loss", loss), *sorted(diagnostics.items())])
        evidence["A_gradient_sha256"] = fingerprint((name, p.grad) for name, p in model.named_parameters()
                                                    if p.grad is not None)
    active_target, final = single()
    data = selection(final, active_target)
    evidence["A_active_qp_selection_sha256"] = fingerprint(
        [(str(i), value) for i, value in enumerate(data[:-1])] + sorted(data[-1].items()))
    return evidence


if __name__ == "__main__":
    print(json.dumps(digests(), sort_keys=True))
