from types import SimpleNamespace

import pytest
import torch

from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import make_model, seed_all
from loopcrowd.scheduling import UpdateSchedule
from loopcrowd.training import optimizer_for, supervised_point_loss
from scripts.run_lc021a import configs
from test_lc009e import fixture


@pytest.mark.parametrize("arm", ("B", "U"))
@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_batch_three_loss_gradient_and_ema(arm, precision):
    config = configs()[arm] | {"epochs": 80, "batch_size": 8}
    seed_all(42)
    model = make_model(config, initialize=False).eval()
    target = fixture([(6.25, 6.)], [12.], size=64, valid=(32, 32))
    repeated = {k: torch.cat((v, v, v)) for k, v in target.items()}
    x = torch.zeros(1, 3, 64, 64)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        single, triple = {}, {}
        supervised_point_loss(model, x, target, config, single)
        loss = supervised_point_loss(model, x.repeat(3, 1, 1, 1), repeated, config, triple)
    for name in ("early_loss", "final_loss", "classification_loss", "offset_loss"):
        torch.testing.assert_close(triple[name], single[name], atol=1e-5, rtol=1e-5)
    optimizer = optimizer_for(model, config)
    ema = ParameterEMA(model, .99)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    ema.update(updated=True)
    assert ema.step == 1 and all(torch.isfinite(p).all() for p in ema.shadow.values())


def test_exact_batch_eighty_schedule():
    batch_sizes = [len(i) for i in torch.utils.data.DataLoader(range(299), batch_size=8)]
    assert batch_sizes == [8] * 37 + [3]
    assert sum(batch_sizes) * 80 == 23920
    schedule = UpdateSchedule(SimpleNamespace(param_groups=[]), configs()["B"], 3040)
    rates = []
    for _ in range(3040):
        rates.append(schedule.apply())
        schedule.global_step += 1
    assert schedule.warmup_updates == 152
    assert (rates[0], rates[151], rates[152], rates[-1]) == (2e-5, 2e-4, 2e-4, 2e-5)
    with pytest.raises(ValueError, match="exceeds"):
        schedule.apply()
