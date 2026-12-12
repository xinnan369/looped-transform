import numpy as np
import pandas as pd
import pytest

from scripts.lc039b_inputs import GAMES, align, spacing, verify_counts
from scripts.lc039b_stats import bootstrap, compare, ranks, summary, transition


def test_align():
    a = pd.DataFrame({"n": [2, 4]}, index=["a", "b"])
    assert align(a, a.iloc[::-1], ["n"]).equals(a)
    for wrong in (a.iloc[[0, 0]], a.iloc[:1], a + 1):
        with pytest.raises(ValueError):
            align(a, wrong, ["n"])


def test_missing_and_constant():
    x = np.array([1., 1., 3., np.nan])
    assert ranks(x, -x)["rho"] == pytest.approx(-1)
    assert ranks(x, np.ones(4))["reason"] == "constant"
    assert ranks(x, np.full(4, np.nan))["missing"] == 4
    assert np.isnan(spacing([[1, 2]]))
    assert spacing([[0, 0], [3, 4]]) == 5
    with pytest.raises(ValueError):
        verify_counts(np.array([-1., 0.]))


def test_zero_and_signs():
    s = summary(np.array([2., 1.]), np.array([0, 4]))
    assert s["nae"] == .75 and s["mass_ratio"] == .25 and s["bias"] == -.5
    assert np.isnan(summary(np.array([1.]), np.array([0]))["nae"])
    t = transition(np.array([-3, -1, 3, 2]), np.array([-1, 2, 4, -1]))
    assert t["under_toward"] == t["under_overshoot"] == t["over_away"] == t["over_overshoot"] == 1


def test_pairing_and_sums():
    a = np.array([-2., 3., 1.])
    assert list(bootstrap(a, a+1)) == list(bootstrap(a, a+1))
    assert list(bootstrap(a, a+1))[2]["low"] == 1
    f = pd.DataFrame({"original_gt": [2, 10, 0], "p512": [0., 13., 1.], "p768": [1., 10., 2.],
                      "group": ["1–100", "1–100", "0"], "area_band": ["small", "middle", "large"]})
    for k in GAMES:
        f[k+"_512"] = f[k+"_768"] = 0.
    out = compare("NWPU", f, "768-512", "p512", "p768", [])
    assert out[0]["mae_contribution"] == -1
    assert out[0]["rmse_contribution"] == pytest.approx(np.sqrt(5/3)-np.sqrt(14/3))
