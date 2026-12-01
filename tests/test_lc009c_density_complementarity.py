import numpy as np
import pytest

from scripts.archive_lc008a import image_inputs
from scripts.archive_lc008d import draw_indices
from scripts.lc008a2_metrics import bootstrap_ap, pool_matches, pooled
from scripts.lc009c_density_complementarity import (
    FROZEN, GATE_OUTCOMES, PARENTS, diagnostic_decision, late_average, splice, summarize,
)
from scripts.lc009c_input_audit import fingerprint


def ranked(hit):
    return pool_matches(np.array([[0., 0.]]), np.array([[0. if hit else 2., 0., .6]]))[0]


def test_fixed_whole_image_routing_and_identical_arm_parity():
    parents = {name:[object(), object(), object()] for name in PARENTS}
    out = splice(parents, ("low", "high", "mid"))
    assert out == [parents["HQR-PRS"][0], parents["HQR"][1], parents["HQR-PRS"][2]]
    shared = [ranked(True), ranked(False), ranked(True)]
    out = splice(dict.fromkeys(PARENTS, shared), ("high", "low", "mid"))
    np.testing.assert_array_equal(pooled(out), pooled(shared))


def test_stable_score_tie_and_pooled_ap_not_subgroup_average():
    hit, miss = ranked(True), ranked(False)
    assert pooled([miss, hit])[-1] == pytest.approx(.25)
    assert pooled([hit, miss])[-1] == pytest.approx(.5)
    assert pooled([miss, hit])[-1] != (pooled([hit])[-1] + pooled([miss])[-1])/2


def test_paired_bootstrap_reproduces_multiplicities_and_identical_delta():
    ranks = [ranked(True), ranked(False)]
    samples = draw_indices(2)
    np.testing.assert_array_equal(samples, draw_indices(2))
    out = bootstrap_ap(ranks, samples)
    np.testing.assert_array_equal(out, bootstrap_ap(ranks, samples))
    np.testing.assert_array_equal(out[0], pooled(ranks))


def test_late_means_use_each_epoch_rmse_and_sample_cv():
    def row(error):
        return dict(predicted=3+error, gt=3, signed_count_error=error, tp=3, fp=error, fn=0)

    epochs = [summarize([row(0), row(2)]), summarize([row(2), row(4)])]
    outcome = late_average(epochs)
    assert outcome["mae"] == 2
    assert outcome["rmse"] == pytest.approx((np.sqrt(2)+np.sqrt(10))/2)
    assert outcome["mae_cv"] == pytest.approx(np.sqrt(2)/2)
    assert outcome["fp"] == 4


def test_strict_decision_boundaries_and_separate_readiness_gaps():
    late = dict(mae=FROZEN["mae"], rmse=FROZEN["rmse"], fp=FROZEN["fp"], fn=FROZEN["fn"], mae_cv=FROZEN["cv"])
    result = diagnostic_decision(FROZEN["nap"], 0., late)
    assert result["diagnostic_checks"] == dict(A=False,B=False,C=True,D=dict(fp=False,fn=False,cv=False))
    assert result["scientific_decision"] == GATE_OUTCOMES[1]
    result = diagnostic_decision(np.nextafter(FROZEN["nap"], 1.), .01, late)
    assert result["scientific_decision"] == GATE_OUTCOMES[0]
    assert result["late_window_mixed_ap_nap"] == "NOT_COMPUTABLE"


def test_corrupt_or_missing_array_rejected_before_decode(tmp_path):
    path = tmp_path / "00.npz"
    np.savez(path, points=np.zeros((1,2)))
    index = dict(path=path.name, **fingerprint(path))
    assert image_inputs(tmp_path, index)["points"].shape == (1,2)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="frozen file changed"):
        image_inputs(tmp_path, index)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        image_inputs(tmp_path, index)
