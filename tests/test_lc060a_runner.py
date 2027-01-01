"""Offline, synthetic fail-closed tests; no actual GPU or SHB inference calls."""
from pathlib import Path
import pytest
from scripts.prepare_lc060a import cfg,raw_config,ORDER,eq_obs
from scripts.lc060a_training import bound_fit,SafeGuard
from scripts.run_lc060a import judge
from loopcrowd import training
from loopcrowd.lc057a import recipe
def test_labelled_optin_does_not_mutate_legacy_or_fix_seed():
    before=training.make_model
    for s,a in ORDER:
        c=cfg(a,s);r=raw_config(c)
        assert c['lc060a_arm']==a and r['seed']==s and recipe(r)['arm']=='BJ-PLG-D'
        nf=bound_fit(a,s)
        assert nf.__code__ is training.fit.__code__ and nf.__globals__ is not vars(training)
        assert nf.__globals__['make_model'] is not before and training.make_model is before
        assert 'lc060a_arm' not in r
def test_frozen_metadata_negative():
    with pytest.raises(ValueError):eq_obs({'changed':0},{'changed':6175})
def test_external_safe_stop(tmp_path):
    guard=SafeGuard(tmp_path);guard.record_update();assert guard.updates==1
    (tmp_path/'STOP_SAFE').write_text('stop')
    with pytest.raises(RuntimeError,match='safety stop'):guard.check()
def test_no_hardware_bypass():
    h=dict(serious=0,display_reset=0,gpu_driver=0,port17_in_60s=0,port17=0)
    v=dict(pids=[],temp_C=51.,memory_free_mib=14000,util_percent=5)
    judge(v,h,idle=True)
    for hh in (h|{'serious':1},h|{'port17_in_60s':3},h|{'port17':10},h|{'display_reset':1}):
        with pytest.raises(ValueError):judge(v,hh)
    for vv in (v|{'pids':[43210]},v|{'temp_C':86},v|{'memory_free_mib':11000}):
        with pytest.raises(ValueError):judge(vv,h,idle=True)
