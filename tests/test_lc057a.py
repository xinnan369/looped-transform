"""CPU regression, including deliberate missed-D, seed-42 and unintended sharing."""
import numpy as np,pytest,torch
from PIL import Image
from loopcrowd import lc056a as old
from loopcrowd import lc057a as impl
from loopcrowd.manifest import Record
from loopcrowd.training import _lc057_nwpu_seed
from scripts.prepare_lc057a import plan,key,ORDER,STEPS,D,U,pair_check
from scripts.run_lc038a import init
def fixture(tmp):
    im=np.zeros((790,1470,3),dtype=np.uint8);im[400:600,450:800,1]=182
    Image.fromarray(im).save(tmp/'fixture.png')
    points=[[x,y] for x in range(1260,1465,9) for y in range(40,475,19)]
    return Record('fixture','fixture','train','fixture.png',1470,790,points)
def test_new_order_old_runs_excluded():
    assert len(ORDER)==len(set(ORDER))==15 and sum(STEPS[d]*80 for d,_,_ in ORDER)==190800
    for d in ('SHA','SHB','NWPU'):
        assert [(a,s) for dd,a,s in ORDER if dd==d]==[(U,42),(D,43),(U,43),(D,44),(U,44)]
@pytest.mark.parametrize('d',['SHA','SHB','NWPU'])
def test_strict_recipe(d):
    for s in (42,43,44):
        for a in (D,U):
            c=plan(d,a,s)['config'];assert impl.recipe(c)['arm']==D
            assert _lc057_nwpu_seed(c,'nwpu_crowd')==(d=='NWPU')
            with pytest.raises(ValueError):impl.recipe(c|{'seed':45})
            with pytest.raises(ValueError):impl.recipe(c|{old.KEY:{'dataset':'nwpu_crowd','arm':'BJ-PLG-S'}})
            assert not _lc057_nwpu_seed({k:v for k,v in c.items() if k!=impl.KEY},'nwpu_crowd')
@pytest.mark.parametrize('s',[42,43,44])
def test_actual_loader_pairs_and_prior_dense_sampler(tmp_path,s):
    r=fixture(tmp_path);pts=np.array(r.points);cfg=plan('SHA',D,s)['config'];u=plan('SHA',U,s)['config']
    expected=[old.window(r,pts,e,D,seed=s) for e in range(1,81)]
    changed=next(e for e,t in enumerate(expected,1) if t[:2]!=t[2:4])
    assert expected!=[old.window(r,pts,e,'BJ-PLG-A',seed=s) for e in range(1,81)]
    assert all(impl.window(r,pts,e,cfg)==impl.window(r,pts,e,u)==v for e,v in enumerate(expected,1))
    if s!=42:assert expected!=[old.window(r,pts,e,D,seed=42) for e in range(1,81)]
    oracle=old.R2Crops([r],tmp_path,cfg,changed)[0]
    for c in (cfg,u):
        im,t=impl.MatchedCrops([r],tmp_path,c,changed)[0];assert torch.equal(im,oracle[0])
        assert all(torch.equal(t[k],v) for k,v in oracle[1].items())
        ints=t['lc057_meta'].tolist();assert tuple(ints[1:6])==tuple(expected[changed-1][:5]) and ints[11]==1
def test_independent_core_and_common_rng():
    b,br=init(plan('SHA',D,43)['config']);u,ur=init(plan('SHA',U,43)['config'])
    pair_check(b,u,br,ur)
    with pytest.raises((ValueError,AssertionError,RuntimeError)):pair_check(b,b,br,br)
    u.blocks[2]=u.blocks[1]
    with pytest.raises((ValueError,AssertionError,RuntimeError)):pair_check(b,u,br,ur)
def test_digest_separates_original_selected_and_count():
    r=[0,0,1,2,3,768,712,700,3,7,10,1]
    def get(v):
        st=impl.digest_state();impl.observe(st,np.array([v]));return impl.finish(st)
    x=get(r);r[1]=4;y=get(r);assert x['selected_windows']==y['selected_windows'] and x['original_windows']!=y['original_windows'] and x['full_trace']!=y['full_trace']
    assert x['selected_heads']==7 and x['valid_pixels']==712*700 and x['changed']==x['triggered']==1
