import numpy as np
import pytest
from PIL import Image
from scripts.prepare_lc054a import adaptive,CELLS,SIZES,TRIG
from scripts.eval_lc039a import layout,calculate
from scripts.eval_lc032a import layout as old_layout,calculate as old_calc
from loopcrowd.data import image_tile
from scripts.run_lc054a import check_replay,reuse
from scripts.stats_lc054a import calc,effect_stack,practical_gate

@pytest.mark.parametrize("w,h,target",[(1023,711,1024),(1024,711,1024),(1025,711,512),(811,1023,1024),(811,1024,1024),(811,1025,512),(1,1,1024),(513,767,1024),(1024,1024,1024),(1025,1025,512)])
def test_rule_native_edge(w,h,target):
    assert adaptive(w,h)==target
    shape=layout(w,h,target)
    if target==1024:assert len(shape)==1 and shape[0]==([0,0,w,h],[0,0,w,h])
    else:assert shape==old_layout(w,h)
@pytest.mark.parametrize("w,h",[(0,1),(3,-1),(5.5,4)])
def test_invalid(w,h):
    with pytest.raises(ValueError):adaptive(w,h)
def test_counts():
    assert len(CELLS)==14 and sum(SIZES[d] for d,_,_ in CELLS)==3988
    assert sum(TRIG[d] for d,_,_ in CELLS)==3000
@pytest.mark.parametrize("w,h",[(5,7),(9,17),(1023,27),(623,723),(1025,511),(511,1025)])
def test_spatial_accounting(w,h):
    size=adaptive(w,h);shape=layout(w,h,size);maps=np.zeros((len(shape),size//4,size//4),np.float32)
    im=Image.new("RGB",(w,h),color=(14,63,97))
    for i,((x,y,x1,y1),_) in enumerate(shape):
        arr,dw,dh=image_tile(im,x,y,size)
        assert not arr[:,dh:,:].any() and not arr[:,:,dw:].any()
        assert tuple(arr.shape)==(3,size,size)
        # One unit per native pixel; full padded stride cells deliberately huge and must vanish.
        widths=np.clip(x1-x-4*np.arange(size//4),0,4)
        heights=np.clip(y1-y-4*np.arange(size//4),0,4)
        grid=heights[:,None]*widths[None,:];maps[i]=np.where(grid,grid,54321)
    pts=np.array([[w-1,h-1]])
    x=calculate(w,h,size,maps,pts);assert x["predicted"]==pytest.approx(w*h) and x["mass_error"]<1e-8
    if size==512:
        boxes,win=zip(*shape)
        y=old_calc({"id":"i","width":w,"height":h,"original_gt":1},maps,boxes,win,pts)
        assert y["predicted"]==x["predicted"] and all(x[f"game{k}"]==y[f"game{k}"] for k in range(4))
@pytest.mark.parametrize("name",["BJ-P","UJ-P"])
def test_same_replay_rule_and_reuse(name):
    v=dict(id="a",height=11,width=1225,original_gt=1,cleaned_gt=1,tiles=3,predicted=4.5,**{f"game{k}":3.5 for k in range(4)})
    assert check_replay(v,v)==(0,0)
    with pytest.raises(ValueError):check_replay(v,v|{"predicted":4.4998})
    r=v|dict(dataset="NWPU",arm=name,seed=42,trigger=0,tile_size=512,mass_error=0,pixels=13,valid_pixels=9,padding_fraction=4/13,physical_pixels=13,physical_tiles=3)
    clone=reuse(r)
    assert clone["predicted"]==4.5 and clone["physical_pixels"]==0 and clone["physical_tiles"]==0 and clone["end_to_end_ms"]==""
    with pytest.raises(ValueError):reuse(r|{"trigger":1})
def test_resampled_nonlinear():
    a=np.array([[0,6,6,6,6,6],[4,2,2,2,2,2],[5,4,1,1,1,1]],float)
    ix=np.array([[0,1,1],[1,1,2]])
    v=calc(a,ix)
    assert v[:,1]==pytest.approx([np.sqrt(44/3),np.sqrt(9/3)])
    assert v[:,3]==pytest.approx([.5,.4]);assert v[:,0]==pytest.approx([10/3,5/3])
    assert np.isnan(calc(a,np.array([0]))[3])
def test_matched_comparators():
    a=np.array([[[[25],[22]],[[23],[22.5]]]])
    z=effect_stack(a)
    assert z["change in BJ-P minus UJ-P"].item()==pytest.approx(-2.5)
def test_unrounded_gate():
    b=np.array([100.,100.])
    assert practical_gate({"SHA":(np.array([98.,103.]),b),"SHB":(np.array([98.,103.]),b),"NWPU":(np.array([101.,103.]),b)})[0]
    assert not practical_gate({"SHA":(np.array([98.000002,103.]),b),"SHB":(np.array([98.,103.]),b),"NWPU":(np.array([101.,103.]),b)})[0]
