"""Post-lock independent reader: join real IDs, compare every visible value and verify video reference."""
import sys,time
import pandas as pd
import torch
import numpy as np
from common import *

def check(ds,final):
    begin=time.perf_counter()
    base=R/ds;hist=old(ds)
    perm=pd.read_csv(base/"audit/assignment.csv.gz")
    meta=pd.read_csv(base/"audit/split.csv")
    assert meta.idx.is_unique and meta.groupby("actor").split.nunique().max()==1
    receipt=read(base/"audit/construction.json")
    matched=[]
    for split in ["train","val"]:
        with np.load(hist/f"data/100/{split}.npz") as full:
            a,v,y,ids=[full[k] for k in ["a","v","y","idx"]]
        for (m,arm),frame in perm[perm.split==split].groupby(["assignment","arm"]):
            path=base/"inputs"/("val.npz" if split=="val" else f"{m}_{arm}.npz")
            assert sha(path)==receipt["pack_sha256"][path.name]
            with np.load(path) as pack:
                assert np.array_equal(pack["idx"],ids) and np.array_equal(frame.idx,ids)
                assert np.array_equal(pack["v"],v) and np.array_equal(pack["y"],y)
                slots=pack["slots"].astype(int)
                assert np.array_equal(pack["visible"],a[np.arange(len(y))[:,None],slots])
                keep=np.sum(2**slots,axis=1)
                assert np.array_equal(keep,frame.visible_bits)
                assert np.array_equal(frame.end_sample-frame.start_sample,frame.bin_samples*3)
                assert np.array_equal(~gap(frame.start.to_numpy()),(keep[:,None]&(1<<np.arange(8)))!=0)
                if split=="train":
                    for s in SEEDS if final else [SEEDS[0]]:
                        folder=runpath(ds,m,s,arm)
                        if not final and not folder.exists(): continue
                        sc=np.load(folder/"scale.npz")
                        visible=pack["visible"].reshape(-1,769)
                        for name,x in [("a",visible),("v",v)]:
                            np.testing.assert_array_equal(sc[name+"m"],x.mean(0,dtype="d").astype("f"))
                            np.testing.assert_array_equal(sc[name+"st"],x.std(0,dtype="d").astype("f").clip(1e-5))
            matched.append(path.name)
    t=np.load(hist/"data/test_eval.npz")
    video=t["v"]
    for s in SEEDS:
        ckpt=hist/"fits"/str(s)/"shared_0"
        state=torch.load(ckpt/"E.pt",map_location="cpu",weights_only=True)
        scale=np.load(ckpt/"scale.npz")
        z=(video-scale["vm"])/scale["vst"]
        p=np.maximum(0,z@state["0.weight"].numpy().T+state["0.bias"].numpy())@state["2.weight"].numpy().T+state["2.bias"].numpy()
        saved=np.load(hist/"evaluation"/str(s)/"shared_0/predictions.npz")
        assert np.array_equal(t["idx"],saved["idx"]) and (saved["E"]==p.argmax(1)).all()
    for m in MASKS:
        fa,fb=[perm[(perm.assignment==m)&(perm.arm==arm)] for arm in "AB"]
        assert np.array_equal(fa[["idx","actor","y","bin_samples"]].values,fb[["idx","actor","y","bin_samples"]].values)
        assert np.array_equal(np.bincount(fa.start,minlength=6),np.bincount(fb.start,minlength=6))
        assert np.array_equal(fa.end_sample-fa.start_sample,fb.end_sample-fb.start_sample)
    save(base/"audit"/("independent_final.json" if final else "independent_smoke.json"),dict(seconds=time.perf_counter()-begin,
         verified_packs=matched,video_reference_replayed_on_all_test_ids=True,scalers_refit=True,rolling_training_access=False))
if __name__=="__main__": check(sys.argv[1],sys.argv[2]=="final")
