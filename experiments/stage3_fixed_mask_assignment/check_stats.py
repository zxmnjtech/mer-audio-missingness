"""Recompute primary CIs from full actor confusion matrices with an independent aggregation path."""
import sys,time
import numpy as np
import pandas as pd
from common import *

def check(ds):
    start=time.perf_counter()
    root=R/ds;source=old(ds)
    test=pd.read_csv(source/"construction/test.csv")
    y=test.y.to_numpy() if "y" in test else np.array([LABELS.index(t.split("_")[2]) for t in test["clip"]])
    actors,g=np.unique(test.actor,return_inverse=True)
    bank=np.load(root/"audit/test_masks.npz")
    k=len(actors);ix=np.arange(len(y));rng=np.random.default_rng(424242)
    resamples=rng.integers(k,size=(10000,k))
    hist=np.stack([(resamples==i).sum(1) for i in range(k)],axis=1)
    check_ci=pd.read_csv(root/"analysis/paired_ci.csv").set_index(["comparison","panel","metric"])
    metrics=[]
    for m in MASKS:
        for s in SEEDS:
            with np.load(root/"predictions"/f"{m}_{s}"/"predictions.npz") as pred:
                perarm=[]
                for arm in ["A","B","E"]:
                    C=[]
                    for panel,n in [("six",6),("keep",8),("unlink",8),("reverse",8)]:
                        for j in range(n):
                            p=pred["E"] if arm=="E" else pred[arm][bank[f"{panel}_{j}"],ix]
                            C.append(np.bincount(36*g+6*y+p,minlength=36*k).reshape(k,36))
                    cm=np.stack(C,axis=1).reshape(k,-1).astype("d")
                    samples=[]
                    for h in np.array_split(hist,50):
                        mat=(h@cm).reshape(len(h),30,6,6)
                        diag=mat.diagonal(axis1=-2,axis2=-1)
                        rec=(diag/mat.sum(-1)).mean(-1)
                        f1=(2*diag/(mat.sum(-1)+mat.sum(-2))).mean(-1)
                        score=np.stack([f1,rec],axis=-1)
                        samples.append(np.stack([score[:,:6].mean(1),score[:,6:].reshape(len(h),3,8,2).mean(2).min(1)],axis=1))
                    perarm.append(np.concatenate(samples))
                A,B,E=perarm
                metrics.append(np.stack([B-A,A-E,B-E]))
    ci=np.percentile(np.mean(metrics,axis=0),[2.5,97.5],axis=1)
    maxerr=0.
    for i,pair in enumerate(["B-A","A-E","B-E"]):
        for j,panel in enumerate(["six","worst"]):
            for l,name in enumerate(["MacroF1","UAR"]):
                ref=check_ci.loc[pair,panel,name][["lo","hi"]].to_numpy(dtype=float)
                maxerr=max(maxerr,float(abs(ci[:,i,j,l]-ref).max()))
    assert maxerr<1e-10
    save(root/"audit/ci_replay.json",dict(seconds=time.perf_counter()-start,bootstrap_draws=10000,max_bound_error=maxerr,
         comparisons=["B-A","A-E","B-E"],panels=["six","worst"],metrics=["MacroF1","UAR"]))
if __name__=="__main__":
    for ds in SETS: check(ds)
