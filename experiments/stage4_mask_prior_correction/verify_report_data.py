"""Independent post-run replay of the primary CI and probability metrics. Does not select variants."""
import sys,time
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import log_loss
from design import *

def verify(ds):
    tic=time.perf_counter()
    d=ROOT/ds; analysis=d/"analysis"
    f=pd.read_csv(hist(ds)/"construction/test.csv")
    y=f["y"].to_numpy() if "y" in f else np.array([C.index(k.split("_")[2]) for k in f["clip"]])
    people=np.unique(f.actor);ng=len(people)
    with np.load(analysis/"cluster_draws.npz") as cache:
        assert np.array_equal(cache["actors"],people)
        weights=cache["multiplicities"].astype(float)
        assert np.all(weights.sum(1)==ng)
    total=np.zeros(len(weights))
    probs_delta=[]
    for m in M:
        # Direct reconstruction from one-row-per-clip manifest, independent of the saved count matrices.
        tr=pd.read_csv(d/f"audit/train_{m}.csv.gz")
        tab=pd.crosstab(tr.y,tr.start).reindex(index=range(6),columns=range(6),fill_value=0).to_numpy()
        assert len(tr)==tr.idx.nunique() and np.array_equal(tab,np.load(d/f"audit/counts_{m}.npy"))
        for s in T:
            with np.load(pair(ds,m,s)/"A.npz") as z:
                assert np.array_equal(z["idx"],f.idx)
                raw=z["A"].astype(float)
                for name,(alpha,strength) in V.items():
                    p=softmax(raw,axis=-1)
                    q=(tab+alpha)/(tab.sum(1)[:,None]+6*alpha)
                    # Multiplicative probability-domain independent cross-check.
                    p=p/q.T[:,None,:]**strength
                    p/=p.sum(-1,keepdims=True)
                    saved=z["prob_"+name]
                    probs_delta.append(float(np.max(abs(saved-p))))
                    assert np.allclose(p,saved,atol=1e-14) and np.array_equal(p.argmax(-1),z["pred_"+name])
                for name,sign in [("main",1),("A",-1)]:
                    pred=z["pred_"+name]
                    for k in range(6):
                        cm=np.stack([np.bincount(6*y[t]+pred[k,t],minlength=36).reshape(6,6) for a in people for t in [f.actor.to_numpy()==a]])
                        tp=weights@np.diagonal(cm,axis1=1,axis2=2)
                        den=weights@(cm.sum(1)+cm.sum(2))
                        total+=sign*(2*tp/den).mean(1)/54
                if m==M[0] and s==T[0]:
                    saved=z["prob_main"];brier=np.zeros(6);nll=np.zeros(6)
                    for k in range(6):
                        nll[k]=log_loss(y,saved[k],labels=np.arange(6))
                        brier[k]=np.square(saved[k]-np.eye(6)[y]).sum(1).mean()
                    previous=pd.read_csv(analysis/"repeat_metrics.csv").query("assignment==@m and train_seed==@s and method=='main' and panel=='six'").iloc[0]
                    assert abs(previous.NLL-nll.mean())<1e-12 and abs(previous.Brier-brier.mean())<1e-12
    limits=np.quantile(total,[.025,.975])
    main=pd.read_csv(analysis/"intervals.csv").query("contrast=='main-A' and panel=='six' and metric=='MacroF1'").iloc[0]
    assert np.allclose(limits,[main.lo,main.hi],atol=1e-12,rtol=0)
    dump(analysis/"independent_check.json",dict(utc=now(),verified_probability_cells=True,max_probability_difference=max(probs_delta),
         replayed_primary_ci=limits.tolist(),nll_brier_separately_checked=True,seconds=time.perf_counter()-tic))
if __name__=="__main__":
    for d in SETS: verify(d)

