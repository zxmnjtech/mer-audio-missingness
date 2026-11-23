"""Final evaluation and speaker-cluster paired intervals. Fits are complete before opening the test key."""
import time
import pandas as pd
from scope import *
from evaluate import stats_by_actor,measures
MET=DESIGN["metrics"]
def arrays(ds,m,s,signal,ids):
    folder=R/ds/"scores"
    methods={}
    for arm in (["S","P"] if signal else ["A","B","video_linear"]):
        with np.load(folder/(destination(ds,arm,m,s).name+".npz")) as z:
            assert np.array_equal(z["idx"],ids) and np.array_equal(z["classes"],np.arange(6))
            methods[arm]=z["raw"]
            if arm in ["A","S"]:
                n=np.load(R/ds/"priors"/f"{m}_{arm}.npy")
                if arm=="A":assert np.array_equal(n,np.load(S4/ds/f"audit/counts_{m}.npy"))
                assert np.array_equal(adjust(z["raw"],prior(n,1),1),z["corrected"])
                methods[arm+"_fixed"]=z["corrected"]
    if signal:
        with np.load(S4/ds/f"scores/video_{s}.npz") as z:
            assert np.array_equal(ids,z["idx"]);methods["video_mlp"]=z["E"][None]
    for arm,z in methods.items():
        if z.shape[0]==1:methods[arm]=np.broadcast_to(z,(6,*z.shape[1:]))
        assert methods[arm].shape==(6,len(ids),6)
    return methods
def panels(ds,diagnostic,ids):
    targets=["high","uniform","low"] if diagnostic else ["keep","unlink","reverse"]
    bank=OLD/ds/"audit/signal_test_masks.npz" if diagnostic else S3/ds/"audit/test_masks.npz"
    with np.load(bank) as z:
        assert np.array_equal(z["idx"],ids)
        return dict(six=np.broadcast_to(np.arange(6)[:,None],(6,len(ids))),**{t:np.stack([z[f"{t}_{d}"] for d in range(8)]) for t in targets})
def analyze(ds):
    tic=time.perf_counter();out=R/ds/"analysis";out.mkdir()
    f=pd.read_csv(S4/ds/"evaluation_inputs/truth_final_evaluation_only.csv");ids,y=f.idx.to_numpy(),f.y.to_numpy()
    who,g=np.unique(f.actor,return_inverse=True);K=len(who);ix=np.arange(len(y))
    with np.load(S4/ds/"analysis/cluster_draws.npz") as z:
        assert np.array_equal(who,z["actors"]);w=z["multiplicities"].astype(float)
    draws=np.random.default_rng(424242).integers(K,size=(10000,K))
    assert np.array_equal(w,np.stack([np.bincount(row,minlength=K) for row in draws]))
    allrows=[];bystart=[];intervals=[];differences=[];errors=[];maskdist=[]
    for exp in ["linear","signal"]:
        signal=exp=="signal";masks=panels(ds,signal,ids);conditions=list(masks)[1:]
        # Descriptive test coverage and retained power; scoring workers never read these data.
        with np.load(OLD/ds/"audit/signal_probabilities.npz") as z:
            ec=z["sse"][np.searchsorted(z["idx"],ids)];assert np.array_equal(z["idx"][np.searchsorted(z["idx"],ids)],ids)
        for name,vers in masks.items():
            for d,k in enumerate(vers):
                tab=np.bincount(6*y+k,minlength=36).reshape(6,6)
                joint=tab/len(y);prod=joint.sum(0)*joint.sum(1)[:,None];used=joint>0
                frac=1-np.take_along_axis(np.lib.stride_tricks.sliding_window_view(ec,3,axis=1).sum(2),k[:,None],axis=1).ravel()/ec.sum(1).clip(1e-300)
                maskdist.append(dict(experiment=exp,panel=name,draw=d,MI_bits=(joint[used]*np.log2(joint[used]/prod[used])).sum(),retained_fraction=frac[ec.sum(1)>0].mean(),**{f"pos{j}":int(v) for j,v in enumerate(tab.sum(0))}))
        pooled={};points={}
        for m in M:
            for s in T:
                logits=arrays(ds,m,s,signal,ids);video="video_mlp" if signal else "video_linear"
                for method,raw in logits.items():
                    z=raw.astype(float);lp=z-np.logaddexp.reduce(z,axis=2,keepdims=True)
                    probas=np.exp(lp);pred=z.argmax(2)
                    p={};b={}
                    for panel,versions in masks.items():
                        counts=[]
                        for d,k in enumerate(versions):
                            yh=pred[k,ix];summ=stats_by_actor(y,yh,lp[k,ix],probas[k,ix],g,K);counts.append(summ)
                            if panel=="six":bystart.append(dict(experiment=exp,method=method,assignment=m,train_seed=s,start=d,**dict(zip(MET,measures(summ.sum(0))))))
                            references=[] if method==video else [video]
                            if method in ["S_fixed","A_fixed"]:references.append(method.split("_")[0])
                            for reference in references:
                                prev=logits[reference][k,ix].argmax(1)
                                for j in [-1,*range(6)]:
                                    take=(y==j) if j>=0 else np.ones(len(y),bool)
                                    errors.append(dict(experiment=exp,method=method,reference=reference,assignment=m,train_seed=s,panel=panel,draw=d,emotion=C[j] if j>=0 else "ALL",
                                        fixed=((prev!=y)&(yh==y)&take).sum(),broken=((prev==y)&(yh!=y)&take).sum(),n=take.sum()))
                        st=np.stack(counts,axis=1);nd=len(versions);p[panel]=measures(st.sum(0)).mean(0)
                        b[panel]=np.concatenate([measures((v@st.reshape(K,-1)).reshape(len(v),nd,20)).mean(1) for v in np.array_split(w,10)])
                    for values in [p,b]:
                        ensemble=np.stack([values[c] for c in conditions])
                        worst=ensemble.min(0);worst[...,-2:]=ensemble[...,-2:].max(0)
                        change=values[conditions[0]]-values[conditions[-1]];change[...,-2:]*=-1
                        values["worst"]=worst;values["drop"]=change
                    for c,val in p.items():
                        allrows.append(dict(experiment=exp,method=method,assignment=m,train_seed=s,panel=c,**dict(zip(MET,val))))
                        points[m,s,method,c]=val
                        if (method,c) not in pooled:pooled[method,c]=np.zeros_like(b[c])
                        pooled[method,c]+=b[c]/9
        for contrast in [*logits.keys(),*DESIGN["targets"][exp]]:
            names=contrast.split("-");left=names[0]
            for c in [*masks,"worst","drop"]:
                bs=pooled[left,c].copy();pv=np.stack([points[m,s,left,c] for m in M for s in T])
                if len(names)==2:
                    right=names[1];bs-=pooled[right,c];pv-=np.stack([points[m,s,right,c] for m in M for s in T])
                    for (m,s),v in zip([(m,s) for m in M for s in T],pv):
                        differences.append(dict(experiment=exp,contrast=contrast,panel=c,assignment=m,train_seed=s,**dict(zip(MET,v))))
                lo,hi=np.quantile(bs,[.025,.975],axis=0)
                for i,metric in enumerate(MET):
                    intervals.append(dict(experiment=exp,contrast=contrast,panel=c,metric=metric,estimate=pv[:,i].mean(),lo=lo[i],hi=hi[i],
                                        npositive=(pv[:,i]>0).sum(),min_pair=pv[:,i].min(),max_pair=pv[:,i].max()))
    for name,data in [("repeat_metrics.csv",allrows),("start_metrics.csv",bystart),("intervals.csv",intervals),("paired_differences.csv",differences),("error_events.csv.gz",errors),("test_mask_diagnostics.csv",maskdist)]:
        pd.DataFrame(data).to_csv(out/name,index=False)
    pairs=pd.DataFrame(differences);marg=[]
    for axis in ["assignment","train_seed"]:
        m=pairs.groupby(["experiment","contrast","panel",axis])[MET].mean().reset_index().rename(columns={axis:"seed"});m["axis"]=axis;marg.append(m)
    pd.concat(marg).to_csv(out/"seed_marginals.csv",index=False)
    pd.DataFrame(allrows).groupby(["experiment","method","panel"])[MET].mean().to_csv(out/"means.csv")
    dump(out/"complete.json",dict(utc=now(),speakers=who.tolist(),n=len(y),seconds=time.perf_counter()-tic,bootstrap=len(w)))
if __name__=="__main__":analyze(sys.argv[1])

