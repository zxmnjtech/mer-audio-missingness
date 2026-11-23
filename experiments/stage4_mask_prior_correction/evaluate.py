"""Final evaluation. Test truth is opened here, after score generation."""
import sys,time
import pandas as pd
from design import *

def truth(ds):
    f=pd.read_csv(hist(ds)/"construction/test.csv")
    y=f.y.to_numpy() if "y" in f else np.array([C.index(name.split("_")[2]) for name in f["clip"]])
    return f.idx.to_numpy(),f.actor.to_numpy(),y
def measures(arr):
    tp,n,p=arr[...,:6],arr[...,6:12],arr[...,12:18]
    assert np.all(n>0)
    rec=tp/n
    return np.concatenate([(2*tp/(n+p)).mean(-1,keepdims=True),rec.mean(-1,keepdims=True),rec,
                           arr[...,18:20]/n.sum(-1,keepdims=True)],axis=-1)
def get_scores(ds,m,s,ids,reference):
    out=pair(ds,m,s)
    histpred=np.load(S3/ds/f"predictions/{m}_{s}/predictions.npz")
    assert np.array_equal(histpred["idx"],ids)
    pred={};probs={};logits={}
    for file,names in [(out/"A.npz",["A",*V])]+([(out/"B.npz",["B"]),(out.parent/f"video_{s}.npz",["E"])] if reference else []):
        with np.load(file) as z:
            assert np.array_equal(z["idx"],ids)
            if names!=["E"]: assert np.array_equal(z["start"],np.arange(6)) and np.array_equal(z["class_id"],np.arange(6))
            for name in names:
                raw=z[name];p=z["prob_"+name];pr=z["pred_"+name]
                assert np.array_equal(pr,raw.argmax(-1)) and np.array_equal(pr,p.argmax(-1))
                assert np.allclose(p,prob(raw),rtol=1e-14,atol=1e-15)
                if name in ["A","B","E"]:
                    assert np.array_equal(pr,histpred[name] if name=="E" else histpred[name][:6]),(ds,m,s,name,"replay mismatch")
                if name=="E": raw,p,pr=[np.broadcast_to(a,(6,*a.shape)) for a in [raw,p,pr]]
                pred[name]=pr;probs[name]=p;logits[name]=raw
    histpred.close()
    return pred,probs,logits
def smoke(ds,m,s):
    from sklearn.metrics import f1_score,recall_score
    ids,_,y=truth(ds);pred,_,_=get_scores(ds,m,s,ids,True)
    ix=np.arange(len(y))
    # Explicit lambda=0 logits pass through the same correction operator used by the actual variants.
    with np.load(pair(ds,m,s)/"A.npz") as z:
        q=prior(np.load(ROOT/ds/f"audit/counts_{m}.npy"),1)
        zero=adjust(z["A"],q,0).argmax(-1)
    assert np.array_equal(zero,pred["A"])
    old=pd.read_csv(S3/ds/"analysis/arm_scores.csv").query("assignment==@m and train_seed==@s and arm=='A'").set_index("panel")
    details={}
    with np.load(S3/ds/"audit/test_masks.npz") as bank:
        assert np.array_equal(bank["idx"],ids)
        for c in PANELS:
            scores=[]
            for d in range(6 if c=="six" else 8):
                a=zero[bank[f"{c}_{d}"],ix]
                scores.append([f1_score(y,a,average="macro"),recall_score(y,a,average="macro"),*recall_score(y,a,average=None,labels=np.arange(6))])
            delta=np.mean(scores,0)-old.loc[c,METRICS[:8]].to_numpy(float)
            assert max(abs(delta))<1e-12
            details[c]=float(max(abs(delta)))
    dump(ROOT/"smoke_pass.json",dict(utc=now(),dataset=ds,mask=m,training=s,n=len(y),positions=6,all_three_historical_argmax_exact=True,
         lambda0_max_abs_metric_differences=details,row_sums_checked=True,common_position_distribution_invariant=True,
         count_split_checks=read(ROOT/ds/"audit/receipt.json")["counts"][0]))
def stats_by_actor(y,pr,logp,p,g,k):
    mat=np.bincount(36*g+6*y+pr,minlength=36*k).reshape(k,6,6)
    ix=np.arange(len(y))
    loss=-logp[ix,y]
    brier=np.sum((p-np.eye(6)[y])**2,axis=1)
    return np.column_stack([np.diagonal(mat,axis1=1,axis2=2),mat.sum(2),mat.sum(1),
                            np.bincount(g,weights=loss,minlength=k),np.bincount(g,weights=brier,minlength=k)])
def add_endpoints(values):
    conditions=np.stack([values[c] for c in PANELS[1:]])
    worst=conditions.min(0);worst[...,-2:]=conditions[...,-2:].max(0)
    drop=values["keep"]-values["reverse"];drop[...,-2:]*=-1
    values.update(worst=worst,drop=drop)
def analyze(ds):
    tic=time.perf_counter()
    ids,actors,y=truth(ds);actor,g=np.unique(actors,return_inverse=True);K=len(actor);ix=np.arange(len(ids))
    out=ROOT/ds/"analysis";out.mkdir()
    with np.load(S3/ds/"audit/test_masks.npz") as bank:
        assert np.array_equal(bank["idx"],ids)
        masks={c:[bank[f"{c}_{d}"] for d in range(6 if c=="six" else 8)] for c in PANELS}
    for j,k in enumerate(masks["six"]): assert (k==j).all()
    for c in PANELS: assert ((np.array(masks[c])>=0)&(np.array(masks[c])<6)).all()
    draws=np.random.default_rng(424242).integers(K,size=(10000,K))
    w=np.stack([np.bincount(row,minlength=K) for row in draws]).astype(float)
    np.savez_compressed(out/"cluster_draws.npz",actors=actor,multiplicities=w.astype("i1"))
    allrows=[]; starts=[]; errors=[]; support_rows=[]; paired=[]; pooled={}; point={}
    compar=[("main","A"),("main","E"),("main","B"),("A","E"),("B","E"),*[(n,r) for n in list(V)[1:] for r in ["A","main","E"]]]
    old=pd.read_csv(S3/ds/"analysis/arm_scores.csv").set_index(["assignment","train_seed","arm","panel"])
    for m in M:
        support=np.load(ROOT/ds/f"audit/counts_{m}.npy")
        for s in T:
            pred,probs,logits=get_scores(ds,m,s,ids,True)
            for name in METHODS:
                pp=probs[name]
                v=logits[name].astype(float)
                logp=v-np.logaddexp.reduce(v,axis=-1,keepdims=True)
                values={};boots={}
                for c,versions in masks.items():
                    stat=[]
                    for draw,k in enumerate(versions):
                        chosen=pred[name][k,ix]
                        arr=stats_by_actor(y,chosen,logp[k,ix],pp[k,ix],g,K)
                        stat.append(arr)
                        if c=="six":
                            starts.append(dict(assignment=m,train_seed=s,method=name,start=draw,**dict(zip(METRICS,measures(arr.sum(0))))))
                        if name in ["A","main","B"]:
                            for reference in (["E","A"] if name=="main" else ["E"]):
                                prev=pred[reference][k,ix]
                                for j in [-1,*range(6)]:
                                    take=np.ones(len(y),bool) if j==-1 else y==j
                                    fixed=(prev!=y)&(chosen==y)&take;broken=(prev==y)&(chosen!=y)&take
                                    errors.append(dict(assignment=m,train_seed=s,method=name,reference=reference,panel=c,draw=draw,
                                        emotion="ALL" if j==-1 else C[j],n=take.sum(),fixed=fixed.sum(),broken=broken.sum()))
                        if name=="main" and c=="six":
                            count=support[y,k];prev=pred["A"][k,ix]
                            for group,take in [("empty",count==0),("one_to_nine",(count>0)&(count<10)),("ten_or_more",count>=10)]:
                                support_rows.append(dict(assignment=m,train_seed=s,start=draw,support=group,n=take.sum(),
                                    fixed=((prev!=y)&(chosen==y)&take).sum(),broken=((prev==y)&(chosen!=y)&take).sum()))
                    mat=np.stack(stat,axis=1);nd=len(versions)
                    values[c]=measures(mat.sum(0)).mean(0)
                    if name in ["A","B","E"]:
                        historical=old.loc[(m,s,name,c),METRICS[:8]].to_numpy(float)
                        assert np.max(abs(values[c][:8]-historical))<1e-12
                    # Batching keeps temporary arrays modest even on CPU-only analysis machines.
                    boots[c]=np.concatenate([measures((part@mat.reshape(K,-1)).reshape(len(part),nd,20)).mean(1) for part in np.array_split(w,10)])
                add_endpoints(values);add_endpoints(boots)
                for c,val in values.items():
                    point[m,s,name,c]=val
                    allrows.append(dict(assignment=m,train_seed=s,method=name,panel=c,**dict(zip(METRICS,val))))
                    if (name,c) not in pooled: pooled[name,c]=np.zeros_like(boots[c])
                    pooled[name,c]+=boots[c]/9
            for left,right in compar:
                for c in [*PANELS,"worst","drop"]:
                    delta=point[m,s,left,c]-point[m,s,right,c]
                    paired.append(dict(assignment=m,train_seed=s,contrast=left+"-"+right,panel=c,**dict(zip(METRICS,delta))))
    rows=pd.DataFrame(allrows);rows.to_csv(out/"repeat_metrics.csv",index=False)
    rows.groupby(["method","panel"])[METRICS].mean().to_csv(out/"means.csv")
    pd.DataFrame(starts).to_csv(out/"start_metrics.csv",index=False)
    pd.DataFrame(errors).to_csv(out/"error_events.csv.gz",index=False)
    pd.DataFrame(errors).groupby(["method","reference","panel","emotion"])[["n","fixed","broken"]].agg(["mean","sum"]).to_csv(out/"error_summary.csv")
    pd.DataFrame(support_rows).to_csv(out/"support_events.csv",index=False)
    pairs=pd.DataFrame(paired);pairs.to_csv(out/"paired_repeats.csv",index=False)
    marginals=[]
    for axis in ["assignment","train_seed"]:
        table=pairs.groupby(["contrast","panel",axis])[METRICS].mean().reset_index().rename(columns={axis:"seed"})
        table["axis"]=axis;marginals.append(table)
    pd.concat(marginals).to_csv(out/"seed_marginals.csv",index=False)
    ci=[]
    for left,right in [(n,None) for n in METHODS]+compar:
        for c in [*PANELS,"worst","drop"]:
            sample=pooled[left,c].copy()
            pv=np.stack([point[m,s,left,c] for m in M for s in T])
            if right:
                sample-=pooled[right,c]
                pv-=np.stack([point[m,s,right,c] for m in M for s in T])
            lo,hi=np.percentile(sample,[2.5,97.5],axis=0)
            for j,metric in enumerate(METRICS):
                ci.append(dict(contrast=left if not right else left+"-"+right,panel=c,metric=metric,estimate=pv[:,j].mean(),
                         lo=lo[j],hi=hi[j],positive=(pv[:,j]>0).sum(),min_pair=pv[:,j].min(),max_pair=pv[:,j].max()))
    pd.DataFrame(ci).to_csv(out/"intervals.csv",index=False)
    dump(out/"complete.json",dict(utc=now(),models=9,replayed_reference_predictions=True,replayed_reference_metrics=True,
        test_speakers=K,recordings=len(y),draws=len(w),seconds=time.perf_counter()-tic))
if __name__=="__main__":
    if sys.argv[1]=="smoke": smoke(SETS[0],M[0],T[0])
    else: analyze(sys.argv[1])

