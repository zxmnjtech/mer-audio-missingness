"""Prespecified, speaker-paired analysis of locked test panels."""
import sys,time
import numpy as np
import pandas as pd
from common import *

METRICS=["MacroF1","UAR",*LABELS]
def scores(sums):
    tp,n,pred=np.split(sums,3,axis=-1)
    assert (n>0).all()
    rec=tp/n
    return np.concatenate([(2*tp/(n+pred)).mean(-1,keepdims=True),rec.mean(-1,keepdims=True),rec],-1)

def analyze(ds):
    begin=time.perf_counter()
    base=R/ds
    out=base/"analysis";out.mkdir()
    t=pd.read_csv(old(ds)/"construction/test.csv")
    y=t.y.to_numpy() if "y" in t else np.array([LABELS.index(n.split("_")[2]) for n in t["clip"]])
    actors,g=np.unique(t.actor,return_inverse=True);K=len(actors)
    masks=np.load(base/"audit/test_masks.npz")
    assert np.array_equal(t.idx,masks["idx"])
    w=np.random.default_rng(424242).integers(K,size=(10000,K))
    w=np.stack([np.bincount(row,minlength=K) for row in w]).astype("d")
    ix=np.arange(len(y))
    rows=[]; positions=[]; corrections=[]; diffs=[]; summary=[]; random_effects=[]
    estimates={}; distribution={}
    for m in MASKS:
        for s in SEEDS:
            pred=np.load(base/"predictions"/f"{m}_{s}"/"predictions.npz")
            assert np.array_equal(t.idx,pred["idx"])
            for arm in ["A","B","E"]:
                point={}; boot={}
                for c in PANELS:
                    stats=[]
                    nd={"six":6,"complete":1}.get(c,8)
                    for draw in range(nd):
                        starts=np.full(len(y),6) if c=="complete" else masks[f"{c}_{draw}"]
                        yh=pred["E"] if arm=="E" else pred[arm][starts,ix]
                        cm=np.bincount(36*g+6*y+yh,minlength=36*K).reshape(K,6,6)
                        count=np.concatenate([np.diagonal(cm,axis1=1,axis2=2),cm.sum(2),cm.sum(1)],axis=1)
                        stats.append(count)
                        if c=="six":
                            assert (starts==draw).all()
                            positions.append(dict(assignment=m,train_seed=s,arm=arm,start=draw,**dict(zip(METRICS,scores(count.sum(0))))))
                        if arm!="E":
                            for j in range(-1,6):
                                take=(y==j) if j>=0 else np.ones(len(y),bool)
                                fixed=(yh==y)&(pred["E"]!=y)&take
                                broken=(yh!=y)&(pred["E"]==y)&take
                                corrections.append(dict(assignment=m,train_seed=s,arm=arm,panel=c,draw=draw,emotion="ALL" if j<0 else LABELS[j],
                                   n=int(take.sum()),fixed=int(fixed.sum()),broken=int(broken.sum())))
                    stats=np.stack(stats,axis=1)
                    value=scores(stats.sum(0)).mean(0)
                    point[c]=value[:2]
                    rows.append(dict(assignment=m,train_seed=s,arm=arm,panel=c,**dict(zip(METRICS,value))))
                    b=(w@stats.reshape(K,-1).astype("d")).reshape(len(w),nd,18)
                    boot[c]=scores(b)[...,:2].mean(1)
                for op in [point,boot]:
                    op["worst"]=np.minimum.reduce([op[c] for c in ["keep","unlink","reverse"]])
                    op["drop"]=op["keep"]-op["reverse"]
                for c in point:
                    estimates[m,s,arm,c]=point[c]
                    distribution[m,s,arm,c]=boot[c]
                receipt=read(base/"predictions"/f"{m}_{s}"/"evaluation.json")
                if arm!="E":
                    assert np.allclose(point["six"],[receipt["six"][arm][k] for k in METRICS[:2]],atol=1e-12)
    corr=pd.DataFrame(corrections)
    corr.to_csv(out/"corrections_draw.csv.gz",index=False)
    corr.groupby(["arm","panel","emotion"])[["fixed","broken"]].agg(["sum","mean"]).to_csv(out/"corrections.csv")
    pd.DataFrame(positions).to_csv(out/"start_scores.csv",index=False)
    f=pd.DataFrame(rows)
    f.to_csv(out/"arm_scores.csv",index=False)
    for c in [*PANELS,"worst","drop"]:
        for left,right in [("B","A"),("A","E"),("B","E")]:
            ud=[];ub=[]
            for m in MASKS:
                for s in SEEDS:
                    v=estimates[m,s,left,c]-estimates[m,s,right,c];ud.append(v)
                    ub.append(distribution[m,s,left,c]-distribution[m,s,right,c])
                    diffs.append(dict(assignment=m,train_seed=s,comparison=left+"-"+right,panel=c,MacroF1=v[0],UAR=v[1]))
            data=np.array(ud).reshape(len(MASKS),len(SEEDS),2)
            marginal=data.mean((0,1))
            lower,upper=np.percentile(np.mean(ub,axis=0),[2.5,97.5],axis=0)
            for j,k in enumerate(METRICS[:2]):
                summary.append(dict(comparison=left+"-"+right,panel=c,metric=k,delta=marginal[j],lo=lower[j],hi=upper[j],
                        positive=int((data[:,:,j]>0).sum()),min_pair=data[:,:,j].min(),max_pair=data[:,:,j].max()))
                for axis,levels,vals in [("assignment",MASKS,data.mean(1)[:,j]),("training",SEEDS,data.mean(0)[:,j])]:
                    for level,val in zip(levels,vals):
                        random_effects.append(dict(axis=axis,level=level,comparison=left+"-"+right,panel=c,metric=k,mean=val,
                                                   sd_of_level_means=vals.std(ddof=1)))
    pd.DataFrame(summary).to_csv(out/"paired_ci.csv",index=False)
    pd.DataFrame(diffs).to_csv(out/"pair_differences.csv",index=False)
    pd.DataFrame(random_effects).to_csv(out/"seed_marginals.csv",index=False)
    pd.DataFrame([dict(assignment=m,train_seed=s,arm=a,panel=c,MacroF1=v[0],UAR=v[1]) for (m,s,a,c),v in estimates.items()]).to_csv(out/"all_metrics.csv",index=False)
    save(out/"success.json",dict(assignment_seeds=MASKS,training_seeds=SEEDS,speakers=actors.tolist(),test_clips=len(y),
        bootstrap_reps=len(w),pairs=9,training_fits=18,seconds=time.perf_counter()-begin))

if __name__=="__main__": analyze(sys.argv[1])
