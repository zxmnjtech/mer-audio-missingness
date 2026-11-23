"""Label-bearing final evaluation after all prediction files have been sealed."""
import pandas as pd
from settings import *
# Avoid ambiguity between this script's filename and the historical evaluation module.
import importlib.util
spec=importlib.util.spec_from_file_location("stage4_statistics",S4/"evaluate.py")
history=importlib.util.module_from_spec(spec);spec.loader.exec_module(history)

def evaluate():
    tic=time.perf_counter();out=R/"analysis";out.mkdir()
    frozen=read(R/"predictions_frozen.json");assert all(hashfile(R/"predictions"/k)==v for k,v in frozen["files"].items())
    truth=pd.read_csv(H/"evaluation_inputs/truth_final_evaluation_only.csv")
    ids,y=truth.idx.to_numpy(),truth.y.to_numpy();actors,group=np.unique(truth.actor,return_inverse=True);index=np.arange(len(y))
    assert len(y)==1456 and len(actors)==18 and len(set(ids))==len(ids)
    with np.load(H/"evaluation_inputs/locked_test_masks.npz") as z:
        assert np.array_equal(ids,z["idx"])
        panels={c:np.stack([z[f"{c}_{j}"] for j in range(6 if c=="six" else 8)]) for c in PANELS}
    assert np.array_equal(panels["six"],np.broadcast_to(np.arange(6)[:,None],(6,len(ids))))
    with np.load(H/"analysis/cluster_draws.npz") as z:
        assert np.array_equal(actors,z["actors"]);weights=z["multiplicities"].astype(float)
    draws=np.random.default_rng(424242).integers(len(actors),size=(10000,len(actors)))
    assert np.array_equal(weights,np.stack([np.bincount(row,minlength=len(actors)) for row in draws]))
    metrics=[*MET,"NLL","Brier"];old=pd.read_csv(H/"analysis/repeat_metrics.csv").set_index(["assignment","train_seed","method","panel"])
    pooled={};pts={};rows=[];starts=[];diff=[];intervals=[];ref_error=0.;video_error=0.
    for m in M:
        for t in T:
            with np.load(R/f"predictions/{m}_{t}.npz") as z:
                assert np.array_equal(z["idx"],ids) and np.array_equal(z["starts"],range(6)) and np.array_equal(z["classes"],range(6))
                logits={a:z[a] for a in ARMS}
                assert all(np.array_equal(z["pred_"+a],logits[a].argmax(2)) for a in ARMS)
            with np.load(R/f"predictions/video_{t}.npz") as z,np.load(H/f"scores/video_{t}.npz") as ref:
                assert np.array_equal(z["idx"],ids) and np.array_equal(ref["idx"],ids) and np.array_equal(z["pred"],ref["pred_E"])
                video_error=max(video_error,float(np.abs(z["logits"]-ref["E"]).max()))
                logits["video"]=np.broadcast_to(z["logits"],(6,len(y),6))
            with np.load(H/f"scores/{m}_{t}/A.npz") as z:
                assert np.array_equal(z["idx"],ids) and np.array_equal(z["class_id"],range(6)) and np.array_equal(z["start"],range(6))
                logits["fixed"]=z["main"]
            for a,values in logits.items():
                v=values.astype(float);lp=v-np.logaddexp.reduce(v,axis=2,keepdims=True);p=np.exp(lp);yh=v.argmax(2)
                point={};boot={}
                for c,versions in panels.items():
                    stats=[]
                    for j,k in enumerate(versions):
                        mat=history.stats_by_actor(y,yh[k,index],lp[k,index],p[k,index],group,len(actors));stats.append(mat)
                        if c=="six":
                            starts.append(dict(mask=m,training=t,method=a,start=j,**dict(zip(metrics,history.measures(mat.sum(0))))))
                    mat=np.stack(stats,axis=1);point[c]=history.measures(mat.sum(0)).mean(0)
                    if a in ["fixed","video"]:
                        hm="main" if a=="fixed" else "E"
                        ref_error=max(ref_error,float(abs(point[c][:8]-old.loc[(m,t,hm,c),MET].to_numpy(float)).max()))
                    boot[c]=np.concatenate([history.measures((w@mat.reshape(len(actors),-1)).reshape(len(w),len(versions),20)).mean(1) for w in np.array_split(weights,10)])
                for val in [point,boot]:
                    stack=np.stack([val[c] for c in PANELS[1:]])
                    worst=stack.min(0);worst[...,-2:]=stack[...,-2:].max(0);val["worst"]=worst
                for c,v in point.items():
                    rows.append(dict(mask=m,training=t,method=a,panel=c,**dict(zip(metrics,v))))
                    pts[m,t,a,c]=v
                    if (a,c) not in pooled:pooled[a,c]=np.zeros_like(boot[c])
                    pooled[a,c]+=boot[c]/9
    assert ref_error<1e-12 and video_error<1e-4
    for a,b in [(x,None) for x in METHODS]+COMPS:
        for c in [*PANELS,"worst"]:
            v=np.stack([pts[m,t,a,c] for m in M for t in T]);distribution=pooled[a,c].copy()
            comparison=a if b is None else a+"-"+b
            if b is not None:
                v-=np.stack([pts[m,t,b,c] for m in M for t in T]);distribution-=pooled[b,c]
                for (m,t),pt in zip([(m,t) for m in M for t in T],v):
                    diff.append(dict(mask=m,training=t,contrast=comparison,panel=c,**dict(zip(metrics,pt))))
            lo,hi=np.quantile(distribution,[.025,.975],axis=0)
            for j,metric in enumerate(metrics):
                primary=(comparison in ["segment-equal","segment-record"] and c=="six" and metric=="MacroF1")
                intervals.append(dict(role="primary" if primary else "secondary",contrast=comparison,panel=c,metric=metric,estimate=v[:,j].mean(),lo=lo[j],hi=hi[j],positive=(v[:,j]>0).sum(),min_repeat=v[:,j].min(),max_repeat=v[:,j].max()))
    for file,data in [("repeat_metrics.csv",rows),("start_metrics.csv",starts),("paired_differences.csv",diff),("intervals.csv",intervals)]:
        pd.DataFrame(data).to_csv(out/file,index=False)
    marg=[]
    for axis in ["mask","training"]:
        f=pd.DataFrame(diff).groupby(["contrast","panel",axis])[metrics].mean().reset_index().rename(columns={axis:"seed"})
        f["axis"]=axis;marg.append(f)
    pd.concat(marg).to_csv(out/"seed_marginals.csv",index=False)
    dump(out/"receipt.json",dict(utc=now(),seconds=time.perf_counter()-tic,actors=actors.tolist(),n=len(ids),video_logits_max_error=video_error,historical_reference_metric_max_error=ref_error,bootstrap=len(weights)))
if __name__=="__main__":evaluate()

