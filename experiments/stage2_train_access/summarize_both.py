"""Read-only analysis of predictions. Integer correction counts kept separately by draw and seed."""
import json,time,sys
from pathlib import Path
import numpy as np
import pandas as pd

R=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
D=R/"analysis"
cfg=json.loads((R/"protocol.json").read_text())
seeds=cfg["seeds"]
classes=cfg["labels"]
conds=["keep","unlink","reverse","six"]
names=["MacroF1","UAR",*classes]

def scores(cm):
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    n=cm.sum(-1)
    assert (n>0).all()
    rec=tp/n
    f1=2*tp/(n+cm.sum(-2))
    return np.concatenate([f1.mean(-1,keepdims=True),rec.mean(-1,keepdims=True),rec],-1)

def analyze():
    ts=time.perf_counter()
    assert (R/"training_complete.json").exists()
    D.mkdir()
    t=pd.read_csv(R/"construction/test.csv")
    y=t["y"].to_numpy() if "y" in t else np.array([classes.index(k.split("_")[2]) for k in t["clip"]])
    actors,sp=np.unique(t.actor,return_inverse=True)
    bank=np.load(R/"construction/test_masks.npz")
    assert np.array_equal(bank["idx"],t.idx)
    case=np.arange(len(t))
    K=len(actors)
    cms={}
    fixes=[]
    for si,s in enumerate(seeds):
        root=R/"evaluation"/str(s)
        prior_path=root/"prior_0/predictions.npz"
        pri=np.load(prior_path) if prior_path.exists() else None
        shared=np.load(root/"shared_0/predictions.npz")
        ref=shared["E"][0]
        assert (shared["E"]==ref).all()
        models={m:shared[m] for m in ["A","C","D","E"]}
        if pri is not None:
            models.update({"priorB":pri["Random"],"priorAudio":pri["AudioRandom"],"priorVideo":pri["Video"],
                           "priorBmute":np.tile(pri["Random_video_ablation"],(6,1))})
        for p in [100,25,0]:
            preds=np.load(root/f"B_{p}"/"predictions.npz")
            assert np.array_equal(preds["idx"],t.idx)
            models[f"B{p}"]=preds["B"]
            models[f"B{p}mute"]=np.tile(preds["B_video_ablation"],(6,1))
            if p<100:
                matched=root/f"matched_{p}"/"predictions.npz"
                models[f"M{p}"]=np.load(matched)["M"] if matched.exists() else models["B100"]
        for m,allstarts in models.items():
            for c in conds:
                nd=6 if c=="six" else 8
                key=(m,c)
                if key not in cms:
                    cms[key]=np.zeros((K,len(seeds),nd,6,6),dtype="int32")
                for d in range(nd):
                    yh=allstarts[bank[f"{c}_{d}"],case]
                    cached={"priorB":"Random","priorAudio":"AudioRandom"}.get(m)
                    if cached and c!="six":
                        history=pri[f"{cached}_{c}_{d}"]
                        assert np.array_equal(history,yh)
                        yh=history
                    cms[key][:,si,d]=np.bincount(36*sp+6*y+yh,minlength=36*K).reshape(K,6,6)
                    if m in ["priorB","B0","B25","B100","C","D","A"]:
                        for k in range(-1,6):
                            ix=np.ones(len(y),bool) if k<0 else (y==k)
                            fixes.append(dict(seed=s,method=m,condition=c,draw=d,label="ALL" if k<0 else classes[k],
                                n=int(ix.sum()),fixed=int((ix&(ref!=y)&(yh==y)).sum()),
                                broken=int((ix&(ref==y)&(yh!=y)).sum()),video_right=int((ix&(ref==y)).sum())))
    f=pd.DataFrame(fixes)
    f.to_csv(D/"corrections_draw.csv",index=False)
    f.groupby(["method","condition","label"])[["fixed","broken"]].agg(["sum","mean"]).to_csv(D/"corrections_by_class.csv")
    rep=np.random.default_rng(cfg["bootstrap_seed"]).integers(K,size=(cfg["bootstrap"],K))
    w=np.stack([np.bincount(g,minlength=K) for g in rep]).astype("d")
    points,boots={},{}
    summary,perseed,contrasts=[],[],[]
    for key,cm in cms.items():
        point=scores(cm.sum(0)).mean(1)
        flat=cm.reshape(K,-1).astype("d")
        boot=np.concatenate([scores((chunk@flat).reshape(len(chunk),*cm.shape[1:]))[...,:2].mean((1,2)) for chunk in np.array_split(w,40)])
        points[key],boots[key]=point,boot
        row=dict(method=key[0],condition=key[1],**dict(zip(names,point.mean(0))))
        for j,k in enumerate(names[:2]):
            row[k+"_lo"],row[k+"_hi"]=np.percentile(boot[:,j],[2.5,97.5])
        summary.append(row)
        for s,p in zip(seeds,point):
            perseed.append(dict(method=key[0],condition=key[1],seed=s,**dict(zip(names,p))))
    def compare(kind,left,right):
        delta=points[left][:,:2]-points[right][:,:2]
        interval=np.percentile(boots[left]-boots[right],[2.5,97.5],axis=0)
        for j,k in enumerate(names[:2]):
            contrasts.append(dict(type=kind,model=left[0],condition=left[1],reference=right[0],ref_condition=right[1],
                metric=k,delta=delta[:,j].mean(),lo=interval[0,j],hi=interval[1,j],**{str(s):x for s,x in zip(seeds,delta[:,j])}))
    for (m,c) in points:
        if m!="E":
            compare("video_gain",(m,c),("E",c))
        if c in ["unlink","reverse","six"]:
            compare("shift_drop",(m,"keep"),(m,c))
        if m in ["A","C","D","B0","B25"]:
            compare("access_gap",("B100",c),(m,c))
        if m in ["B0","B25","B100","C","D"]:
            compare("improvement",(m,c),("A",c))
        if m in ["B0","B25"]:
            compare("dose_matched",("M"+m[1:],c),(m,c))
        if m in ["B0","B25","B100","priorB"]:
            compare("fusion_minus_muted",(m,c),(m+"mute",c))
    pd.DataFrame(summary).to_csv(D/"scores.csv",index=False)
    pd.DataFrame(perseed).to_csv(D/"seed_scores.csv",index=False)
    pd.DataFrame(contrasts).to_csv(D/"paired.csv",index=False)
    np.savez_compressed(D/"actor_confusions.npz",actors=actors,**{f"{m}_{c}":v for (m,c),v in cms.items()})
    view=pd.DataFrame(summary)
    view[view.condition!="six"].groupby("method")[["MacroF1","UAR"]].min().to_csv(D/"worst.csv")
    print(view[view.method.isin(["A","C","D","E","B0","B25","B100","priorB","M0","M25"])].pivot(index="method",columns="condition",values="MacroF1").round(4).to_string(),flush=True)
    return time.perf_counter()-ts

def mask_statistics():
    per=pd.read_csv(R/"construction/permissions.csv")
    act=np.load(R/"construction/activity_eval_only.npz")
    rows,groups,choices,cost=[],[],[],[]
    def describe(m,segment,b,active,cls,s,p,epoch,part):
        observed=~m
        runs=(m & ~np.pad(m[:,:-1],((0,0),(1,0)))).sum(1)
        result=dict(seed=s,access=p,epoch=epoch,kind=part,method=segment,subset=cls,n=len(m),
            missing_fraction=m.mean(),audible_seconds=(observed.sum(1)*b/16000).mean(),
            active_seconds=(observed*active).sum(1).mean(),gaps=runs.mean())
        result.update({f"missing_bin{j}":v for j,v in enumerate(m.mean(0))})
        rows.append(result)
    for s in seeds:
        for folder in sorted((R/"fits"/str(s)).iterdir()):
            rec=json.loads((folder/"run.json").read_text())
            mode,pct=rec["mode"],rec["pct"]
            cost.append(dict(seed=s,mode=mode,pct=pct,seconds=rec["seconds"],peak_MiB=rec["peak_MiB"],reserved_MiB=rec["reserved_MiB"]))
            for method,sel in json.loads((folder/"choices.json").read_text()).items():
                choices.append(dict(seed=s,mode=mode,pct=pct,method=method,**sel))
                if method in ["C","D"]:
                    n=np.array(rec["groups"])
                    q=np.array(sel["q"]) if method=="D" else n*sel["weights"]/n.sum()
                    for j in range(12):
                        groups.append(dict(seed=s,method=method,label=classes[j//2],family="early" if j%2==0 else "late",
                            count=n[j],relative_weight=q[j]*n.sum()/n[j] if n[j] else None,group_mass=q[j],
                            effective_n=1/(q[n>0]**2/n[n>0]).sum()))
            tr=per[(per.pct==pct)&(per.split=="train")].reset_index(drop=True)
            assert np.array_equal(tr.idx,act["idx"])
            initial=(np.arange(8)>=tr.start.to_numpy()[:,None])&(np.arange(8)<tr.start.to_numpy()[:,None]+3)
            b=tr.bin_samples.to_numpy()
            active=act["seconds"]
            describe(initial,"fixed",b,active,"all",s,pct,0,"initial")
            if mode=="shared":
                continue
            sel=json.loads((folder/"choices.json").read_text())["M" if mode=="matched" else "B"]
            with np.load(folder/"masks.npz") as z:
                final=np.unpackbits(z["final"][:,:,None],axis=2,bitorder="little").astype(bool)
                for ep,m in enumerate(final[:sel["epoch"]]):
                    for label,ix in [("all",np.ones(len(b),bool)),("accessible",tr.access.to_numpy()==1),("restricted",tr.access.to_numpy()==0)]:
                        if ix.any():
                            describe(m[ix],mode,b[ix],active[ix],label,s,pct,ep+1,"final")
    for name,items in [("train_masks_stats",rows),("group_weights",groups),("selections",choices),("costs",cost)]:
        pd.DataFrame(items).to_csv(D/(name+".csv"),index=False)

if __name__=="__main__":
    seconds=analyze()
    mask_statistics()
    (D/"SUCCESS.json").write_text(json.dumps(dict(seconds_metric_analysis=seconds,seeds=seeds,bootstrap=cfg["bootstrap"])))
