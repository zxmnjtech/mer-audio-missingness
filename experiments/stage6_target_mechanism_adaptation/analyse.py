"""Final evaluator opens truth after score archives are sealed. All contrasts are paired including worst."""
import pandas as pd
from settings import *
from evaluate import stats_by_actor,measures
CONTR=[("fixed","raw"),("oracle","fixed"),("oracle","raw"),("bbse","fixed"),("ridge","fixed"),("ridge","raw"),("bbse","raw"),("ridge","bbse"),("ridge","oracle"),*[(n,"video") for n in METHOD if n!="video"]]
def compute(ds,smoke):
    tic=time.perf_counter();b=R/ds;out=b/("pilot_evaluation" if smoke else "analysis");out.mkdir()
    seal=read(b/"predictions_frozen.json");assert all(hashfile(b/p)==h for p,h in seal["hashes"].items())
    mp=read(b/"private/map.json");routes=read(b/"deploy/routes.json")
    akeys={(v["condition"],v["draw"]):k for k,v in mp.items() if v["role"]=="a"}
    with np.load(b/"private/test_truth.npz") as f:ids,y,actors=f["idx"],f["y"],f["actor"]
    ppl,g=np.unique(actors,return_inverse=True);K=len(ppl);at=np.arange(len(y))
    with np.load(S4/ds/"analysis/cluster_draws.npz") as f:
        w=f["multiplicities"].astype(float);assert np.array_equal(f["actors"],ppl) and len(w)==10000
    if smoke:w=w[:40]
    pairs=[(M[0],T[0])] if smoke else [(m,t) for m in M for t in T]
    reps=[];cross=[];pooled={};sums={};allmetrics=[];uncert=[];diff=[];calib=[]
    for m,t in pairs:
        with np.load(S4/ds/f"scores/{m}_{t}/A.npz") as z:raw=z["A"];fixed=z["main"];assert np.array_equal(z["idx"],ids)
        with np.load(S4/ds/f"scores/video_{t}.npz") as z:video=z["E"]
        conditions=COND+([ENERGY] if ds==SETS[0] and (m,t)==(M[0],T[0]) else [])
        shared={}
        for a in range(3):
            pv={};boot={}
            for c in conditions:
                key=akeys[c,a]
                with np.load(b/f"predictions/{key}_{m}_{t}.npz") as est,np.load(b/f"oracle_predictions/{key}_{m}_{t}.npz") as oracle:
                    assert np.array_equal(est["idx"],ids) and np.array_equal(oracle["idx"],ids)
                    assert np.array_equal(est["test_tokens"],routes[key]) and np.array_equal(oracle["test_tokens"],routes[key])
                    mats={n:[] for n in METHOD}
                    for j,tok in enumerate(routes[key]):
                        with np.load(b/f"test/{tok}.npz") as z:k=z["start"];assert np.array_equal(z["idx"],ids)
                        values=dict(raw=raw[k,at],fixed=fixed[k,at],video=video)
                        for nm in ["bbse","ridge","oracle"]:
                            pack=oracle if nm=="oracle" else est
                            values[nm]=values["raw"]+pack["offset_"+nm].T[k]
                        for nm,z in values.items():
                            pred=z.argmax(1);pack=oracle if nm=="oracle" else est
                            assert np.array_equal(pred,pack["pred_"+nm][j])
                            lp=z.astype(float)-np.logaddexp.reduce(z.astype(float),axis=1,keepdims=True);pp=np.exp(lp)
                            mat=stats_by_actor(y,pred,lp,pp,g,K);mats[nm].append(mat)
                            pt=measures(mat.sum(0));cross.append(dict(mask=m,training=t,adapt=a,test=j,panel=c,method=nm,**dict(zip(MET,pt))))
                            if a==0 or nm in ["bbse","ridge"]:
                                confidence=pp.max(1);correct=pred==y;bins=np.minimum((10*confidence).astype(int),9)
                                ece=sum(abs(np.sum((correct-confidence)[bins==i])) for i in range(10))/len(y)
                                calib.append(dict(mask=m,training=t,adapt=a,test=j,panel=c,method=nm,ECE10=ece,accuracy=correct.mean(),confidence=confidence.mean()))
                    for nm,li in mats.items():
                        if (nm,c) in shared:
                            pv[nm,c],boot[nm,c]=shared[nm,c];continue
                        st=np.stack(li,axis=1);pv[nm,c]=measures(st.sum(0)).mean(0)
                        boot[nm,c]=np.concatenate([measures((part@st.reshape(K,-1)).reshape(len(part),3,20)).mean(1) for part in np.array_split(w,8)])
                        if nm not in ["ridge","bbse"]:shared[nm,c]=(pv[nm,c],boot[nm,c])
            for nm in METHOD:
                for d in [pv,boot]:
                    v=np.stack([d[nm,c] for c in COND]);worst=v.min(0);worst[...,-2:]=v[...,-2:].max(0)
                    d[nm,"worst"]=worst;d[nm,"mean"]=v.mean(0)
                for c in [*conditions,"mean","worst"]:
                    key=(nm,c);v=pv[key]
                    reps.append(dict(mask=m,training=t,adapt=a,panel=c,method=nm,**dict(zip(MET,v))))
                    if key not in pooled:pooled[key]=np.zeros_like(boot[key]);sums[key]=[]
                    pooled[key]+=boot[key];sums[key].append(v)
            for l,r in CONTR:
                for c in [*conditions,"mean","worst"]:
                    diff.append(dict(mask=m,training=t,adapt=a,panel=c,contrast=l+"-"+r,**dict(zip(MET,pv[l,c]-pv[r,c]))))
    for nm,c in pooled:pooled[nm,c]/=len(sums[nm,c])
    for l,r in [(n,None) for n in METHOD]+CONTR:
        for c in [*COND,"mean","worst"]+([ENERGY] if ds==SETS[0] else []):
            val=np.stack(sums[l,c]);dist=pooled[l,c].copy()
            if r:val-=np.stack(sums[r,c]);dist-=pooled[r,c]
            lo,hi=np.percentile(dist,[2.5,97.5],axis=0)
            for i,metric in enumerate(MET):uncert.append(dict(contrast=l if not r else l+"-"+r,panel=c,metric=metric,estimate=val[:,i].mean(),lo=lo[i],hi=hi[i],min_repeat=val[:,i].min(),max_repeat=val[:,i].max()))
    for name,rows in [("cross_draw_metrics.csv.gz",cross),("repeat_metrics.csv",reps),("paired_diffs.csv",diff),("intervals.csv",uncert),("calibration.csv.gz",calib)]:pd.DataFrame(rows).to_csv(out/name,index=False)
    # Marginal differences, with test and adaptation draws varied independently.
    df=pd.DataFrame(cross).set_index(["mask","training","adapt","test","panel","method"])
    marginal=[]
    for l,r in CONTR:
        q=(df.xs(l,level="method")-df.xs(r,level="method")).reset_index()
        for axis in ["mask","training","adapt","test"]:
            gr=q.groupby(["panel",axis])[MET].mean().reset_index().rename(columns={axis:"level"})
            gr["axis"]=axis;gr["contrast"]=l+"-"+r;marginal.append(gr)
    pd.concat(marginal).to_csv(out/"seed_marginals.csv",index=False)
    dump(out/"complete.json",dict(utc=now(),seconds=time.perf_counter()-tic,pairs=len(pairs),actors=ppl.tolist(),draws_bootstrap=len(w),recordings=len(ids)))
def rav_gate():
    f=pd.read_csv(R/"CREMA-D/analysis/intervals.csv").set_index(["contrast","panel","metric"])
    vals=[float(f.loc["ridge-fixed",c,"MacroF1"].estimate) for c in ["keep","mean"]]
    b=R/"CREMA-D";mp=read(b/"private/map.json");sol=pd.read_csv(b/"estimates/solver.csv")
    q=sol[(sol.method=="ridge")&sol.token.map(lambda k:mp[k]["condition"] in COND)];valid=1-q.fallback.mean()
    dump(R/"rav_gate.json",dict(utc=now(),valid=float(valid),keep_delta=vals[0],mean_delta=vals[1],passed=bool(valid>.5 and vals[0]>=.01 and vals[1]>=-.01)))
if __name__=="__main__":
    if sys.argv[1]=="rav_gate":rav_gate()
    else:compute(sys.argv[1],sys.argv[2]=="smoke")

