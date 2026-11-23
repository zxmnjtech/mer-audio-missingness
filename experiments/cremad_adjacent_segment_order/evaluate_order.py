"""Final scoring: paired speaker resampling shared across every utterance, mask version and model."""
import time
import pandas as pd
from sklearn.metrics import f1_score
from order_core import *

def f1(cm):
    den=cm.sum(axis=-1)+cm.sum(axis=-2)
    return np.divide(2*np.diagonal(cm,axis1=-2,axis2=-1),den,out=np.zeros_like(den,dtype=float),where=den!=0).mean(-1)

def calculate():
    tic=time.perf_counter();check_code()
    seal=read(R/"predictions_frozen.json")
    for name,digest in seal["files"].items():assert hashfile(R/"predictions"/name)==digest
    sources=read(R/"source_hashes.json")
    for path in (TRUTH,MASKS,WEIGHTS,S7/"analysis/repeat_metrics.csv",S7/"analysis/intervals.csv"):
        assert hashfile(path)==sources[str(path)]
    out=R/"analysis";out.mkdir()
    truth=pd.read_csv(TRUTH);ids=truth.idx.to_numpy();y=truth.y.to_numpy()
    actors,g=np.unique(truth.actor,return_inverse=True)
    assert len(ids)==len(set(ids))==1456 and len(actors)==18 and np.array_equal(np.unique(y),np.arange(6))
    with np.load(MASKS) as z:
        assert np.array_equal(z["idx"],ids)
        masks={c:np.stack([z[f"{c}_{i}"] for i in range(8)]) for c in PANELS}
    with np.load(WEIGHTS) as z:
        assert np.array_equal(z["actors"],actors)
        w=z["multiplicities"].astype("float64")
    simulated=np.random.default_rng(424242).integers(18,size=(10000,18))
    assert np.array_equal(w,np.stack([np.bincount(r,minlength=18) for r in simulated]))
    old_scores=pd.read_csv(S7/"analysis/repeat_metrics.csv").set_index(["mask","training","method","panel"])
    hist_ci=pd.read_csv(S7/"analysis/intervals.csv").set_index(["contrast","panel","metric"])
    pts={};bt={};by_draw=[];referr=0.;external=0.;ns=10000
    ix=np.arange(len(y));spl=sorted([(m,t) for m in M for t in T])
    for m,t in spl:
        with np.load(R/f"predictions/{m}_{t}.npz") as z:
            assert np.array_equal(z["idx"],ids) and np.array_equal(z["starts"],range(6)) and np.array_equal(z["classes"],range(6))
            for a in METHODS:
                pred=z["pred_"+a];assert np.array_equal(z[a].argmax(-1),pred)
                for c,versions in masks.items():
                    pred_each=pred[versions,ix]
                    table=np.stack([np.bincount(g*36+y*6+p,minlength=len(actors)*36).reshape(len(actors),6,6) for p in pred_each])
                    assert (table.sum((1,2,3))==len(y)).all()
                    values=f1(table.sum(1))
                    independent=np.array([f1_score(y,p,labels=np.arange(6),average="macro",zero_division=0) for p in pred_each])
                    external=max(external,float(np.max(np.abs(values-independent))))
                    for d,score in enumerate(values):
                        by_draw.append(dict(mask=m,training=t,method=a,panel=c,draw=d,MacroF1=score))
                    pts[m,t,a,c]=float(values.mean())
                    if a in ["equal","video"]:
                        referr=max(referr,abs(pts[m,t,a,c]-old_scores.loc[(m,t,a,c),"MacroF1"]))
                    actor_table=table.transpose(1,0,2,3).reshape(len(actors),-1).astype(float)
                    bootstrap=np.concatenate([f1((wb@actor_table).reshape(len(wb),8,6,6)).mean(1) for wb in np.array_split(w,20)])
                    # Third-party independent check with actual repeated-actor weights on individual recordings.
                    sk=np.mean([f1_score(y,p,labels=np.arange(6),sample_weight=w[0][g],average="macro",zero_division=0) for p in pred_each])
                    external=max(external,abs(bootstrap[0]-sk))
                    bt[m,t,a,c]=bootstrap
    assert max(referr,external)<1e-12
    pd.DataFrame(by_draw).to_csv(out/"draw_metrics.csv",index=False)
    summary=[];repeats=[];distributions={}
    for c in PANELS:
        for a,b in [*[(a,None) for a in METHODS],*CONTRASTS]:
            name=a if b is None else f"{a}-{b}"
            point=np.array([pts[m,t,a,c] for m,t in spl]);boot=np.stack([bt[m,t,a,c] for m,t in spl])
            if b is not None:
                point-=np.array([pts[m,t,b,c] for m,t in spl]);boot-=np.stack([bt[m,t,b,c] for m,t in spl])
            pooled=boot.mean(0);lo,hi=np.quantile(pooled,[.025,.975])
            distributions[c+"_"+name]=pooled
            summary.append(dict(panel=c,contrast=name,role="primary" if (c,name)==("reverse","ordered-symmetric") else "secondary",
                estimate=point.mean(),lower95=lo,upper95=hi,positive=int((point>0).sum()),seed_sd=point.std(ddof=1)))
            bounds=np.quantile(boot,[.025,.975],axis=1)
            for j,(m,t) in enumerate(spl):
                repeats.append(dict(mask=m,training=t,panel=c,contrast=name,estimate=point[j],lower95=bounds[0,j],upper95=bounds[1,j]))
            if name in ["equal","video"]:
                prev=hist_ci.loc[(name,c,"MacroF1")]
                referr=max(referr,*np.abs(np.array([point.mean(),lo,hi])-prev[["estimate","lo","hi"]].to_numpy(dtype=float)))
    assert referr<1e-12
    pd.DataFrame(summary).to_csv(out/"paired_intervals.csv",index=False)
    pd.DataFrame(repeats).to_csv(out/"all_repeats.csv",index=False)
    np.savez_compressed(out/"bootstrap.npz",actors=actors,multiplicities=w.astype(np.int8),**distributions)
    full=pd.DataFrame(repeats).pivot(index=["mask","training"],columns=["panel","contrast"],values="estimate")
    keys=[(c,m) for c in PANELS for m in (*METHODS,"ordered-symmetric")]
    display=full.loc[:,keys].copy();display.columns=[c+"_"+a for c,a in keys]
    display.to_csv(out/"nine_pairs.csv",encoding="utf-8-sig")
    delta=pd.DataFrame(repeats);delta=delta[delta.contrast=="ordered-symmetric"]
    marginal=pd.concat([delta.groupby([k,"panel"]).estimate.mean().reset_index().rename(columns={k:"seed"}).assign(source=k) for k in ["mask","training"]])
    marginal.to_csv(out/"seed_marginals.csv",index=False)
    primary=next(j for j in summary if j["role"]=="primary")
    keep=next(j for j in summary if j["panel"]=="keep" and j["contrast"]=="ordered-symmetric")
    stable=bool(primary["positive"]==9 and primary["lower95"]>0)
    write(out/"receipt.json",dict(utc=now(),seconds=time.perf_counter()-tic,n=len(ids),actors=actors.tolist(),masks_per_condition=8,
        n_paired_models=9,bootstrap=ns,primary_stable=stable,positive_primary=primary["positive"],
        keep_cost_sym_minus_ord=dict(estimate=-keep["estimate"],lower95=-keep["upper95"],upper95=-keep["lower95"]),
        historical_controls_max_error=float(referr),sklearn_max_error=float(external),
        can_extend=stable,all_seed_fits_and_stress_draws_conditioned=True))
    print("locked primary",primary,"stable",stable,flush=True)

if __name__=="__main__": calculate()

