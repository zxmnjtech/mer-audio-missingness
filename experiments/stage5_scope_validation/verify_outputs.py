"""Independent final checks from committed packs, model weights and scoring outputs."""
import time
import pandas as pd
import torch
from sklearn.metrics import f1_score,recall_score
from scope import *

def verify(ds):
    begin=time.perf_counter();d=R/ds;records=0;max_error=0;weights_error=0
    assignments=pd.read_csv(d/"audit/signal_assignments.csv.gz")
    with np.load(d/"audit/signal_probabilities.npz") as z:
        ids=z["idx"]; e=z["sse"];ref={k:z[k] for k in BETAS}
    split=pd.read_csv(d/"audit/split.csv").set_index("idx").loc[ids]
    bins=split.bin_samples.to_numpy();powers=np.stack([e[:,k:k+3].sum(1)/(3*bins) for k in range(6)],1)
    logs=np.log(powers+EPS);sd=np.std(logs,axis=1);scores=np.zeros_like(logs);active=sd>FLOOR
    scores[active]=(logs[active]-logs[active].mean(1)[:,None])/sd[active,None]
    for name,beta in BETAS.items():
        expected=.2/6+.8*torch.softmax(torch.tensor(beta*scores),dim=1).numpy()
        assert np.max(abs(ref[name]-expected))<1e-13
    for m in M:
        sf=assignments.query("assignment==@m and arm=='S'").set_index("idx")
        pf=assignments.query("assignment==@m and arm=='P'").set_index("idx").loc[sf.index]
        ix=np.searchsorted(ids,sf.index);u=np.random.default_rng(np.random.SeedSequence([m,501])).random(len(ix))
        draws=np.array([np.searchsorted(q.cumsum(),val,side="right") for q,val in zip(ref["high"][ix],u)])
        assert np.array_equal(draws,sf.start) and np.array_equal(pf.start,sf.loc[pf.donor_id,"start"]) and np.all(pf.donor_id!=pf.index)
        for arm in ["A","B","S","P"]:
            with np.load(origin(ds,arm,m)) as pack:
                val=pack["visible"];slots=pack["slots"];idx=pack["idx"]
                heard=np.zeros((len(idx),8),bool);heard[np.arange(len(idx))[:,None],slots]=True
                k=np.argmin(heard,1)
                if arm in ["S","P"]:
                    f=(sf if arm=="S" else pf).loc[idx]
                    assert np.array_equal(k,f.start)
                means=val.mean((0,1),dtype=float).astype("f")
                with np.load(destination(ds,arm,m,T[0])/"scale.npz") as sc: assert np.allclose(means,sc["am"],atol=1e-7)
            for s in T:
                info=read(destination(ds,arm,m,s)/"fit.json")
                assert len(info["reads"])==2 and info["denied_probes"]==3
                winner=sorted(info["grid"],key=lambda r:(-r["raw_val_MacroF1"],r["epochs"],r["lr"]))[0]
                assert winner==info["winner"]
                records+=1
    f=pd.read_csv(S4/ds/"evaluation_inputs/truth_final_evaluation_only.csv");y=f.y.to_numpy();j=np.arange(len(f))
    # Replay both architectures from the visible test slots, independently of the inference worker.
    v=np.load(S4/ds/"visible_test/v.npy");m=M[0];s=T[0]
    for arm in ["A","B","S","P","video_linear"]:
        folder=destination(ds,arm,m,s);state=torch.load(folder/"head.pt",weights_only=True,map_location="cpu")
        video=arm=="video_linear"
        with np.load(d/"scores"/(folder.name+".npz")) as z,np.load(folder/"scale.npz") as sc:
            for k in range(1 if video else 6):
                sample=np.arange(0,len(v),19);x=(v[sample]-sc["vm"])/sc["vst"]
                if not video:
                    vis=np.load(S4/ds/f"visible_test/start{k}.npy",mmap_mode="r")[sample]
                    slots=[i for i in range(8) if not k<=i<k+3];a=np.zeros((len(x),8,769),"f")
                    a[:,slots]=(vis-sc["am"])/sc["ast"];x=np.column_stack([a.reshape(len(x),-1),x])
                x=x.astype(float)
                if "weight" in state:out=x@state["weight"].numpy().T+state["bias"].numpy()
                else:out=np.maximum(0,x@state["0.weight"].numpy().T+state["0.bias"].numpy())@state["2.weight"].numpy().T+state["2.bias"].numpy()
                er=np.max(abs(out-z["raw"][k,sample]));weights_error=max(weights_error,float(er))
                assert np.array_equal(out.argmax(1),z["pred"][k,sample]) and np.allclose(out,z["raw"][k,sample],atol=2e-4,rtol=5e-5)
    df=pd.read_csv(d/"analysis/repeat_metrics.csv")
    for exp,arm,cond in [("linear","A","six"),("signal","S","high"),("signal","P","low")]:
        panel=np.broadcast_to(np.arange(6)[:,None],(6,len(y))) if cond=="six" else np.stack([np.load(d/"audit/signal_test_masks.npz")[f"{cond}_{k}"] for k in range(8)])
        with np.load(d/"scores"/(destination(ds,arm,m,s).name+".npz")) as z:
            pred=z["pred"];xs=[[f1_score(y,pred[k,j],average="macro"),recall_score(y,pred[k,j],average="macro")] for k in panel]
        rr=df.query("experiment==@exp and method==@arm and assignment==@m and train_seed==@s and panel==@cond").iloc[0]
        error=np.max(abs(np.mean(xs,axis=0)-[rr.MacroF1,rr.UAR]));max_error=max(float(error),max_error);assert error<1e-12
    # Recompute two prespecified contrasts with direct actor confusion matrices.
    people=np.unique(f.actor);group=np.searchsorted(people,f.actor)
    with np.load(S4/ds/"analysis/cluster_draws.npz") as z: weights=z["multiplicities"].astype(float)
    with np.load(d/"audit/signal_test_masks.npz") as z:
        banks={n:[z[f"{n}_{draw}"] for draw in range(8)] for n in BETAS}
    balanced=[np.full(len(f),p) for p in range(6)]
    def distribution(yh,versions):
        result=np.zeros(len(weights))
        for k in versions:
            cm=np.bincount(36*group+6*y+yh[k,j],minlength=36*len(people)).reshape(-1,6,6)
            tp=weights@np.diagonal(cm,axis1=1,axis2=2);den=weights@(cm.sum(1)+cm.sum(2))
            result+=(2*tp/den).mean(1)/len(versions)
        return result
    independent={}
    intervals=pd.read_csv(d/"analysis/intervals.csv")
    for contrast,panel in [("B-A","six"),("A_fixed-A","six"),("P-S","worst")]:
        acc=np.zeros(len(weights))
        for m in M:
            for s in T:
                for sign,method in zip([1,-1],contrast.split("-")):
                    arm="A" if method=="A_fixed" else method
                    with np.load(d/"scores"/(destination(ds,arm,m,s).name+".npz")) as z:
                        yh=z["pred_corrected" if method=="A_fixed" else "pred"]
                    val=distribution(yh,balanced) if panel=="six" else np.minimum.reduce([distribution(yh,patterns) for patterns in banks.values()])
                    acc+=sign*val/9
        ci=np.percentile(acc,[2.5,97.5])
        r=intervals[(intervals.contrast==contrast)&(intervals.panel==panel)&(intervals.metric=="MacroF1")].iloc[0]
        assert np.allclose(ci,[r.lo,r.hi],rtol=0,atol=1e-12);independent[contrast+" "+panel]=ci.tolist()
    dump(d/"analysis/verification.json",dict(utc=now(),verified_fusion_fits=records,independent_intervals=independent,max_abs_cpu_replay_logit_error=weights_error,
        max_abs_independent_metric_error=max_error,probabilities_independently_rebuilt=True,assignment_replay=True,seconds=time.perf_counter()-begin))
if __name__=="__main__":
    torch.set_num_threads(2)
    for ds in SETS:verify(ds)

