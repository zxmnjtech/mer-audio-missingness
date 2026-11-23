"""Post-freeze audits of identifiability, generator marginal errors, and an independent simplex solve."""
import pandas as pd
from scipy.optimize import minimize
from settings import *
def diag(ds):
    from estimate import confusion
    b=R/ds;out=b/"analysis";mp=read(b/"private/map.json")
    cal=np.load(b/"cal/source.npz");ad=np.load(b/"adapt/video.npz");truth=np.load(b/"private/adapt_truth.npz");yy=truth["y"];assert np.array_equal(ad["idx"],truth["idx"])
    rows=[];quality=[];support=[];cvrows=[];slsqp_errors=[]
    for m in M:
        n=np.load(b/f"source/n_{m}.npy")
        for j in range(6):
            for k in range(6):support.append(dict(mask=m,y=C[j],position=k,n=n[j,k],class_n=n[j].sum(),q=prior(n,1)[j,k]))
    mpids=np.load(S5/ds/"audit/signal_probabilities.npz")
    pi=np.load(b/"source/class_prior.npy")
    for t in T:
        conf=np.load(b/f"estimates/C_{t}.npz");c=conf["C"];h=ad[str(t)].argmax(1);ct,adcounts=confusion(yy,h)
        hc=cal[str(t)].argmax(1);pc=prob(cal[str(t)]);correct=hc==cal["y"];confidence=pc.max(1)
        ece=sum(abs(np.sum((correct-confidence)[np.minimum((confidence*10).astype(int),9)==j])) for j in range(10))/len(hc)
        quality.append(dict(training=t,rank=int(conf["rank"]),condition=float(conf["condition"]),singular=conf["singular_values"].tolist(),class_sizes=conf["n_class"].tolist(),
          cal_video_acc=correct.mean(),cal_video_UAR=np.diag(c).mean(),cal_video_NLL=-np.log(pc[np.arange(len(hc)),cal["y"]]).mean(),cal_video_ECE=ece,
          adapt_video_acc=(h==yy).mean(),C_adapt_minus_cal_Fro=np.linalg.norm(ct-c)))
        for tok,meta in mp.items():
            if meta["role"]!="a":continue
            name=meta["condition"];fn=b/f"estimates/{tok}_{t}_bbse.npz"
            if not fn.is_file():continue
            pm=np.load(b/f"batches/{tok}.npz")["start"];obs=np.bincount(6*yy+pm,minlength=36).reshape(6,6)/len(yy)
            exp=np.load(b/f"private/a_{name}_expected.npy");test_exp=np.load(b/f"private/t_{name}_expected.npy")
            if name==ENERGY:
                idx=np.searchsorted(mpids["idx"],ad["idx"]);q=mpids["high"][idx]
            else:q=(exp/exp.sum(1,keepdims=True))[yy]
            exact_B=np.eye(6)[h].T@q/len(yy)
            for method in ["bbse","ridge"]:
                with np.load(b/f"estimates/{tok}_{t}_{method}.npz") as z:
                    U=z["U"];effective=z["conditional"]*z["observed"]
                    rows.append(dict(training=t,adapt=meta["draw"],panel=name,method=method,
                        TV_expected_adapt=.5*np.abs(U-exp).sum(),TV_smoothed_expected=.5*np.abs(effective-exp).sum(),
                        TV_realized_adapt=.5*np.abs(U-obs).sum(),TV_test_expected=.5*np.abs(U-test_exp).sum(),
                        TV_independent_baseline=.5*np.abs(pi[:,None]*z["observed"]-exp).sum(),
                        residual=float(z["residual"]),same_adapt_video_true_C_residual=np.linalg.norm(exact_B-ct@exp),
                        calibration_C_expected_residual=np.linalg.norm(exact_B-c@exp),fallback=bool(z["fallback"]),empty_columns=int(z["empty_columns"])))
                    if t==T[0] and meta["draw"]==0 and name=="keep":
                        lam=0 if method=="bbse" else read(R/"tuning/locked_choice.json")["ridge"]
                        for k in range(6):
                            p=z["observed"][k];obs_v=z["B"][:,k]/p
                            fun=lambda r: np.sum((c@r-obs_v)**2)+lam*np.sum((r-pi)**2)
                            sol=minimize(fun,pi,method="SLSQP",bounds=[(0,1)]*6,constraints=[dict(type="eq",fun=lambda r:r.sum()-1)],options=dict(ftol=1e-12,maxiter=500))
                            assert sol.success
                            if not z["fallback"]:slsqp_errors.append(abs(fun(U[:,k]/p)-sol.fun))
    assert max(slsqp_errors,default=0)<1e-8
    pd.DataFrame(support).to_csv(out/"source_support.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"estimation_errors.csv",index=False)
    dump(out/"C_audit.json",quality)
    # Replay primary ridge-fixed confidence interval, including worst inside each draw.
    df=pd.read_csv(out/"intervals.csv").set_index(["contrast","panel","metric"])
    with np.load(b/"private/test_truth.npz") as z:yt=z["y"];people,groups=np.unique(z["actor"],return_inverse=True)
    with np.load(S4/ds/"analysis/cluster_draws.npz") as z:w=z["multiplicities"].astype(float)
    dist=np.zeros((len(w),2))
    for m in M:
        for t in T:
            for a in range(3):
                tmp={}
                for cnd in COND:
                    token=next(k for k,info in mp.items() if info==dict(role="a",condition=cnd,draw=a,seed=AD[a]))
                    with np.load(b/f"predictions/{token}_{m}_{t}.npz") as z:
                        for method in ["ridge","fixed"]:
                            p=z["pred_"+method];values=np.zeros(len(w))
                            for yp in p:
                                cm=np.bincount(36*groups+6*yt+yp,minlength=36*len(people)).reshape(-1,6,6)
                                values+=(2*(w@np.diagonal(cm,axis1=1,axis2=2))/(w@(cm.sum(1)+cm.sum(2)))).mean(1)/3
                            tmp[method,cnd]=values
                for j,cond in enumerate(["keep","worst"]):
                    fn=lambda method: tmp[method,"keep"] if cond=="keep" else np.minimum.reduce([tmp[method,c] for c in COND])
                    dist[:,j]+=(fn("ridge")-fn("fixed"))/27
    for j,k in enumerate(["keep","worst"]):
        row=df.loc["ridge-fixed",k,"MacroF1"];assert np.allclose(np.percentile(dist[:,j],[2.5,97.5]),[row.lo,row.hi],atol=1e-12)
    dump(out/"verified.json",dict(utc=now(),max_QP_objective_error=max(slsqp_errors,default=0),bootstrap_replay=["ridge-fixed keep","ridge-fixed worst"]))
if __name__=="__main__":diag(sys.argv[1])

