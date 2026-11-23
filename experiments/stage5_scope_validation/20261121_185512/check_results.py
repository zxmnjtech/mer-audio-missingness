import time
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score,recall_score,log_loss
from scope import *
from analysis import arrays,panels

def inspect(ds,smoke):
    tic=time.perf_counter();d=R/ds
    scopepairs=[(M[0],T[0])] if smoke else [(m,t) for m in M for t in T]
    f=pd.read_csv(OLD/ds/"evaluation_inputs/truth_final_evaluation_only.csv")
    ids,y=f.idx.to_numpy(),f.y.to_numpy();n=len(ids);i=np.arange(n)
    split=pd.read_csv(OLD/ds/"audit/split.csv").set_index("idx")
    assert f.idx.is_unique and np.array_equal(split.loc[ids,"actor"],f.actor) and (split.loc[ids,"split"]=="test").all()
    old_rows=pd.read_csv(OLD/ds/"analysis/repeat_metrics.csv").set_index(["assignment","train_seed","experiment","method","panel"])
    people=np.unique(f.actor);group=np.searchsorted(people,f.actor);K=len(people)
    with np.load(OLD/ds/"evaluation_inputs/cluster_draws.npz") as z:
        assert np.array_equal(people,z["actors"]);w=z["multiplicities"].astype(float)
    def bootstrap(predictions,versions):
        value=np.zeros(len(w))
        for starts in versions:
            p=predictions[starts,i]
            cm=np.bincount(36*group+6*y+p,minlength=36*K).reshape(K,6,6)
            value+=(2*(w@np.diagonal(cm,axis1=1,axis2=2))/(w@(cm.sum(1)+cm.sum(2)))).mean(1)/len(versions)
        return value
    max_prob=0.;max_old=0.;independent={};smoke_rows=[]
    for exp,arm,other in [("linear","A","B"),("signal","S","P")]:
        masks=panels(ds,exp=="signal",ids)
        cmps=[other+"-"+arm,arm+"_fixed-"+arm]
        res={k:np.zeros(len(w)) for k in cmps}
        for m,t in scopepairs:
            z=arrays(ds,m,t,exp=="signal",ids);corr=z[arm+"_fixed"]
            p0=softmax(z[arm].astype(float),axis=-1)
            counts=np.load(d/"priors"/f"{m}_{arm}.npy");q=(counts+1)/(counts.sum(1)[:,None]+6)
            p1=p0/q.T[:,None,:];p1/=p1.sum(2,keepdims=True)
            max_prob=max(max_prob,float(np.max(abs(p1-softmax(corr,axis=-1)))))
            zero=adjust(z[arm],q,0)
            assert np.array_equal(zero,z[arm]) and np.array_equal(corr.argmax(2),p1.argmax(2))
            for method in [arm,other]:
                with np.load(OLD/ds/f"scores/{m}_{t}_{method}.npz") as old:
                    assert np.array_equal(old["idx"],ids) and np.array_equal(old["pred"],z[method].argmax(2))
                    if method=="A":assert np.array_equal(old["pred_corrected"],corr.argmax(2))
            for c,versions in masks.items():
                if not smoke and c!="six":continue
                met=[]
                for starts in versions:
                    assert np.all((starts>=0)&(starts<6))
                    p=z[arm][starts,i].argmax(1)
                    met.append([f1_score(y,p,average="macro"),recall_score(y,p,average="macro")])
                value=np.mean(met,0);old=old_rows.loc[(m,t,exp,arm,c),["MacroF1","UAR"]].to_numpy(float)
                max_old=max(max_old,float(np.max(abs(value-old))))
                if smoke:smoke_rows.append(dict(experiment=exp,panel=c,MacroF1=value[0],UAR=value[1]))
            if not smoke:
                bs={a:bootstrap(z[a].argmax(2),masks["six"]) for a in [arm,other,arm+"_fixed"]}
                for k in cmps:
                    left,right=k.split("-");res[k]+=(bs[left]-bs[right])/len(scopepairs)
        if not smoke:
            ci=pd.read_csv(d/"analysis/intervals.csv").set_index(["experiment","contrast","panel","metric"])
            for ct,v in res.items():
                limits=np.quantile(v,[.025,.975]);r=ci.loc[exp,ct,"six","MacroF1"]
                assert np.allclose(limits,[r.lo,r.hi],atol=1e-12,rtol=0);independent[ct]=limits.tolist()
            # Identify changes against the original and separately check absolute proper scores.
            rows=pd.read_csv(d/"analysis/repeat_metrics.csv").set_index(["assignment","train_seed","method","panel"])
            err=pd.read_csv(d/"analysis/error_events.csv.gz")
            for m,t in scopepairs:
                z=arrays(ds,m,t,exp=="signal",ids)
                raw=z[arm].argmax(2);cor=z[arm+"_fixed"].argmax(2);probs=softmax(z[arm+"_fixed"],axis=-1)
                met=[(log_loss(y,p,labels=range(6)),((p-np.eye(6)[y])**2).sum(1).mean()) for p in probs]
                assert np.allclose(np.mean(met,0),rows.loc[(m,t,arm+"_fixed","six"),["NLL","Brier"]].to_numpy(float),atol=1e-12)
                events=err[(err.assignment==m)&(err.train_seed==t)&(err.method==arm+"_fixed")&(err.reference==arm)&(err.panel=="six")&(err.emotion=="ALL")]
                assert events.fixed.sum()==((raw!=y)&(cor==y)).sum() and events.broken.sum()==((raw==y)&(cor!=y)).sum()
    assert max_old<1e-12 and max_prob<1e-12
    if not smoke:
        ix=["experiment","method","panel","assignment","train_seed"]
        new=pd.read_csv(d/"analysis/repeat_metrics.csv").set_index(ix)
        previous=pd.read_csv(OLD/ds/"analysis/repeat_metrics.csv").set_index(ix)
        assert np.allclose(new.loc[previous.index],previous,atol=1e-12,rtol=0)
    dump(d/("smoke_pass.json" if smoke else "verification.json"),dict(utc=now(),pairs=len(scopepairs),test_speakers=K,test_recordings=n,
        lambda_zero_exact=True,max_historical_MacroF1_UAR_error=max_old,max_probability_identity_error=max_prob,
        independently_replayed_CI=independent,smoke_panels=smoke_rows,seconds=time.perf_counter()-tic))
if __name__=="__main__":inspect(sys.argv[1],sys.argv[2]=="smoke")

