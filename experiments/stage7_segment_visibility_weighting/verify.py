"""Independent CPU checks of weighted training deliveries, model outputs, and the two primary intervals."""
import pandas as pd
from sklearn.metrics import f1_score
from settings import *

def audit_weights():
    maximum=0
    for m in M:
        with np.load(trainpack(m)) as z,np.load(R/f"weights/{m}.npz") as w:
            slots=z["slots"];y=z["y"]
            assert np.array_equal(w["idx"],z["idx"]) and np.array_equal(w["slots"],slots)
            missing=[sorted(set(range(8))-set(row)) for row in slots];starts=np.array([a[0] for a in missing])
            assert all(a==list(range(s,s+3)) for a,s in zip(missing,starts))
            count=np.stack([np.histogram(starts[y==j],bins=np.arange(7))[0] for j in range(6)])
            pos=np.array([[(slots[y==j]==k).sum() for k in range(8)] for j in range(6)])
            rec=np.repeat((np.bincount(y)[y]/(6*count[y,starts]))[:,None],5,axis=1)
            ref=np.array([5,4,3,3,3,3,4,5])/6
            seg=np.bincount(y)[y,None]*ref[slots]/pos[y[:,None],slots]
            for name,observed in [("record",rec),("segment",seg)]:
                check=observed/observed.mean();maximum=max(maximum,float(np.max(abs(check-w[name]))))
    assert maximum<1e-12
    return maximum
def final():
    begin=time.perf_counter()
    error=audit_weights()
    f=pd.read_csv(H/"evaluation_inputs/truth_final_evaluation_only.csv")
    y=f.y.to_numpy();speakers,g=np.unique(f.actor,return_inverse=True);n=len(y)
    with np.load(H/"analysis/cluster_draws.npz") as z:w=z["multiplicities"].astype(float)
    dist={k:np.zeros(len(w)) for k in ["segment-equal","segment-record","equal-sentence"]}
    old=pd.read_csv(R/"analysis/repeat_metrics.csv").set_index(["method","mask","training","panel"])
    maxlogit=0;vidmax=0
    for m in M:
        with np.load(trainpack(m)) as source:
            x=source["visible"].reshape(-1,769);mean=x.mean(0,dtype=float);std=x.std(0,dtype=float).clip(1e-5)
        for t in T:
            folder=fitdir(m,t);info=read(folder/"receipt.json")
            assert info["training_pack_members"]==["visible","v","idx","y"] and len(info["allowed_reads"])==5 and len(info["denied"])==7
            with np.load(folder/"audio_scale.npz") as sc:
                assert np.array_equal(mean.astype("f"),sc["mean"]) and np.array_equal(std.astype("f"),sc["std"])
                mu=sc["mean"];sd=sc["std"]
            with np.load(R/f"predictions/{m}_{t}.npz") as z, np.load(R/f"predictions/video_{t}.npz") as vz:
                assert np.array_equal(z["idx"],f.idx)
                preds={a:z["pred_"+a] for a in ARMS};vid=vz["logits"]
                for a in ARMS:
                    values=[]
                    for k,pr in enumerate(preds[a]):
                        values.append(f1_score(y,pr,average="macro"))
                    assert abs(np.mean(values)-old.loc[(a,m,t,"six"),"MacroF1"])<1e-12
                    state=torch.load(folder/f"{a}.pt",map_location="cpu",weights_only=True)
                    ix=np.arange(0,n,73)
                    for k in range(6):
                        xx=(np.load(H/f"visible_test/start{k}.npy",mmap_mode="r")[ix]-mu)/sd
                        hh=np.maximum(0,xx.astype(float)@state["0.weight"].numpy().T+state["0.bias"].numpy())
                        joined=(hh@state["2.weight"].numpy().T+state["2.bias"].numpy()).sum(1)/5+vid[ix].astype(float)
                        maxlogit=max(maxlogit,float(np.abs(joined-z[a][k,ix]).max()))
                        assert np.array_equal(joined.argmax(1),preds[a][k,ix])
                res={}
                for a in ARMS:
                    val=np.zeros(len(w))
                    for pr in preds[a]:
                        cm=np.bincount(36*g+6*y+pr,minlength=36*len(speakers)).reshape(-1,6,6)
                        val+=(2*(w@np.diagonal(cm,axis1=1,axis2=2))/(w@(cm.sum(1)+cm.sum(2)))).mean(1)/6
                    res[a]=val
                for name in dist:
                    left,right=name.split("-");dist[name]+=(res[left]-res[right])/9
    assert maxlogit<1e-4
    ci=pd.read_csv(R/"analysis/intervals.csv").set_index(["contrast","panel","metric"]);replay={}
    for ct,val in dist.items():
        bounds=np.quantile(val,[.025,.975]);r=ci.loc[ct,"six","MacroF1"]
        assert np.allclose(bounds,[r.lo,r.hi],atol=1e-12,rtol=0);replay[ct]=bounds.tolist()
    dump(R/"analysis/verification.json",dict(utc=now(),weight_max_abs_error=error,max_independent_test_logit_difference=maxlogit,independent_intervals=replay,seconds=time.perf_counter()-begin))
if __name__=="__main__":final()

