"""Evaluate a committed pair. The features, test conditions and video predictions are historical."""
import sys,time,subprocess
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score,recall_score
from common import *

def evaluate(ds,m,s):
    begin=time.perf_counter()
    hist=old(ds)
    base=R/ds
    ainfo,binfo=[read(runpath(ds,m,s,arm)/"fit.json") for arm in "AB"]
    for k in ["init_sha256","order_sha256","epochs","lr","params","val_input"]:
        assert ainfo[k]==binfo[k]
    for info in [ainfo,binfo]:
        assert sum(ev=="deny" for ev,_ in info["reads"])==5
    t=np.load(hist/"data/test_eval.npz");ids=t["idx"]
    bank=np.load(base/"audit/test_masks.npz")
    assert np.array_equal(ids,bank["idx"])
    df=pd.read_csv(hist/"construction/test.csv")
    assert np.array_equal(df.idx,ids)
    y=df.y.to_numpy() if "y" in df else np.array([LABELS.index(k.split("_")[2]) for k in df["clip"]])
    z=np.load(hist/"evaluation"/str(s)/"shared_0/predictions.npz")
    assert np.array_equal(z["idx"],ids) and (z["E"]==z["E"][0]).all()
    raw_a,raw_v=t["a"],t["v"]
    out=base/"predictions"/f"{m}_{s}"
    out.mkdir(parents=True)
    archive=dict(idx=ids,E=z["E"][0])
    smoke={}
    for arm in "AB":
        model=nn.Sequential(nn.Linear(8*769+1536,64),nn.ReLU(),nn.Linear(64,6)).cuda().eval()
        path=runpath(ds,m,s,arm)
        state=torch.load(path/"head.pt",map_location="cpu",weights_only=True);model.load_state_dict(state)
        with np.load(path/"scale.npz") as scaler:
            a=(raw_a-scaler["am"])/scaler["ast"];v=(raw_v-scaler["vm"])/scaler["vst"]
        av=torch.as_tensor(a,device="cuda");vv=torch.as_tensor(v,device="cuda")
        preds=[]
        for pos in range(7):
            x=av.clone()
            if pos<6: x[:,pos:pos+3]=0
            x=torch.cat([x.flatten(1),vv],1)
            with torch.no_grad():
                pred=torch.cat([model(chunk).argmax(1) for chunk in x.split(512)]).cpu().numpy()
            ix=np.arange(0,len(y),19)
            sub=a[ix].copy()
            if pos<6: sub[:,pos:pos+3]=0
            logits=np.maximum(0,np.column_stack([sub.reshape(len(ix),-1),v[ix]])@state["0.weight"].numpy().T+state["0.bias"].numpy())@state["2.weight"].numpy().T+state["2.bias"].numpy()
            assert np.array_equal(logits.argmax(1),pred[ix])
            preds.append(pred)
        archive[arm]=np.array(preds,dtype="int8")
        smoke[arm]=dict(MacroF1=float(np.mean([f1_score(y,p,average="macro") for p in preds[:6]])),
                        UAR=float(np.mean([recall_score(y,p,average="macro") for p in preds[:6]])))
    np.savez_compressed(out/"predictions.npz",**archive)
    save(out/"evaluation.json",dict(cpu_replay_clips=len(ix),panels_replayed=7,n=len(y),six=smoke,
         seconds=time.perf_counter()-begin,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
         command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv])))

if __name__=="__main__": evaluate(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
