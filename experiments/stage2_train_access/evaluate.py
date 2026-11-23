"""Locked evaluation: load test arrays only here; combine precomputed six-location predictions."""
import sys,json,time,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

R=Path(__file__).resolve().parent
P=next(p for p in R.parents if (p/"protocol_lock.json").exists())
OLD=P/"cremad_missing_shift_20261121_r1/official_mp3"

def evaluate(seed,mode,pct):
    begin=time.perf_counter()
    t=np.load(R/"data/test_eval.npz")
    ids=t["idx"]
    bank=np.load(R/"construction/test_masks.npz")
    assert np.array_equal(bank["idx"],ids)
    dest=R/"evaluation"/str(seed)/f"{mode}_{pct}"
    dest.mkdir(parents=True)
    old=OLD/"runs_v2"/f"seed_{seed}"
    base=R/"fits"/str(seed)
    folder=old if mode=="prior" else base/f"{mode}_{pct}"
    sc=np.load(folder/("scaler.npz" if mode=="prior" else "scale.npz"))
    if mode=="prior":
        am,ast,vm,vst=[sc[k] for k in ["audio_mean","audio_std","video_mean","video_std"]]
        choices={"Random":{},"Video":{},"AudioRandom":{}}
        cached=pd.read_csv(old/"predictions.csv.gz")
    else:
        am,ast,vm,vst=[sc[k] for k in ["am","ast","vm","vst"]]
        choices=json.loads((folder/"choices.json").read_text())
    a=torch.as_tensor((t["a"]-am)/ast,device="cuda")
    v=torch.as_tensor((t["v"]-vm)/vst,device="cuda")
    archive={}
    differences={}
    for m,choice in choices.items():
        path=folder/(m+".pt") if "ref" not in choice else base/(choice["ref"]+".pt")
        state=torch.load(path,map_location="cuda",weights_only=True)
        model=nn.Sequential(nn.Linear(state["0.weight"].shape[1],64),nn.ReLU(),nn.Linear(64,6)).cuda().eval()
        model.load_state_dict(state)
        all_starts=[]
        with torch.no_grad():
            for d in range(6):
                heard=a.clone()
                heard[:,d:d+3]=0
                x=v if m in ["E","Video"] else heard.flatten(1)
                if m not in ["Video","E","AudioRandom"]:
                    x=torch.cat([x,v],1)
                all_starts.append(torch.cat([model(chunk).argmax(1) for chunk in x.split(512)]).cpu().numpy())
            if m in ["B","Random"]:
                x=torch.cat([torch.zeros_like(a).flatten(1),v],1)
                archive[m+"_video_ablation"]=model(x).argmax(1).cpu().numpy()
        six=np.stack(all_starts).astype("int8")
        archive[m]=six
        if mode=="prior":
            vname={"Random":"av","Video":"video_head","AudioRandom":"audio_head"}[m]
            c=cached[(cached.method==m)&(cached.view==vname)]
            diff=0
            if m=="Video":
                diff=(c.set_index("idx").loc[ids].pred.to_numpy()!=six[0]).sum()
            else:
                for key in bank.files:
                    if key=="idx" or key.startswith("six_"):
                        continue
                    cond,d=key.split("_")
                    actual=c[(c.condition==cond)&(c.draw==int(d))].set_index("idx").loc[ids].pred.to_numpy()
                    diff+=int((actual!=six[bank[key],np.arange(len(ids))]).sum())
                    archive[m+"_"+key]=actual.astype("int8")
            differences[m]=int(diff)
    np.savez_compressed(dest/"predictions.npz",idx=ids,**archive)
    test_y=np.array([["ANG","DIS","FEA","HAP","NEU","SAD"].index(k.split("_")[2]) for k in pd.read_csv(R/"construction/test.csv")["clip"]])
    # Score a full draw as part of the endpoint smoke check.
    result={}
    for m in choices:
        yh=archive[m][bank["keep_0"],np.arange(len(ids))]
        cm=np.bincount(6*test_y+yh,minlength=36).reshape(6,6)
        result[m]=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
    (dest/"audit.json").write_text(json.dumps(dict(replay_disagreements=differences,first_draw_F1=result,
        n=len(ids),seconds=time.perf_counter()-begin,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv])),indent=2))

if __name__=="__main__":
    evaluate(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
