"""One predeclared development-only contrast on frozen CREMA-D energy residuals."""
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

R = Path(__file__).resolve().parent
P = next(p for p in R.parents if (p/"STATUS.md").is_file() and (p/"protocol_lock.json").is_file())
V = P/"cremad_visible_energy_audio_head"
S7 = P/"stage7_segment_visibility_weighting"
VAL = P/"stage3_fixed_mask_assignment/CREMA-D/inputs/val.npz"
SPLIT = S7/"split.csv"
M = [731035,731036,731037]
T = [20260929,20260930,20261001]
CONDITIONS = ["reverse_proxy","keep_proxy","observed_val"]
sys.path.insert(0,str(V))
from voice_model import VisibleEnergyHead

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def save(p,x):
    with p.open("x",encoding="utf8") as f:
        json.dump(x,f,indent=2,ensure_ascii=False)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def macro(cm):
    den=cm.sum(-1)+cm.sum(-2)
    return np.divide(2*np.diagonal(cm,axis1=-2,axis2=-1),den,out=np.zeros(den.shape),where=den!=0).mean(-1)

@torch.inference_mode()
def main():
    historic = P/"stage2_train_access/train.py"
    src=read(V/"inputs_sha256.json");frozen=read(V/"fits_frozen.json")["files"]
    oldlock=read(V/"design_lock.json");prior=read(V/"protocol.json")
    assert prior["assignment"]==M and prior["training"]==T
    assert sha(V/"voice_model.py")==oldlock["code"]["voice_model.py"]
    inputs={str(p):sha(p) for p in (VAL,SPLIT,historic,V/"voice_model.py",V/"fits_frozen.json")}
    for p in (VAL,SPLIT):assert inputs[str(p)]==src[str(p)]
    for m in M:
        for t in T:
            cp=V/f"fits/{m}_{t}/prosody.pt";vh=S7/f"fits/{m}_{t}/video_outputs.npz"
            assert sha(cp)==frozen[cp.relative_to(V).as_posix()] and sha(vh)==src[str(vh)]
            inputs[str(cp)]=sha(cp);inputs[str(vh)]=sha(vh)
    save(R/"lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),script=sha(Path(__file__)),sha256=inputs,
         only_strengths=[1,2],weights="historical stage2 validation_weights; reverse proxy primary, keep proxy and observed validation descriptive",
         gate="2 minus 1 on reverse validation proxy, nine positive and paired 95% lower bound above zero; stop at development check, no new test scoring",
         inference="No parameter fitting, no mask changes or extra training seeds. Residual strength doubles in logits space; video and base fixed.",
         uncertainty="10,000 paired speaker draws seed 424242, conditional on frozen models, fixed legal validation views and full-development post-stratification weights."))
    spec=importlib.util.spec_from_file_location("historical_weights",historic)
    history=importlib.util.module_from_spec(spec);spec.loader.exec_module(history)
    with np.load(VAL,allow_pickle=False) as z:
        ids,y,slots,x=[z[k] for k in ("idx","y","slots","visible")]
    sp=pd.read_csv(SPLIT)
    assert sp.groupby("actor").split.nunique().max()==1
    actors=sp.loc[sp.split=="val"].set_index("idx").loc[ids,"actor"].to_numpy()
    speakers,group=np.unique(actors,return_inverse=True)
    assert len(speakers)==18 and len(ids)==len(set(ids))==1468 and x.shape==(1468,5,769)
    seen=np.zeros((len(ids),8),dtype=bool);seen[np.arange(len(ids))[:,None],slots]=True
    st=np.argmin(seen,axis=1)
    assert np.array_equal(~seen,(np.arange(8)>=st[:,None])&(np.arange(8)<st[:,None]+3))
    keep,_,rev=history.validation_weights(y,st)
    weight=dict(reverse_proxy=rev,keep_proxy=keep,observed_val=np.ones(len(ids)))
    ess={c:float(a.sum()**2/(a@a)) for c,a in weight.items()}
    draws=np.random.default_rng(424242).integers(18,size=(10000,18))
    w=np.stack([np.bincount(d,minlength=18) for d in draws]).astype(float)
    torch.set_num_threads(2);dev="cuda" if torch.cuda.is_available() else "cpu"
    audio=torch.as_tensor(x,device=dev)
    rows=[];bydraw={c:[] for c in CONDITIONS};predbank=dict(idx=ids)
    for m in M:
        for t in T:
            model=VisibleEnergyHead.load(V/f"fits/{m}_{t}/prosody.pt",dev)
            with np.load(S7/f"fits/{m}_{t}/video_outputs.npz") as z:
                assert np.array_equal(z["val_idx"],ids)
                video=torch.as_tensor(z["val"],device=dev)
            base,features=model.describe(audio)
            delta=model.contrast(features)
            preds=[(base+video+scale*delta).argmax(1).cpu().numpy() for scale in (1,2)]
            original=next(a["validation_f1"] for a in read(V/f"fits/{m}_{t}/receipt.json")["arms"] if a["arm"]=="prosody")
            assert np.isclose(f1_score(y,preds[0],average="macro"),original,rtol=0,atol=1e-12)
            predbank[f"pred_{m}_{t}"]=np.stack(preds)
            for c,a in weight.items():
                mats=np.stack([np.bincount(group*36+y*6+p,weights=a,minlength=18*36).reshape(18,6,6) for p in preds])
                point=macro(mats.sum(1));boot=macro((w@mats.transpose(1,0,2,3).reshape(18,-1)).reshape(-1,2,6,6))
                for j,pred in enumerate(preds):
                    assert abs(point[j]-f1_score(y,pred,average="macro",sample_weight=a))<1e-12
                bydraw[c].append(boot[:,1]-boot[:,0])
                rows.append(dict(mask=m,training=t,condition=c,one=point[0],two=point[1],gain=point[1]-point[0]))
    np.savez_compressed(R/"validation_predictions.npz",**predbank)
    tab=pd.DataFrame(rows);tab.to_csv(R/"nine_repeats.csv",index=False)
    summary=[]
    for c in CONDITIONS:
        g=tab[tab.condition==c]
        lo,hi=np.quantile(np.mean(bydraw[c],axis=0),[.025,.975])
        summary.append(dict(panel=c,one=g.one.mean(),two=g.two.mean(),gain=g.gain.mean(),positive=int((g.gain>0).sum()),lo=lo,hi=hi,ESS=ess[c]))
    df=pd.DataFrame(summary);df.to_csv(R/"summary.csv",index=False)
    mainrow=summary[0];passed=bool(mainrow["positive"]==9 and mainrow["lo"]>0)
    save(R/"receipt.json",dict(utc=datetime.now(timezone.utc).isoformat(),device=dev,models=9,validation_recordings=len(ids),
         speakers=speakers.tolist(),original_validation_scores_reproduced=True,new_test_predictions=0,validation_gate=passed,summary=summary))
    print(df.to_string(index=False))
if __name__=="__main__":main()
