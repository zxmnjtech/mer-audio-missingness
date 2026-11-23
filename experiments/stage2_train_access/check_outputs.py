"""Independent recomputation from serialized inputs, chosen masks, and speaker confusions."""
import json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,recall_score
import train

ROOT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def check(r):
    t0=time.perf_counter()
    cfg=json.loads((r/"protocol.json").read_text())
    d=r/"analysis";a=r/"construction"
    perms=pd.read_csv(a/"permissions.csv")
    t=pd.read_csv(a/"test.csv")
    actors=[set(perms[perms.split==s].actor) for s in ["train","val"]]+[set(t.actor)]
    assert sum(map(len,actors))==len(set.union(*actors))
    grants={}
    for split in ["train","val"]:
        scales=[]
        for p in [0,25,100]:
            with np.load(r/"data"/str(p)/(split+".npz")) as z:
                g=train.gap(z["start"])
                grants[p]=z["access"]
                v=z["v"]; obs=z["a"][~g]
                scales.append([obs.mean(0,dtype="d").astype("f"),obs.std(0,dtype="d").astype("f").clip(1e-5),
                               v.mean(0,dtype="d").astype("f"),v.std(0,dtype="d").astype("f").clip(1e-5)])
                assert not z["a"][g & ~grants[p][:,None]].any()
        assert (grants[0]<=grants[25]).all() and (grants[25]<=grants[100]).all()
        for l in scales[1:]:
            for x,y in zip(l,scales[0]): np.testing.assert_array_equal(x,y)
        if split=="train": expected=scales[0]
    y=t.y.to_numpy() if "y" in t else np.array([cfg["labels"].index(k.split("_")[2]) for k in t["clip"]])
    scores=pd.read_csv(d/"seed_scores.csv").set_index(["method","condition","seed"])
    tests=np.load(a/"test_masks.npz")
    combo,patterns=[],[]
    for s in cfg["seeds"]:
        for folder in sorted((r/"fits"/str(s)).iterdir()):
            rec=json.loads((folder/"run.json").read_text())
            sel=json.loads((folder/"choices.json").read_text())
            with np.load(folder/"scale.npz") as z:
                for key,x in zip(["am","ast","vm","vst"],expected):
                    np.testing.assert_array_equal(z[key],x)
            assert sum(evt=="deny" for evt,_ in rec["reads"])==4
            for evt,path in rec["reads"]:
                if evt=="permit": assert "test" not in Path(path).name and "official_mp3" not in path
            mode,p=rec["mode"],rec["pct"]
            predictions=np.load(r/"evaluation"/str(s)/folder.name/"predictions.npz")
            for k in sel:
                method=k if mode=="shared" else k+str(p)
                arr=predictions[k]
                for c,nd in [("reverse",8),("six",6)]:
                    vals=[]
                    for j in range(nd):
                        pred=arr[tests[f"{c}_{j}"],np.arange(len(y))]
                        vals.append([f1_score(y,pred,average="macro"),recall_score(y,pred,average="macro")])
                    np.testing.assert_allclose(scores.loc[method,c,s][["MacroF1","UAR"]],np.mean(vals,0),atol=1e-12)
            if mode!="B": continue
            split=perms[(perms.split=="train")&(perms.pct==p)].reset_index(drop=True)
            init=split.start.to_numpy()
            granted=split.access.to_numpy().astype(bool)
            with np.load(folder/"masks.npz") as z:
                assert np.array_equal(z["idx"],split.idx)
                for ep in range(cfg["epochs"]):
                    final,extra,base=train.masks(init,granted,ep,s,sel["B"]["param"])
                    for key,mask in [("final",final),("extra",extra),("base",base)]:
                        np.testing.assert_array_equal(z[key][ep],np.packbits(mask,axis=1,bitorder="little")[:,0])
                    if ep>=sel["B"]["epoch"]: continue
                    unique,counts=np.unique(z["final"][ep],return_counts=True)
                    for code,n in zip(unique,counts):
                        patterns.append(dict(seed=s,pct=p,epoch=ep+1,pattern=int(code),count=int(n)))
            matched=r/"fits"/str(s)/f"matched_{p}"
            if p!=100:
                chosen=matched if matched.exists() else r/"fits"/str(s)/"B_100"
                with np.load(chosen/"masks.npz") as control,np.load(folder/"masks.npz") as arm:
                    pop=np.array([int(i).bit_count() for i in range(256)])
                    assert np.array_equal(pop[arm["final"]],pop[control["final"]])
                combo.append(dict(seed=s,pct=p,matched=chosen.name))
    pd.DataFrame(patterns).to_csv(d/"final_patterns.csv",index=False)
    (d/"independent_checks.json").write_text(json.dumps(dict(passed=True,matched=combo,seconds=time.perf_counter()-t0,
         checks=["nested grants","disjoint speakers","hidden bins zero, common visible-only scaler independently refit",
         "four denied opens per trainer","all selected B masks regenerated exactly","all matched loss counts identical on every sample/epoch",
         "sklearn recomputation of reverse and six-start Macro-F1 / UAR per seed, all fitted heads"]),indent=2))

if __name__=="__main__":
    for folder in [ROOT,ROOT/"ravdess_locked"]: check(folder)
