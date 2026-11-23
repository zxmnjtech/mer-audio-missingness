import pandas as pd
from settings import *
def lock_config():
    from verify import audit_weights
    audit_error=audit_weights();audit=read(R/"development/receipt.json")
    assert audit["mode"]=="development" and audit["permutation_check"] and audit["loss_check"]
    assert len(audit["denied"])==7
    f=pd.read_csv(R/"development/validation.csv")
    rows=[]
    for lr in LR:
        for ep in EP:
            for alpha in AUX:
                scores={}
                for arm in ARMS:
                    sub=f[(f.lr==lr)&(f.epochs==ep)&(f.arm==arm)&(f.aux==(0. if arm=="sentence" else alpha))]
                    assert len(sub)==1;scores[arm]=float(sub.validation_MacroF1.iloc[0])
                rows.append(dict(lr=lr,epochs=ep,aux=alpha,average=np.mean(list(scores.values())),**scores))
    grid=pd.DataFrame(rows);grid.to_csv(R/"development/candidate_sets.csv",index=False)
    winner=sorted(rows,key=lambda r:(-r["average"],r["epochs"],r["lr"],r["aux"]))[0]
    dump(R/"config_lock.json",dict(utc=now(),selected={k:winner[k] for k in ["lr","epochs","aux"]},development_scores=winner,
         verify_weights_error=audit_error,protocol_hash=hashfile(R/"protocol.json"),weight_files={str(m):hashfile(R/f"weights/{m}.npz") for m in M},
         candidate_hash=hashfile(R/"development/candidate_sets.csv"),code={p.name:hashfile(p) for p in R.glob("*.py")}))
def checked():
    filelock();cfg=read(R/"config_lock.json")
    assert all(hashfile(R/k)==v for k,v in cfg["code"].items()) and all(hashfile(R/f"weights/{k}.npz")==v for k,v in cfg["weight_files"].items())
def fitcheck():
    cfg=read(R/"config_lock.json");ests=[]
    for t in T:
        ref=None
        for m in M:
            folder=fitdir(m,t);z=read(folder/"receipt.json");f=pd.read_csv(folder/"validation.csv")
            assert set(f.arm)==set(ARMS) and f.order_sha256.nunique()==1 and f.init_sha256.nunique()==1
            assert f.lr.eq(cfg["selected"]["lr"]).all() and f.epochs.eq(cfg["selected"]["epochs"]).all()
            assert set(f.loc[f.arm!="sentence","aux"])=={cfg["selected"]["aux"]}
            with np.load(folder/"video_outputs.npz") as v:
                sig=[digest(v[k]) for k in ["train","val","train_idx","val_idx"]]
                if ref is None:ref=sig
                else:assert sig==ref
            if (m,t)==(M[0],T[0]):
                for a in ARMS:
                    assert np.isclose(f[f.arm==a].validation_MacroF1.item(),cfg["development_scores"][a],atol=1e-12,rtol=0)
            ests.append(dict(mask=m,training=t,init=f.init_sha256.iloc[0],order=f.order_sha256.iloc[0],params=z["params"],seconds=z["seconds"],peak_MiB=z["peak_allocated_MiB"]))
    pd.DataFrame(ests).to_csv(R/"training_fairness.csv",index=False)
    dump(R/"training_complete.json",dict(utc=now(),final_heads=36,replicates=9,paired_initialization_and_orders=True,development_selection_reproduced=True))
if __name__=="__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",PYTHONIOENCODING="utf8")
    mode=sys.argv[1]
    if mode=="lock":filelock();lock_config()
    elif mode=="train":
        checked()
        for m in M:
            for t in T:call("train.py",m,t,"final")
        fitcheck()
    elif mode=="evaluate":
        checked();assert read(R/"training_complete.json")["final_heads"]==36
        call("infer.py")
        files=sorted((R/"predictions").glob("*.npz"));assert len(files)==12
        dump(R/"predictions_frozen.json",dict(utc=now(),files={p.name:hashfile(p) for p in files}))
        call("evaluate.py");call("verify.py")
    else:raise ValueError(mode)

