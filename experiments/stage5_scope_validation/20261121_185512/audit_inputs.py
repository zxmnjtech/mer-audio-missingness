"""Hash verification, opaque training-only counts, and reuse of immutable original fits."""
import shutil,time,subprocess
import pandas as pd
import torch
from scope import *

def lock():
    tic=time.perf_counter()
    frozen=read(OLD/"lock.json")
    sources=read(OLD/"input_sha256.json").copy()
    assert hashfile(OLD/"input_sha256.json")==frozen["input_inventory"] and hashfile(OLD/"protocol.json")==frozen["protocol"]
    results=read(OLD/"result_sha256.json")
    for k,v in results.items():sources[str(OLD/k)]=v
    for k,v in frozen["code"].items():assert sources[str(OLD/k)]==v
    for ds in SETS:
        for k,v in read(OLD/ds/"audit/build.json")["hashes"].items():sources[str(OLD/ds/"inputs"/k)]=v
    for ds in SETS:
        for path in [S3/ds/"analysis/paired_ci.csv",S4/ds/"analysis/intervals.csv",S3/ds/"audit/assignment.csv.gz"]:
            sources.setdefault(str(path),hashfile(path))
    for name in ["STATUS.md","protocol_lock.json"]:assert str(P/name) in sources
    for path,h in sources.items():assert hashfile(Path(path))==h,path
    for ds in SETS:
        b=OLD/ds;g=S3/ds
        split=pd.read_csv(b/"audit/split.csv");assert split.idx.is_unique and split.groupby("actor").split.nunique().max()==1
        for m in M:
            for s in T:
                for arms in [("A","B"),("S","P")]:
                    u,v=[read(b/f"fits/{m}_{s}_{arm}/fit.json") for arm in arms]
                    assert all(u[k]==v[k] for k in ["init_hash","train_index","val_index","parameters"])
                    for r in [u,v]:
                        arm=r["arm"];ref_val=b/"inputs/signal_val.npz" if arm in ["S","P"] else g/"inputs/val.npz"
                        assert set(r["reads"])=={str(origin(ds,arm,m)),str(ref_val)} and r["denied_probes"]==3
                        assert sorted(r["grid"],key=lambda a:(-a["raw_val_MacroF1"],a["epochs"],a["lr"]))[0]==r["winner"]
                for arm in ["A","S"]:
                    w=torch.load(b/f"fits/{m}_{s}_{arm}/head.pt",map_location="cpu",weights_only=True)
                    assert tuple(w["weight" if arm=="A" else "0.weight"].shape)==((6,7688) if arm=="A" else (64,7688))
        with np.load(g/f"predictions/{M[0]}_{T[0]}/predictions.npz") as old,np.load(S4/ds/f"scores/{M[0]}_{T[0]}/A.npz") as z:
            assert np.array_equal(z["idx"],old["idx"]) and np.array_equal(z["pred_A"],old["A"][:6])
    dump(R/"protocol.json",DESIGN);dump(R/"inputs_sha256.json",sources)
    dump(R/"lock.json",dict(utc=now(),protocol=hashfile(R/"protocol.json"),code={p.name:hashfile(p) for p in sorted(R.glob("*.py"))},
        source_inventory=hashfile(R/"inputs_sha256.json"),verified_files=len(sources),original_lock=frozen["utc"],previous_results_already_known=True,
        original_source_dir=str(OLD),python=sys.version,torch=torch.__version__,numpy=np.__version__,
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip(),seconds=time.perf_counter()-tic))
def counts(ds):
    d=R/ds;d.mkdir();dst=d/"priors";dst.mkdir()
    # Training membership is taken from a label-free split; it supplies no evaluation labels.
    split=pd.read_csv(OLD/ds/"audit/split.csv",usecols=["idx","split"])
    ids=np.sort(split.loc[split.split=="train","idx"])
    paths=[origin(ds,arm,m) for arm in ["A","S"] for m in M];seen=set();permitted(paths,dst,seen)
    rows=[];cells=[]
    for arm in ["A","S"]:
        for m in M:
            path=origin(ds,arm,m)
            with np.load(path,allow_pickle=False) as z:
                uid,y,slots=z["idx"],z["y"],z["slots"]
            assert np.array_equal(np.sort(uid),ids) and np.unique(uid).size==len(uid)
            assert np.all(np.diff(slots)>0) and np.all((slots>=0)&(slots<8)) and slots.shape==(len(uid),5)
            heard=np.zeros((len(uid),8),bool);heard[np.arange(len(uid))[:,None],slots]=True
            k=np.argmin(heard,1)
            assert np.array_equal(~heard,(np.arange(8)>=k[:,None])&(np.arange(8)<k[:,None]+3))
            n=np.bincount(6*y+k,minlength=36).reshape(6,6);q=prior(n,1)
            assert n.sum()==len(ids) and np.allclose(q.sum(1),1)
            np.save(dst/f"{m}_{arm}.npy",n)
            for j in range(6):
                for pos in range(6):cells.append(dict(arm=arm,assignment=m,emotion=C[j],y=j,start=pos,n=n[j,pos],n_class=n[j].sum(),q=q[j,pos],offset=-np.log(q[j,pos])))
            rows.append(pd.DataFrame(dict(arm=arm,assignment=m,idx=uid,y=y,start=k)))
    pd.concat(rows).to_csv(dst/"train_rows.csv",index=False)
    pd.DataFrame(cells).to_csv(dst/"cells.csv",index=False)
    dump(dst/"access.json",dict(read=sorted(seen),members=["idx","y","slots"],train=len(ids),overlaps_validation_or_test=False))
def reuse(ds):
    """Keep the retrained smoke models after exact equality checks. Reuse all other final fits by value."""
    b=OLD/ds;d=R/ds;logs=[]
    for old in sorted((b/"fits").iterdir()):
        if not old.is_dir():continue
        dest=d/"fits"/old.name
        first=dest.exists()
        if first:
            current=torch.load(dest/"head.pt",weights_only=True,map_location="cpu")
            orig=torch.load(old/"head.pt",weights_only=True,map_location="cpu")
            assert all(torch.equal(current[k],v) for k,v in orig.items())
            with np.load(dest/"scale.npz") as sc,np.load(old/"scale.npz") as ref:
                assert all(np.array_equal(sc[k],ref[k]) for k in ref.files)
        else:shutil.copytree(old,dest)
        logs.append(dict(fit=old.name,source=str(old),checkpoint_sha256=hashfile(dest/"head.pt"),smoke_retrained=first))
    assert len(logs)==39 and sum(z["smoke_retrained"] for z in logs)==(5 if ds==SETS[0] else 0)
    dump(d/"model_provenance.json",logs)
if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="counts":counts(sys.argv[2])
    else:reuse(sys.argv[2])

