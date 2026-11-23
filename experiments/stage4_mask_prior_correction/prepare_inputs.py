"""Provenance, A-only counts, and label-free visible test deliveries; never opens a B training archive."""
import ast,platform,subprocess,time
import pandas as pd
import torch
from design import *

def freeze():
    start=time.perf_counter()
    cfg=read(S3/"protocol.json")
    assert (M,T,C)==(cfg["assignment_seeds"],cfg["training_seeds"],["ANG","DIS","FEA","HAP","NEU","SAD"])
    files=[PROJECT/"STATUS.md",PROJECT/"protocol_lock.json",S1/"prepare.py",S1/"official_audio.py",
           S1/"experiment_v2.py",S1/"official_mp3/features/SUCCESS.json",S2/"build.py",S2/"ravdess.py",S2/"train.py",S2/"evaluate.py",
           S3/"lock.json",S3/"protocol.json",S3/"fit.py",S3/"construct.py",S3/"common.py",S3/"eval_pair.py",S3/"analyze.py",*list((S3/"report_zh").glob("*.html"))]
    for ds in SETS:
        g=S3/ds;h=hist(ds)
        files += [h/"construction/test.csv",h/"construction/test_masks.npz",h/"data/test_eval.npz",
                  g/"audit/test_masks.npz",g/"audit/split.csv",g/"audit/counts.csv",g/"audit/assignment.csv.gz",
                  g/"audit/construction.json",g/"audit/independent_final.json",g/"analysis/arm_scores.csv",g/"inputs/val.npz"]
        for m in M:
            files.append(g/f"inputs/{m}_A.npz")
            for s in T:
                files += [g/f"predictions/{m}_{s}/predictions.npz",g/f"fits/{m}_{s}_A/fit.json"]
                for arm in ["A","B"]:
                    files += [g/f"fits/{m}_{s}_{arm}"/k for k in ["head.pt","scale.npz"]]
        for s in T: files += [h/f"fits/{s}/shared_0"/k for k in ["E.pt","scale.npz"]]
    inventory={str(f):hashfile(f) for f in files}
    oldlock=read(S3/"lock.json")
    for p,digest in inventory.items():
        historical=oldlock["sources"].get(p)
        if Path(p).parent==S3: historical=oldlock["code"].get(Path(p).name,historical)
        if historical: assert digest==historical,p
    dump(ROOT/"protocol.json",DESIGN)
    dump(ROOT/"source_sha256.json",inventory)
    dump(ROOT/"lock.json",dict(utc=now(),code={p.name:hashfile(p) for p in sorted(ROOT.glob("*.py"))},
         protocol_sha256=hashfile(ROOT/"protocol.json"),source_list_sha256=hashfile(ROOT/"source_sha256.json"),
         python=sys.version,executable=sys.executable,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,
         cpu=platform.processor(),gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip(),
         seconds=time.perf_counter()-start))
def prepare(ds):
    start=time.perf_counter()
    base=ROOT/ds;base.mkdir()
    audit=base/"audit";audit.mkdir()
    panels=base/"visible_test";panels.mkdir()
    g=S3/ds
    split=pd.read_csv(g/"audit/split.csv",usecols=["idx","actor","split"])
    assert split.idx.is_unique and split.groupby("actor").split.nunique().max()==1
    split.to_csv(audit/"split_ids.csv",index=False)
    ids={k:np.sort(v.idx.to_numpy()) for k,v in split.groupby("split")}
    with np.load(g/"inputs/val.npz") as z: assert np.array_equal(np.sort(z["idx"]),ids["val"])
    # Only the evaluation materializer opens the historical unlabelled feature bank.
    with np.load(hist(ds)/"data/test_eval.npz") as z:
        assert set(z.files)=={"idx","a","v"} and np.array_equal(np.sort(z["idx"]),ids["test"])
        a,v,idx=z["a"],z["v"],z["idx"]
    assert a.shape==(len(idx),8,769) and v.shape==(len(idx),1536)
    np.save(panels/"idx.npy",idx);np.save(panels/"v.npy",v)
    for k in range(6):
        np.save(panels/f"start{k}.npy",a[:,[j for j in range(8) if j not in range(k,k+3)]])
    del a,v
    assert hashfile(g/"audit/test_masks.npz")==hashfile(hist(ds)/"construction/test_masks.npz")
    counts=[]; offsets=[]; audits=[]
    # Replay the literal historical RNG function using only the A train labels.
    src=(S1/"experiment_v2.py").read_text(encoding="utf8")
    fn=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=="sample_starts")
    env={"np":np};exec(compile(ast.Module([fn],type_ignores=[]),str(S1/"experiment_v2.py"),"exec"),env)
    old_counts=pd.read_csv(g/"audit/counts.csv").query("arm=='A' and split=='train'")
    receipts=read(g/"audit/construction.json")["pack_sha256"]
    with pd.read_csv(g/"audit/assignment.csv.gz",chunksize=4096) as chunks:
        manifests=pd.concat([f.loc[(f.arm=="A") & (f.split=="train"),["assignment","idx","y","start","visible_bits","allow_complete","allow_extra_mask"]] for f in chunks])
    frozen=read(ROOT/"source_sha256.json")
    for m in M:
        train=g/f"inputs/{m}_A.npz"
        assert frozen[str(train)]==receipts[train.name]
        with np.load(train) as z:
            idx,y,slots=z["idx"],z["y"],z["slots"]
        assert np.array_equal(np.sort(idx),ids["train"]) and np.all((y>=0)&(y<6))
        assert np.all(np.diff(slots,axis=1)>0) and slots.shape==(len(idx),5)
        visible=np.zeros((len(idx),8),bool);visible[np.arange(len(idx))[:,None],slots]=True
        pos=(~visible).argmax(1)
        assert np.array_equal(~visible,(np.arange(8)>=pos[:,None]) & (np.arange(8)<pos[:,None]+3))
        assert np.array_equal(pos,env["sample_starts"](y,np.random.default_rng(m),"keep"))
        f=manifests.query("assignment==@m").set_index("idx")
        assert f.index.is_unique and len(f)==len(idx)
        f=f.loc[idx]
        assert np.array_equal(f.y,y) and np.array_equal(f.start,pos) and (f[["allow_complete","allow_extra_mask"]]==0).all().all()
        assert np.array_equal(f.visible_bits,np.packbits(visible,axis=1,bitorder="little").ravel())
        pd.DataFrame(dict(idx=idx,assignment=m,y=y,start=pos)).to_csv(audit/f"train_{m}.csv.gz",index=False)
        n=np.bincount(y.astype(int)*6+pos,minlength=36).reshape(6,6)
        expect=old_counts.query("seed==@m").set_index("emotion").loc[C,[f"start{k}" for k in range(6)]]
        assert np.array_equal(n,expect)
        for s in T:
            receipt=read(g/f"fits/{m}_{s}_A/fit.json")
            assert receipt["train_input"]==receipts[train.name] and receipt["training_seed"]==s and receipt["arm"]=="A"
        np.save(audit/f"counts_{m}.npy",n)
        for ci,label in enumerate(C):
            for k in range(6):
                row=dict(assignment=m,y=ci,emotion=label,start=k,n=int(n[ci,k]),n_class=int(n[ci].sum()),empty=n[ci,k]==0,rare=n[ci,k]<10)
                for name,(alpha,strength) in V.items():
                    q=prior(n,alpha);assert np.allclose(q.sum(1),1,rtol=0,atol=2e-15)
                    row["q_"+name]=q[ci,k];row["offset_"+name]=-strength*np.log(q[ci,k])
                counts.append(row)
        for name,(alpha,strength) in V.items():
            adj=-strength*np.log(prior(n,alpha))
            for k in range(6):
                offsets.append(dict(assignment=m,variant=name,start=k,min_offset=adj[:,k].min(),max_offset=adj[:,k].max(),spread=np.ptp(adj[:,k])))
        audits.append(dict(assignment=m,n=len(idx),val_overlap=int(np.intersect1d(idx,ids["val"]).size),test_overlap=int(np.intersect1d(idx,ids["test"]).size),
                           rng_exact=True,archive_members_read=["idx","y","slots"],manifest_match=True))
    pd.DataFrame(counts).to_csv(audit/"counts_probabilities.csv",index=False)
    pd.DataFrame(offsets).to_csv(audit/"offset_spread.csv",index=False)
    dump(audit/"receipt.json",dict(splits={k:dict(n=len(f),speakers=sorted(map(int,f.actor.unique()))) for k,f in split.groupby("split")},
         counts=audits,deliveries={p.name:hashfile(p) for p in panels.iterdir()},seconds=time.perf_counter()-start))
if __name__=="__main__":
    if sys.argv[1]=="lock": freeze()
    else: prepare(sys.argv[1])

