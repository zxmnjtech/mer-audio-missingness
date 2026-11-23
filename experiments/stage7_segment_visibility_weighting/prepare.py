"""Provenance and per-mask weighting. Audio tensors are never opened by the weight builder."""
import pandas as pd
from settings import *

def prelock():
    history=read(S3/"protocol.json");assert history["assignment_seeds"]==M and history["training_seeds"]==T
    sources=[P/"STATUS.md",P/"protocol_lock.json",S1/"prepare.py",S1/"official_audio.py",S1/"official_mp3/features/SUCCESS.json",
             S3/"protocol.json",S3/"construct.py",S3/"fit.py",G/"audit/split.csv",G/"audit/counts.csv",G/"audit/construction.json",G/"inputs/val.npz",
             S4/"design.py",S4/"evaluate.py",S4/"score.py",S4/"protocol.json",H/"audit/receipt.json",H/"analysis/repeat_metrics.csv",H/"analysis/cluster_draws.npz",
             H/"evaluation_inputs/truth_final_evaluation_only.csv",H/"evaluation_inputs/locked_test_masks.npz",*(H/"visible_test").glob("*.npy")]
    for m in M:
        sources.extend([trainpack(m),H/f"audit/train_{m}.csv.gz"])
        for t in T:sources.append(H/f"scores/{m}_{t}/A.npz")
    for t in T:sources.extend([vfiles(t)/"E.pt",vfiles(t)/"scale.npz",vfiles(t)/"choices.json",H/f"scores/video_{t}.npz"])
    inventory={str(p):hashfile(p) for p in sources}
    previous=read(S4/"source_sha256.json");results=read(S4/"result_sha256.json")
    for p in sources:
        if str(p) in previous:assert inventory[str(p)]==previous[str(p)],p
        if p.is_relative_to(S4) and p.relative_to(S4).as_posix() in results:assert inventory[str(p)]==results[p.relative_to(S4).as_posix()],p
    for name,sha in read(G/"audit/construction.json")["pack_sha256"].items():
        if name=="val.npz" or "_A" in name:assert inventory[str(G/"inputs"/name)]==sha
    for name,sha in read(H/"audit/receipt.json")["deliveries"].items():assert inventory[str(H/"visible_test"/name)]==sha
    sp=pd.read_csv(G/"audit/split.csv",usecols=["idx","actor","split","bin_samples"])
    assert sp.idx.is_unique and sp.groupby("actor").split.nunique().max()==1
    sp.to_csv(R/"split.csv",index=False)
    with np.load(G/"inputs/val.npz") as z:
        val=sp[sp.split=="val"];assert np.array_equal(z["idx"],val.idx)
        validate(z["slots"]);assert z["visible"].shape==(len(val),5,769)
    dump(R/"protocol.json",PROTOCOL);dump(R/"inputs_sha256.json",inventory)
    dump(R/"design_lock.json",dict(utc=now(),protocol=hashfile(R/"protocol.json"),inputs=hashfile(R/"inputs_sha256.json"),
        code={p.name:hashfile(p) for p in sorted(R.glob("*.py"))},python=sys.version,torch=torch.__version__,numpy=np.__version__,gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip(),
        roles={k:dict(n=len(g),actors=list(map(int,sorted(g.actor.unique())))) for k,g in sp.groupby("split")}))
def validate(slots):
    assert slots.shape[1:]==(5,) and np.all(np.diff(slots,axis=1)>0) and np.all((slots>=0)&(slots<8))
    seen=np.zeros((len(slots),8),bool);seen[np.arange(len(slots))[:,None],slots]=True
    start=np.argmin(seen,1)
    assert np.array_equal(~seen,(np.arange(8)>=start[:,None])&(np.arange(8)<start[:,None]+3))
    return start
def ess(w):
    return float(w.sum()**2/(w*w).sum())
def weights():
    filelock();sp=pd.read_csv(R/"split.csv");idxtrain=sp.loc[sp.split=="train","idx"].to_numpy()
    out=R/"weights";out.mkdir()
    allowed=[trainpack(m) for m in M]+[H/f"audit/train_{m}.csv.gz" for m in M]
    opened,blocked=guard(allowed,out,[S2/"data/100/train.npz",H/"evaluation_inputs/truth_final_evaluation_only.csv"])
    qvis=np.mean([(np.arange(8)<k)|(np.arange(8)>=k+3) for k in range(6)],axis=0)
    assert np.array_equal(qvis,np.array([5,4,3,3,3,3,4,5])/6)
    cells=[];summaries=[];max_residual=0
    for m in M:
        with np.load(trainpack(m)) as z:ids,y,slots=z["idx"],z["y"],z["slots"]
        start=validate(slots);N=len(ids)
        assert np.array_equal(ids,idxtrain) and np.unique(ids).size==N and np.array_equal(np.unique(y),np.arange(6))
        original=pd.read_csv(H/f"audit/train_{m}.csv.gz").set_index("idx").loc[ids]
        assert np.array_equal(start,original.start) and np.array_equal(y,original.y)
        ny=np.bincount(y,minlength=6);nr=np.bincount(6*y+start,minlength=36).reshape(6,6)
        nv=np.bincount((8*y[:,None]+slots).ravel(),minlength=48).reshape(6,8)
        assert np.array_equal(nr.sum(1),ny) and np.array_equal(nv.sum(1),5*ny)
        ws={}
        for label,n,q in [("record",nr,np.ones(6)/6),("segment",nv,qvis)]:
            prop=n/ny[:,None]
            lookup=np.divide(q,prop,out=np.full_like(prop,np.nan),where=prop>0)
            raw=np.repeat(lookup[y,start,None],5,axis=1) if label=="record" else lookup[y[:,None],slots]
            assert np.isfinite(raw).all()
            normalizer=raw.mean();w=raw/normalizer;ws[label]=w
            assert np.isclose(w.mean(),1) and w.shape==(N,5)
            for j in range(6):
                for k in range(n.shape[1]):
                    cells.append(dict(mask=m,weight_type=label,y=j,emotion=C[j],index=k,class_n=ny[j],n=n[j,k],source_probability=prop[j,k],reference_probability=q[k],zero_support=n[j,k]==0,raw_weight=lookup[j,k],weight=lookup[j,k]/normalizer))
            summaries.append(dict(mask=m,weight_type=label,n_record=N,n_segments=N*5,normalizer=normalizer,raw_min=raw.min(),raw_max=raw.max(),
                observed_min=w.min(),observed_max=w.max(),mean=w.mean(),zero_cells=(n==0).sum(),ess_segments=ess(w),
                segment_ess_fraction=ess(w)/w.size,ess_record_totals=ess(w.sum(1)),record_ess_fraction=ess(w.sum(1))/N))
        # Independent loop using the six possible contiguous windows and per-recording counts.
        for j in range(6):
            for k in range(8):
                possible=[st for st in range(6) if not st<=k<st+3]
                assert nv[j,k]==sum(nr[j,st] for st in possible)
                take=(y[:,None]==j)&(slots==k)
                if take.any() and np.all(nr[j]>0):
                    residual=abs(ws["record"][take].mean()-ws["segment"][take].mean())
                    max_residual=max(max_residual,residual)
        assert np.array_equal(ws["record"],np.repeat(ws["record"][:,:1],5,axis=1))
        np.savez_compressed(out/f"{m}.npz",idx=ids,slots=slots,start=start,y=y,**ws)
    assert max_residual<1e-12
    pd.DataFrame(cells).to_csv(out/"cell_counts.csv",index=False);pd.DataFrame(summaries).to_csv(out/"summary.csv",index=False)
    dump(out/"audit.json",dict(ref_visibility=qvis.tolist(),no_clipping=True,no_smoothing=True,conditional_average_max_error=max_residual,reads=sorted(opened),deny=blocked))
if __name__=="__main__":
    if sys.argv[1]=="lock":prelock()
    else:weights()

