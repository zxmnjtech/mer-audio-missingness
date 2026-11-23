"""Trusted data constructor. The mask sampling functions receive energy arrays and RNG only."""
import subprocess,time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import torch
from scope import *

def manifest(ds):
    return S1/"official_mp3/features/manifest.csv" if ds==SETS[0] else hist(ds)/"construction/manifest.csv"
def lock():
    meta=read(S3/"protocol.json")
    assert M==meta["assignment_seeds"] and T==meta["training_seeds"]
    files=[P/"STATUS.md",P/"protocol_lock.json",S1/"official_audio.py",S1/"prepare.py",S1/"official_mp3/features/SUCCESS.json",S1/"official_mp3/features/energy.npy",FF,
           hist(SETS[1]).parent/"ravdess.py",*list((S3/"report_zh").glob("*.html")),*list(S4.glob("*.html"))]
    files += [S3/k for k in ["protocol.json","construct.py","fit.py","lock.json","analyze.py","interpretation.json"]]
    files += [S4/k for k in ["protocol.json","lock.json","design.py","evaluate.py","score.py","result_sha256.json","source_sha256.json","source_audit.json"]]
    hashes={}
    for ds in SETS:
        src=hist(ds);g=S3/ds;h=S4/ds
        files.extend([manifest(ds),src/"data/100/train.npz",src/"data/100/val.npz",src/"data/test_eval.npz",g/"audit/split.csv",g/"audit/test_masks.npz",
             g/"audit/construction.json",g/"inputs/val.npz",h/"audit/receipt.json",h/"analysis/intervals.csv",h/"evaluation_inputs/truth_final_evaluation_only.csv",
             h/"evaluation_inputs/locked_test_masks.npz",h/"analysis/cluster_draws.npz",*list((h/"visible_test").glob("*.npy"))])
        for m in M:
            for arm in ["A","B"]: files.append(origin(ds,arm,m))
            files.append(h/f"audit/counts_{m}.npy")
            for s in T:
                files.extend([g/f"fits/{m}_{s}_A/head.pt",g/f"fits/{m}_{s}_B/head.pt",g/f"predictions/{m}_{s}/predictions.npz",h/f"scores/{m}_{s}/A.npz"])
        files.extend([h/f"scores/video_{s}.npz" for s in T])
        aud=pd.read_csv(manifest(ds),usecols=["wav","wav_sha256"])
        for row in aud.itertuples(): 
            p=Path(row.wav);assert hashfile(p)==row.wav_sha256,p
            hashes[str(p)]=row.wav_sha256
    for p in files: hashes[str(p)]=hashfile(p)
    previous=read(S4/"source_sha256.json")
    for p,v in hashes.items():
        if p in previous: assert previous[p]==v,p
    previous_results=read(S4/"result_sha256.json")
    for p in files:
        if p.is_relative_to(S4) and p.relative_to(S4).as_posix() in previous_results: assert hashes[str(p)]==previous_results[p.relative_to(S4).as_posix()]
    for ds in SETS:
        for name,v in read(S4/ds/"audit/receipt.json")["deliveries"].items():assert hashes[str(S4/ds/"visible_test"/name)]==v
        for name,v in read(S3/ds/"audit/construction.json")["pack_sha256"].items():assert hashes[str(S3/ds/"inputs"/name)]==v
    dump(R/"input_sha256.json",hashes);dump(R/"protocol.json",DESIGN)
    dump(R/"lock.json",dict(utc=now(),protocol=hashfile(R/"protocol.json"),input_inventory=hashfile(R/"input_sha256.json"),
        code={p.name:hashfile(p) for p in sorted(R.glob("*.py"))},python=sys.version,torch=torch.__version__,numpy=np.__version__,
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip(),inputs=len(hashes)))
def energy_prob(sse,b):
    windows=np.lib.stride_tricks.sliding_window_view(sse,3,axis=1).sum(2)/(3*b[:,None])
    logged=np.log(windows+EPS);sd=logged.std(1,keepdims=True)
    standardized=np.divide(logged-logged.mean(1,keepdims=True),sd,out=np.zeros_like(logged),where=sd>FLOOR)
    qs={}
    for name,beta in BETAS.items():
        t=beta*standardized;t-=t.max(1,keepdims=True);w=np.exp(t)
        qs[name]=.2/6+.8*w/w.sum(1,keepdims=True)
        assert np.allclose(qs[name].sum(1),1) and np.all(qs[name]>=.2/6)
    return qs,windows,sd.ravel()
def sample(q,u):
    return np.minimum((u[:,None]>=q.cumsum(1)).sum(1),5)
def permute(st,rng):
    order=rng.permutation(len(st));donor=np.empty_like(order);donor[order]=np.roll(order,1)
    assert np.all(donor!=np.arange(len(st))) and np.unique(donor).size==len(st)
    out=st[donor];assert np.array_equal(np.bincount(st,minlength=6),np.bincount(out,minlength=6))
    return out,donor
def build(ds):
    begin=time.perf_counter();base=R/ds;base.mkdir();inputs=base/"inputs";inputs.mkdir();audit=base/"audit";audit.mkdir()
    meta=pd.read_csv(manifest(ds),usecols=["idx","split","bin_samples","wav","wav_sha256"]).sort_values("idx")
    split=pd.read_csv(S3/ds/"audit/split.csv",usecols=["idx","actor","split","bin_samples"]).sort_values("idx")
    assert meta.idx.is_unique and np.array_equal(meta[["idx","split","bin_samples"]],split[["idx","split","bin_samples"]]) and split.groupby("actor").split.nunique().max()==1
    split.to_csv(audit/"split.csv",index=False)
    def power(row):
        assert hashfile(Path(row.wav))==row.wav_sha256
        proc=subprocess.run([str(FF),"-v","error","-i",row.wav,"-vn","-ac","1","-ar","16000","-f","f32le","pipe:1"],capture_output=True,check=True)
        wav=np.frombuffer(proc.stdout,"<f4");b=row.bin_samples
        assert len(wav)//8==b and np.isfinite(wav).all()
        return np.square(wav[:8*b].reshape(8,b).astype(float)).sum(1)
    with ThreadPoolExecutor(max_workers=6) as pool: sse=np.stack(list(pool.map(power,meta.itertuples(index=False))))
    if ds==SETS[0]: assert np.array_equal(sse,np.load(S1/"official_mp3/features/energy.npy")[meta.idx])
    qs,windows,sd=energy_prob(sse,meta.bin_samples.to_numpy())
    np.savez_compressed(audit/"signal_probabilities.npz",idx=meta.idx,sse=sse,window_mse=windows,log_energy_sd=sd,**qs)
    sanity=energy_prob(np.ones((1,8)),np.array([1]))[0]
    assert all(np.allclose(v,1/6) for v in sanity.values())
    rows=[];associations=[];group_counts=[]; test_bank={}
    for subset in ["train","val","test"]:
        take=np.flatnonzero(meta.split.to_numpy()==subset); ids=meta.idx.to_numpy()[take];assert np.all(np.diff(ids)>0)
        if subset=="test":
            test_bank["idx"]=ids
            for d in range(8):
                u=np.random.default_rng(np.random.SeedSequence([519203,d])).random(len(ids))
                for c in BETAS:test_bank[f"{c}_{d}"]=sample(qs[c][take],u)
            continue
        with np.load(hist(ds)/f"data/100/{subset}.npz") as z:
            assert np.array_equal(z["idx"],ids) and z["access"].all()
            a,v,y=z["a"],z["v"],z["y"]
        assert a.shape==(len(ids),8,769) and np.all((y>=0)&(y<6))
        np.savez(inputs/f"video_{subset}.npz",idx=ids,v=v,y=y)
        allocations=[]
        if subset=="train":
            for m in M:
                u=np.random.default_rng(np.random.SeedSequence([m,501])).random(len(ids))
                starts=sample(qs["high"][take],u)
                pst,donor=permute(starts,np.random.default_rng(np.random.SeedSequence([m,502])))
                allocations.extend([(m,"S",starts,np.arange(len(ids))),(m,"P",pst,donor)])
        else:
            u=np.random.default_rng(417302).random(len(ids));allocations=[(417302,"V",sample(qs["uniform"][take],u),np.arange(len(ids)))]
        for m,arm,st,donor in allocations:
            keep=(np.arange(8)<st[:,None])|(np.arange(8)>=st[:,None]+3)
            slots=np.where(keep)[1].reshape(-1,5).astype("i1")
            out=inputs/("signal_val.npz" if subset=="val" else f"{m}_{arm}.npz")
            np.savez(out,idx=ids,v=v,y=y,slots=slots,visible=a[keep].reshape(-1,5,769))
            energy=sse[take];total=energy.sum(1); retained=(energy*keep).sum(1)
            frac=np.divide(retained,total,out=np.full(len(total),np.nan),where=total>0)
            fr=pd.DataFrame(dict(idx=ids,y=y,actor=split.actor.to_numpy()[take],split=subset,assignment=m,arm=arm,start=st,donor_id=ids[donor],
                          bin_samples=meta.bin_samples.to_numpy()[take],retained_sse=retained,total_sse=total,retained_fraction=frac,allow_complete=0,allow_extra_mask=0))
            rows.append(fr)
            tab=np.bincount(6*y.astype(int)+st,minlength=36).reshape(6,6)
            joint=tab/len(y);prod=joint.sum(0)*joint.sum(1)[:,None];mask=joint>0
            mi=(joint[mask]*np.log2(joint[mask]/prod[mask])).sum()
            associations.append(dict(assignment=m,arm=arm,MI_bits=mi,Cramers_V=np.sqrt(np.divide((joint-prod)**2,prod,out=np.zeros_like(prod),where=prod>0).sum()/5),
                clip_mean_retained=np.nanmean(frac),pooled_retained=retained.sum()/total.sum(),zero_energy=int((total==0).sum()),**{f"start{k}":int(vv) for k,vv in enumerate(tab.sum(0))}))
            for j in range(6):group_counts.append(dict(assignment=m,arm=arm,emotion=C[j],**{f"start{k}":int(vv) for k,vv in enumerate(tab[j])}))
    np.savez_compressed(audit/"signal_test_masks.npz",**test_bank)
    assert np.array_equal(test_bank["idx"],np.load(S4/ds/"visible_test/idx.npy"))
    pd.concat(rows).to_csv(audit/"signal_assignments.csv.gz",index=False);pd.DataFrame(associations).to_csv(audit/"signal_summary.csv",index=False)
    pd.DataFrame(group_counts).to_csv(audit/"signal_cells.csv",index=False)
    dump(audit/"build.json",dict(near_flat=int((sd<=FLOOR).sum()),n=len(meta),seconds=time.perf_counter()-begin,
        hashes={p.name:hashfile(p) for p in inputs.glob("*.npz")},window_hash=hashfile(audit/"signal_probabilities.npz"),mask_hash=hashfile(audit/"signal_test_masks.npz")))
if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    else:build(sys.argv[1])

