"""Trusted constructor. File assignment is finalized before content diagnostics are computed."""
import sys,time,subprocess,shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from common import *

def independent(y,margins,rng):
    # A random cyclic ordering realizes exact column totals and floor/ceil(n_class/6) cells.
    hi=np.flatnonzero(margins>len(y)//6)
    lo=np.flatnonzero(margins==len(y)//6)
    cycle=np.r_[rng.permutation(hi),rng.permutation(lo)]
    stream=np.resize(cycle,len(y))
    starts=np.empty(len(y),dtype="int64")
    off=0
    for cls in rng.permutation(6):
        ids=rng.permutation(np.flatnonzero(y==cls))
        starts[ids]=stream[off:off+len(ids)]
        off+=len(ids)
    assert np.array_equal(np.bincount(starts,minlength=6),margins)
    assert np.ptp(np.bincount(6*y+starts,minlength=36).reshape(6,6),axis=1).max()<=1
    return starts

def association(y,st):
    tab=np.bincount(6*y+st,minlength=36).reshape(6,6)
    joint=tab/len(y)
    prod=joint.sum(1)[:,None]*joint.sum(0)
    ok=joint>0
    mi=np.sum(joint[ok]*np.log2(joint[ok]/prod[ok]))
    v=np.sqrt(np.sum((joint-prod)**2/prod)/5)
    return tab,mi,v

def construct(ds):
    begin=time.perf_counter()
    sys.path.insert(0,str(S1))
    from experiment_v2 import sample_starts
    source=old(ds); dest=R/ds
    dest.mkdir()
    (dest/"inputs").mkdir()
    (dest/"audit").mkdir()
    permissions=pd.read_csv(source/"construction/permissions.csv")
    permissions=permissions[permissions.pct==0]
    splitfile=source/"construction"/("sample_split.csv" if ds=="CREMA-D" else "manifest.csv")
    manifest=pd.read_csv(splitfile)
    assert manifest.groupby("actor").split.nunique().max()==1 and manifest.idx.is_unique
    manifest[["idx","clip","actor","split","bin_samples"]].to_csv(dest/"audit/split.csv",index=False)
    all_assign=[]; matrices=[]; associations=[]; provenance={}
    for split in ["train","val"]:
        f=permissions[permissions.split==split].reset_index(drop=True)
        meta=manifest.set_index("idx").loc[f.idx]
        assert np.array_equal(meta.actor,f.actor) and (meta.split==split).all()
        with np.load(source/f"data/100/{split}.npz") as full:
            assert full["access"].all() and np.array_equal(f.idx,full["idx"]) and np.array_equal(f.y,full["y"])
            a,v,y,ids=[full[k] for k in ["a","v","y","idx"]]
        assert a.shape==(len(f),8,769) and v.shape==(len(f),1536)
        if ds=="CREMA-D":
            o=S1/"official_mp3/features"
            assert np.array_equal(a,np.load(o/"audio.npy",mmap_mode="r")[ids])
            assert np.array_equal(v,np.load(o/"visual.npy",mmap_mode="r")[ids])
        assignments=[]
        if split=="val":
            hist=np.bincount(np.arange(len(y))%6,minlength=6)
            assignments.append((417301,"V",independent(y,hist,np.random.default_rng(417301))))
        else:
            for m in MASKS:
                st=sample_starts(y,np.random.default_rng(m),"keep")
                if m==731035: assert np.array_equal(st,f.start)
                alt=independent(y,np.bincount(st,minlength=6),np.random.default_rng(np.random.SeedSequence([m,33])))
                assignments.extend([(m,"A",st),(m,"B",alt)])
        for m,arm,st in assignments:
            g=gap(st)
            assert (g.sum(1)==3).all()
            slots=np.where(~g)[1].reshape(-1,5)
            x=a[~g].reshape(-1,5,769)
            pack=dest/"inputs"/("val.npz" if split=="val" else f"{m}_{arm}.npz")
            np.savez(pack,visible=x,slots=slots.astype("int8"),v=v,y=y,idx=ids)
            provenance[pack.name]=sha(pack)
            tab,mi,cramer=association(y,st)
            for cls,row in zip(LABELS,tab):
                matrices.append(dict(seed=m,split=split,arm=arm,emotion=cls,**{f"start{k}":int(n) for k,n in enumerate(row)}))
            associations.append(dict(seed=m,split=split,arm=arm,MI_bits=mi,Cramers_V=cramer,
                max_abs_conditional_minus_global=float(abs(tab/tab.sum(1)[:,None]-tab.sum(0)/len(y)).max()),
                **{f"start{k}":int(n) for k,n in enumerate(tab.sum(0))}))
            all_assign.append(f[["idx","actor","y","bin_samples","split"]].assign(assignment=m,arm=arm,start=st,
                start_sample=st*f.bin_samples,end_sample=(st+3)*f.bin_samples,
                visible_bits=np.packbits(~g,axis=1,bitorder="little").ravel(),allow_complete=0,allow_extra_mask=0))
    perms=pd.concat(all_assign,ignore_index=True)
    perms.to_csv(dest/"audit/assignment.csv.gz",index=False)
    pd.DataFrame(matrices).to_csv(dest/"audit/counts.csv",index=False)
    pd.DataFrame(associations).to_csv(dest/"audit/association.csv",index=False)
    # Immutable assigned packs above. Statistics below are outside the trainer allowlist.
    tr=manifest[manifest.split=="train"]
    active=np.load(source/"construction/activity_eval_only.npz")
    assert np.array_equal(active["idx"],tr.idx)
    if ds=="CREMA-D":
        energy=np.load(S1/"official_mp3/features/energy.npy")[tr.idx]
    else:
        exe=Path(sys.executable).parent/"Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"
        def energy_one(row):
            assert sha(Path(row.wav))==row.wav_sha256
            z=subprocess.run([str(exe),"-v","error","-i",row.wav,"-vn","-ac","1","-ar","16000","-f","f32le","pipe:1"],capture_output=True,check=True)
            w=np.frombuffer(z.stdout,"<f4")
            assert len(w)//8==row.bin_samples
            return (w[:8*row.bin_samples].reshape(8,-1).astype("d")**2).sum(1)
        with ThreadPoolExecutor(max_workers=6) as pool: energy=np.stack(list(pool.map(energy_one,tr.itertuples())))
    diagnostics=[]
    for (m,arm),f in perms[perms.split=="train"].groupby(["assignment","arm"]):
        assert np.array_equal(f.idx,tr.idx)
        vis=~gap(f.start.to_numpy())
        energy_kept=(energy*vis).sum(1); energy_total=energy.sum(1)
        part=f[["idx","y","assignment","arm"]].copy()
        part["retained_energy"]=energy_kept
        part["energy_fraction"]=np.divide(energy_kept,energy_total,out=np.full(len(f),np.nan),where=energy_total>0)
        part["active_seconds"]=(active["seconds"]*vis).sum(1)
        part["audible_seconds"]=5*f.bin_samples.to_numpy()/16000
        for k in range(8): part[f"heard{k}"]=vis[:,k].astype(int)
        diagnostics.append(part)
    diag=pd.concat(diagnostics)
    diag.to_csv(dest/"audit/content_per_clip.csv.gz",index=False)
    keys=["retained_energy","energy_fraction","active_seconds","audible_seconds",*[f"heard{k}" for k in range(8)]]
    pd.concat([diag.assign(y=-1),diag]).groupby(["assignment","arm","y"])[keys].mean().to_csv(dest/"audit/content_summary.csv")
    shutil.copyfile(source/"construction/test_masks.npz",dest/"audit/test_masks.npz")
    save(dest/"audit/construction.json",dict(seconds=time.perf_counter()-begin,pack_sha256=provenance,stats_excluded_from_training=True))

if __name__=="__main__": construct(sys.argv[1])
