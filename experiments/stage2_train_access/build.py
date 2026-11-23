"""Trusted data construction only. Use the verified local per-bin MP3 embeddings."""
import hashlib,json,sys,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent
P=next(p for p in R.parents if (p/"protocol_lock.json").exists())
OLD=P/"cremad_missing_shift_20261121_r1"
O=OLD/"official_mp3"
F=O/"features"
sys.path.insert(0,str(OLD))
from experiment_v2 import sample_starts,SEEDS,LABELS

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def quarter(frame,rng):
    # Largest remainders across actor x class strata; each cell differs from n/4 by <1.
    groups=list(frame.groupby(["actor","y"]).indices.values())
    quotas=np.array([len(ids)/4 for ids in groups])
    target=np.floor(quotas).astype(int)
    order=np.lexsort((rng.random(len(groups)),-(quotas-target)))
    target[order[:round(len(frame)/4)-target.sum()]]+=1
    grant=np.zeros(len(frame),bool)
    for ids,n in zip(groups,target):
        grant[rng.permutation(ids)[:n]]=True
    return grant

def build():
    start=time.perf_counter()
    data=R/"data"
    data.mkdir()
    src=json.loads((F/"SUCCESS.json").read_text())
    for name in ["audio.npy","visual.npy","manifest.csv","energy.npy"]:
        assert sha(F/name)==src["hashes"][name]
    f=pd.read_csv(F/"manifest.csv")
    assert f.idx.tolist()==list(range(len(f))) and f.groupby("actor").split.nunique().max()==1
    a=np.load(F/"audio.npy",mmap_mode="r")
    v=np.load(F/"visual.npy",mmap_mode="r")
    audit=R/"construction"
    audit.mkdir()
    config=dict(seeds=SEEDS,labels=LABELS,initial_seed=731035,access_seed=731036,epochs=24,batch=256,
        lr=[0.0003,0.001,0.003],wd=.001,budget=[0,.25,1],cap=[2,4,8],eta=[.01,.05,.1],
        scaler="all methods: fixed five available bins only, training clips only",
        validation="all ratios: one fixed legal mask per validation clip; condition-specific class x family importance weights; maximize worst projected Macro-F1",
        extra="Bernoulli budget per inaccessible clip; if active remove exactly one uniformly chosen available bin",
        matched="full access counterpart with same per-clip epoch extra deletion count",
        test="locked previous MP3 test starts; plus six uniform starts on every clip, average six per-start scores",
        bootstrap=10000,bootstrap_seed=424242,tolerance_pp=2,
        decision="stable gain: all seeds positive and speaker-paired 95% lower bound >0; stable material access deficit: 100%-restricted lower bound >2pp plus positive all seeds; advance mechanism research only if simple controls also leave material deficits")
    save(R/"protocol.json",config)
    logs=[]
    for s,part in f.groupby("split",sort=False):
        frame=part.reset_index(drop=True).copy()
        ids=frame.idx.to_numpy()
        if s=="test":
            # Evaluation-only artifact, never passed to trainer.
            np.savez(data/"test_eval.npz",a=a[ids],v=v[ids],idx=ids)
            frame[["idx","clip","actor","bin_samples"]].to_csv(audit/"test.csv",index=False)
            continue
        y=np.array([LABELS.index(k.split("_")[2]) for k in frame["clip"]],dtype="int64")
        frame["y"]=y
        startbin=sample_starts(y,np.random.default_rng(731035+int(s=="val")),"keep")
        gap=(np.arange(8)>=startbin[:,None])&(np.arange(8)<startbin[:,None]+3)
        q=quarter(frame,np.random.default_rng(731036+int(s=="val")))
        for pct in [0,25,100]:
            folder=data/str(pct)
            folder.mkdir(exist_ok=True)
            access={0:np.zeros(len(y),bool),25:q,100:np.ones(len(y),bool)}[pct]
            visible=~gap|access[:,None]
            safe=np.where(visible[:,:,None],a[ids],np.float32(0))
            assert (safe[~visible]==0).all() and np.array_equal(safe[visible],a[ids][visible])
            np.savez(folder/(s+".npz"),a=safe,v=v[ids],idx=ids,y=y,start=startbin,access=access)
            logs.append(frame[["idx","actor","y","split","bin_samples"]].assign(pct=pct,access=access.astype(int),start=startbin))
    perms=pd.concat(logs)
    perms.to_csv(audit/"permissions.csv",index=False)
    perms.groupby(["split","pct","actor","y","access","start"]).size().rename("n").to_csv(audit/"composition.csv")
    masks=None
    for seed in SEEDS:
        old=O/"runs_v2"/f"seed_{seed}"
        costs=json.loads((old/"SUCCESS.json").read_text())
        for name in ["predictions.csv.gz","test_masks.csv.gz","Random.pt","Video.pt","AudioRandom.pt","scaler.npz"]:
            assert sha(old/name)==costs["sha256"][name]
        m=pd.read_csv(old/"test_masks.csv.gz")
        if masks is not None:
            pd.testing.assert_frame_equal(masks,m)
        masks=m
        pred=pd.read_csv(old/"predictions.csv.gz")
        assert {"Video","AudioRandom","Random"}<=set(pred.method)
    t=f[f.split=="test"]
    stress=[]
    for (c,d),g in masks.groupby(["condition","draw"]):
        g=g.set_index("idx").loc[t.idx]
        assert np.array_equal(g.start_bin.to_numpy()*t.bin_samples.to_numpy(),g.start_sample)
        stress.append((c,d,g.start_bin.to_numpy()))
    for d in range(6):
        stress.append(("six",d,np.full(len(t),d)))
    np.savez(audit/"test_masks.npz",idx=t.idx,**{f"{c}_{d}":x for c,d,x in stress})
    excluded=json.loads((OLD/"features/excluded.json").read_text())
    raw=Path("E:/dataset/CREMA-D")
    assert set(excluded)=={p.stem for p in (raw/"AudioWAV").glob("*.wav")}-set(f["clip"])
    ff=Path(sys.executable).parent/"Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"
    def decode(path):
        z=subprocess.run([str(ff),"-v","error","-i",str(path),"-vn","-ac","1","-ar","16000","-f","f32le","pipe:1"],capture_output=True,check=True)
        return np.frombuffer(z.stdout,"<f4")
    excluded_rows=[]
    for k in excluded:
        paths=[Path("E:/dataset/av_phase1_features")/d/(k+".mp3") for d in ["rater_mp3","source_mp3_audit"]]
        mp=next((p for p in paths if p.exists()),None)
        verified=mp is not None and sha(mp) in (raw/"AudioMP3"/(k+".mp3")).read_text()
        excluded_rows.append(dict(clip=k,wav=(raw/"AudioWAV"/(k+".wav")).exists(),flv=(raw/"VideoFlash"/(k+".flv")).exists(),
            local_mp3=str(mp or ""),hash_verified=verified,mp3_peak=float(abs(decode(mp)).max()) if verified else None,
            paired_cache=False,action="exclude as in stage 1"))
    pd.DataFrame(excluded_rows).to_csv(audit/"excluded33.csv",index=False)
    def activity(row):
        w=decode(row.wav)
        b=int(row.bin_samples)
        assert len(w)==row.n
        parts=w[:8*b].reshape(8,b)
        # Count samples in active local 20-ms frames; last short frame counted proportionally.
        counts=np.minimum(320,b-np.arange(0,b,320))
        power=np.add.reduceat(parts.astype("d")**2,np.arange(0,b,320),axis=1)/counts
        return ((power>=1e-4)*counts).sum(1)/16000
    tr=f[f.split=="train"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        active=np.stack(list(pool.map(activity,tr.itertuples(index=False))))
    np.savez(audit/"activity_eval_only.npz",idx=tr.idx,seconds=active)
    save(audit/"verified.json",dict(seconds=time.perf_counter()-start,source=str(O),cache_hashes=src["hashes"],
        old_report_sha=sha(next((OLD/"report_zh").glob("*.html"))),size=len(f),excluded=len(excluded_rows),
        arrays={str(p.relative_to(R)):sha(p) for p in data.rglob("*.npz")}))

if __name__=="__main__":
    build()
