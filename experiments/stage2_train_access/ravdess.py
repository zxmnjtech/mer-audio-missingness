"""Locked independent replication on six common RAVDESS speech emotions."""
import json,sys,subprocess,shutil,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import build
from build import sample_starts,quarter,save,sha
import prepare
from experiment_v2 import bank

BASE=Path(__file__).resolve().parent
R=BASE/"ravdess_locked"
MAP={"01":"NEU","03":"HAP","04":"SAD","05":"ANG","06":"FEA","07":"DIS"}
CFG=json.loads((BASE/"protocol.json").read_text())
def lock():
    R.mkdir()
    shutil.copy2(BASE/"train.py",R/"train.py")
    shutil.copy2(BASE/"evaluate_rav.py",R/"evaluate.py")
    shutil.copy2(BASE/"protocol.json",R/"protocol.json")
    sources=[R/"train.py",R/"evaluate.py",R/"protocol.json",BASE/"ravdess.py",BASE/"summarize_both.py",BASE/"build.py",prepare.ROOT/"prepare.py"]
    save(R/"replication_lock.json",dict(created_before_RAVDESS_fitting_and_scoring=True,classes=MAP,task="speech (01) six emotions shared with CREMA-D; exclude calm and surprise",
        splits="historical temporal train/val and historical held-out test; speaker independent; no retraining on CREMA-D",
        primary="MacroF1 on reverse, B100 minus B0; replication if all seed drops positive and paired 95% lower bound >2 percentage points",
        secondary="B vs tuned video, dose-matched full access, B25, C and D, balanced six starts; same selection rules and 2pp tolerance",
        media="published audio-only WAV, ffmpeg mono 16k; local WavLM eight disjoint bins; 1536d historical CLIP global visual",
        hashes={str(p):sha(p) for p in sources}))

def construct():
    start=time.perf_counter()
    data=R/"data"; data.mkdir()
    audit=R/"construction"; audit.mkdir()
    base=Path("E:/dataset/av_phase1_features")
    expected=json.loads((base/"ravdess_temporal_v1/config.json").read_text())["signature"]
    files=[]
    for split,d in [("train","ravdess_temporal_v1/train"),("val","ravdess_temporal_v1/val"),("test","ravdess_test_v1/test")]:
        for p in sorted((base/d).glob("*.npz")):
            speech,emotion,_,_,_,actor=p.stem.split("-")
            if speech=="01" and emotion in MAP:
                files.append((split,actor,emotion,p))
    exe=Path(sys.executable).parent/"Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"
    def decode(args):
        split,actor,emotion,p=args
        raw=Path("E:/dataset/RAVDESS")/("test" if split=="test" else "development")/("Actor_"+actor)
        wav=raw/("03-"+p.stem+".wav")
        vo=raw/("02-"+p.stem+".mp4")
        with np.load(p) as z:
            meta=json.loads(z["metadata"].item())
            assert z["signature"].item()==expected and meta["actor_id"]==actor and meta["split"]==split
            assert z["sample_id"].item()==p.stem==meta["sample_id"]
            v=z["video_global"]
        assert sha(wav)==meta["media_sha256"]["audio"] and sha(vo)==meta["media_sha256"]["video"]
        proc=subprocess.run([str(exe),"-v","error","-i",str(wav),"-vn","-ac","1","-ar","16000","-f","f32le","pipe:1"],check=True,capture_output=True)
        w=np.frombuffer(proc.stdout,"<f4")
        b=len(w)//8
        frames=np.arange(0,b,320); counts=np.minimum(320,b-frames)
        power=np.add.reduceat(w[:8*b].reshape(8,b).astype("d")**2,frames,axis=1)/counts
        active=((power>=1e-4)*counts).sum(1)/16000
        return dict(clip=p.stem,actor=int(actor),split=split,y=CFG["labels"].index(MAP[emotion]),bin_samples=b,
                    wav=str(wav),video=str(p),wav_sha256=meta["media_sha256"]["audio"],video_sha256=sha(p)),w,v,active
    with ThreadPoolExecutor(max_workers=6) as pool:
        rec=list(pool.map(decode,files))
    f=pd.DataFrame([r[0] for r in rec]);f["idx"]=np.arange(len(f))
    assert f.groupby("actor").split.nunique().max()==1 and f["clip"].is_unique and f.actor.nunique()==24
    f.to_csv(audit/"manifest.csv",index=False)
    v=np.stack([r[2] for r in rec]); assert v.shape==(len(f),1536) and np.isfinite(v).all()
    a=np.empty((len(f),8,769),"f")
    model,info=prepare.WavLMModel.from_pretrained(str(prepare.MODEL),local_files_only=True,output_loading_info=True)
    assert not any(info.values())
    model.eval().requires_grad_(False).cuda()
    for bucket,group in f.groupby((f.bin_samples+1599)//1600):
        idx=group.idx.to_numpy()
        for i in range(0,len(idx),12):
            ids=idx[i:i+12]
            a[ids]=prepare.encode(model,[rec[j][1] for j in ids],int(bucket)*1600)
    perms=[]
    for split,frame in f.groupby("split",sort=False):
        ids=frame.idx.to_numpy()
        y=frame.y.to_numpy(dtype="int64")
        if split=="test":
            frame.to_csv(audit/"test.csv",index=False)
            np.savez(data/"test_eval.npz",idx=ids,a=a[ids],v=v[ids])
            masks=bank(y,97123,8)
            masks.update({("six",k):np.full(len(y),k) for k in range(6)})
            np.savez(audit/"test_masks.npz",idx=ids,**{f"{c}_{d}":x for (c,d),x in masks.items()})
            continue
        if split=="train":
            np.savez(audit/"activity_eval_only.npz",idx=ids,seconds=np.stack([rec[i][3] for i in ids]))
        starts=sample_starts(y,np.random.default_rng(731035+int(split=="val")),"keep")
        initial=(np.arange(8)>=starts[:,None])&(np.arange(8)<starts[:,None]+3)
        q=quarter(frame.reset_index(drop=True),np.random.default_rng(731036+int(split=="val")))
        for p in [0,25,100]:
            folder=data/str(p);folder.mkdir(exist_ok=True)
            acc={0:np.zeros(len(y),bool),25:q,100:np.ones(len(y),bool)}[p]
            safe=np.where((initial&~acc[:,None])[:,:,None],0,a[ids])
            assert not np.any(safe[initial&~acc[:,None]])
            np.savez(folder/(split+".npz"),idx=ids,a=safe,v=v[ids],start=starts,access=acc,y=y)
            if p==25 and split=="train":
                np.save(folder/"train_grants.npy",acc)
            perms.append(frame[["idx","actor","split","y","bin_samples"]].assign(pct=p,access=acc.astype(int),start=starts))
    pd.concat(perms).to_csv(audit/"permissions.csv",index=False)
    save(audit/"verified.json",dict(seconds=time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
         n=len(f),actors=f.groupby("split").actor.nunique().to_dict(),clips=f.split.value_counts().to_dict()))

def run():
    def call(script,*args):
        cmd=[sys.executable,"-B",str(script),*map(str,args)]
        start=time.perf_counter();proc=subprocess.run(cmd,capture_output=True,text=True,errors="replace")
        with (R/"commands.jsonl").open("a") as file:
            file.write(json.dumps(dict(command=cmd,seconds=time.perf_counter()-start,code=proc.returncode,stderr=proc.stderr))+"\n")
        if proc.returncode: raise RuntimeError(proc.stderr)
    queue=[]
    for s in CFG["seeds"]:
        call(R/"train.py",s,0,"shared");queue.append((s,"shared",0))
        for p in [0,100,25]:
            call(R/"train.py",s,p,"B");queue.append((s,"B",p))
            chosen=json.loads((R/"fits"/str(s)/f"B_{p}/choices.json").read_text())["B"]
            if p<100 and chosen["param"]>0:
                call(R/"train.py",s,p,"matched",chosen["param"]);queue.append((s,"matched",p))
                left=R/"fits"/str(s)
                with np.load(left/f"matched_{p}/masks.npz") as m,np.load(left/f"B_{p}/masks.npz") as b:
                    count=np.array([int(k).bit_count() for k in range(256)])
                    assert np.array_equal(count[m["final"]],count[b["final"]])
    for s,method,p in queue:
        call(R/"evaluate.py",s,method,p)
    save(R/"training_complete.json",dict(seeds=CFG["seeds"],fits=len(queue)))
    call(BASE/"summarize_both.py",R)

if __name__=="__main__":
    if sys.argv[1]=="lock": lock()
    else:
        for p,h in json.loads((R/"replication_lock.json").read_text())["hashes"].items(): assert sha(Path(p))==h
        if sys.argv[1]=="construct": construct()
        elif sys.argv[1]=="run": run()
