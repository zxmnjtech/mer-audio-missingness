"""Trusted constructor. Scans release annotations, rebuilds the speaker graph and exports physically separate views."""
import io
import math
import hashlib
import tarfile
import time
import subprocess
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from design import *

def manifest():
    t0=time.perf_counter()
    assert (R/"design_lock.json").is_file()
    out=R/"construction";out.mkdir()
    labels={}
    with tarfile.open(DATA/"Multimodal.tar","r:") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".json"):
                j=json.load(tar.extractfile(member));key=Path(member.name).stem
                assert key not in labels
                labels[key]=(str(j["speaker_id"]).zfill(2),j["emotion_result"])
    assert len(labels)==19250
    allrows=[]
    for s in SETS:
        media=[json.loads(line) for line in (MEDIA/f"{s}_media.jsonl").open(encoding="utf8")]
        for r in media:
            key=r["sample_id"];group,dialog,who,utt=key.split("_")
            actor,lab=labels[key]
            assert actor==who==r["actor_id"] and r["split"]==s and int(group[1:]) in SETS[s]
            assert Path(r["audio"]["member"]).stem==Path(r["video"]["member"]).stem==key
            hist=LABEL.index(lab) if lab in LABEL else -1
            if hist<0:assert lab=="surprised"
            allrows.append(dict(clip=key,group=group,conversation=group+"_"+dialog,actor=int(who),split=s,
                y=hist,release_label=lab,a_offset=r["audio"]["offset"],a_size=r["audio"]["size"],
                v_offset=r["video"]["offset"],v_size=r["video"]["size"]))
    allf=pd.DataFrame(allrows).sort_values(["split","clip"]).reset_index(drop=True)
    assert set(allf["clip"])==set(labels) and allf["clip"].is_unique
    for col in ["actor","group","conversation"]:
        assert allf.groupby(col).split.nunique().max()==1
    graph={int(s):set() for s in allf.actor.unique()}
    for group in allf.groupby("group"):
        speakers=set(map(int,group[1].actor.unique()))
        for speaker in speakers:graph[speaker]|=speakers
    components=[]
    while graph:
        nodes={next(iter(graph))}
        while True:
            new=nodes.union(*(graph[k] for k in nodes))
            if new==nodes:break
            nodes=new
        assert allf[allf.actor.isin(nodes)].split.nunique()==1
        components.append(sorted(nodes))
        for k in nodes:del graph[k]
    assert sorted(components)==sorted(sorted(map(int,x["speakers"])) for x in read(HISTORY[0])["connected_components"])
    assert set(allf[allf.actor.isin([2,13])].split)=={"test"}
    allf.assign(included=allf.y>=0).to_csv(out/"all_release_rows.csv.gz",index=False)
    f=allf[allf.y>=0].sort_values(["clip"]).reset_index(drop=True);f["idx"]=np.arange(len(f))
    f.to_csv(out/"manifest.csv",index=False)
    f[["idx","clip","group","conversation","actor","split"]].to_csv(R/"split.csv",index=False)
    mechanisms=[];checks={}
    for s,sub in f.groupby("split",sort=False):
        y=sub.y.to_numpy();ids=sub.idx.to_numpy()
        assert (np.bincount(y,minlength=6)>0).all()
        conditions=["reverse"] if s=="test" else ["keep"]
        planned=[]
        for cond in conditions:
            for k in (range(8) if s=="test" else [0]):
                seed=97123+k if s=="test" else 731035+int(s=="val")
                st=starts(y,seed,cond)
                planned.append(st)
                historical=np.array([.9]*3+[.1]*3) if cond=="keep" else np.array([.1]*3+[.9]*3)
                historical+=(len(y)//2 - np.bincount(y)@historical)/len(y)
                for c in range(6):
                    counts=np.bincount(st[y==c],minlength=6)
                    mechanisms.append(dict(split=s,condition=cond,draw=k,y=c,class_n=int(counts.sum()),old_additive=historical[c],
                        requested_early=rates(y,cond)[c],observed_early=counts[:3].sum()/counts.sum(),**{f"start{j}":int(n) for j,n in enumerate(counts)}))
        np.savez_compressed(out/f"{s}_mask.npz",idx=ids,starts=np.array(planned))
        checks[s]=dict(n=len(sub),speakers=sorted(map(int,sub.actor.unique())),conversations=int(sub.conversation.nunique()),groups=sorted(sub.group.unique()),
            dropped_surprise=int(((allf.split==s)&(allf.y<0)).sum()),class_counts=np.bincount(y,minlength=6).tolist())
    f[f.split=="test"][["idx","actor","y"]].to_csv(out/"truth_evaluation_only.csv",index=False)
    pd.DataFrame(mechanisms).to_csv(out/"mechanism_counts.csv",index=False)
    dump(out/"split_lock.json",dict(utc=now(),seconds=time.perf_counter()-t0,roles=checks,components=components,
        official_av_labels=len(labels),previous_overlap=[2,13],speaker_group_conversation_overlap=0,
        hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()}))

def waveform(blob):
    x,rate=sf.read(io.BytesIO(blob),dtype="float32",always_2d=True)
    n=len(x)//8
    assert n>0 and np.isfinite(x).all()
    parts=x[:8*n].mean(axis=1).reshape(8,n)
    if rate!=16000:
        g=math.gcd(rate,16000)
        parts=resample_poly(parts,16000//g,rate//g,axis=1)[:,:n*16000//rate]
    assert parts.shape[1]>=400
    return np.ascontiguousarray(parts,dtype="f").reshape(-1)

def extract():
    import torch
    sys.path.insert(0,str(S1))
    from prepare import encode,MODEL,WavLMModel,REV
    tic=time.perf_counter()
    torch.set_num_threads(2);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    meta=R/"construction";out=R/"trusted_features";out.mkdir(exist_ok=True)
    assert not (out/"SUCCESS.json").exists()
    f=pd.read_csv(meta/"manifest.csv")
    assert sha(meta/"manifest.csv")==read(meta/"split_lock.json")["hashes"]["manifest.csv"]
    n=len(f)
    def store(name,shape):
        p=out/(name+".npy")
        return np.lib.format.open_memmap(p,mode="r+" if p.exists() else "w+",dtype="f4",shape=shape)
    audio=store("local_audio",(n,8,769));video=store("video",(n,1536))
    log=out/"completed.jsonl"
    done=set()
    if log.exists():
        for line in log.read_text().splitlines():done.update(json.loads(line)["ids"])
    model,info=WavLMModel.from_pretrained(str(MODEL),local_files_only=True,output_loading_info=True)
    assert not any(info.values())
    model.cuda().eval().requires_grad_(False)
    sig={s:read(vdir(s)/"config.json" if s=="test" else vdir(s).parent/"config.json")["signature"] for s in SETS}
    rec=[];buckets={};verified_local=False
    def flush(group,width,logfile):
        nonlocal verified_local
        ids=[a[0] for a in group];waves=[a[1] for a in group]
        output=encode(model,waves,width)
        if not verified_local:
            old=waves[0];other=old.copy().reshape(8,-1);other[3:6]=0
            test=encode(model,[old,other.ravel()],width)
            assert np.array_equal(test[0,[0,1,2,6,7]],test[1,[0,1,2,6,7]])
            verified_local=True
        audio[ids]=output;video[ids]=np.stack([a[2] for a in group])
        audio.flush();video.flush()
        logfile.write(json.dumps(dict(ids=ids,source=[a[3] for a in group]))+"\n");logfile.flush()
        done.update(ids)
    with (DATA/"Audio.tar").open("rb") as wavtar,(DATA/"Multimodal.tar").open("rb") as vidtar,log.open("a") as lf:
        checked=set()
        for row in f.sort_values("a_offset").itertuples():
            if row.idx in done:continue
            wavtar.seek(row.a_offset);blob=wavtar.read(row.a_size)
            assert len(blob)==row.a_size
            w=waveform(blob);width=1600*((len(w)//8+1599)//1600)
            cp=vdir(row.split)/(row.clip+".npz")
            with np.load(cp,allow_pickle=False) as z:
                v=z["video_face"];cm=json.loads(z["metadata"].item())
                assert str(z["sample_id"].item())==row.clip==cm["sample_id"] and z["signature"].item()==sig[row.split]
                assert cm["split"]==row.split and int(cm["actor_id"])==row.actor
            assert v.shape==(1536,) and np.isfinite(v).all()
            h=hashlib.sha256(blob).hexdigest()
            if "media_sha256" in cm:assert h==cm["media_sha256"]["audio"]
            if "audio_source" in cm:assert cm["audio_source"]["offset"]==row.a_offset and cm["audio_source"]["size"]==row.a_size
            if row.split not in checked:
                vidtar.seek(row.v_offset);mp4=vidtar.read(row.v_size)
                if "media_sha256" in cm:assert hashlib.sha256(mp4).hexdigest()==cm["media_sha256"]["video"]
                exe=Path(sys.executable).parent/"Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"
                import tempfile
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    path=Path(tmp)/"audit.mp4";path.write_bytes(mp4)
                    subprocess.run([str(exe),"-v","error","-i",str(path),"-map","0:v:0","-frames:v","1","-f","null","-"],check=True,capture_output=True)
                checked.add(row.split)
            group=buckets.setdefault(width,[])
            group.append((row.idx,w,v,[row.idx,h,hashlib.sha256(v.tobytes()).hexdigest(),len(w)//8]))
            if len(group)>=max(1,min(12,700000//(8*width))):
                flush(group,width,lf);group.clear()
            if len(done)//1000>len(rec):
                rec.append(len(done));print("local embeddings",len(done),"/",n,round(time.perf_counter()-tic,1),flush=True)
        for width,group in buckets.items():
            if group:flush(group,width,lf)
    assert len(done)==n and np.isfinite(audio).all() and np.isfinite(video).all()
    dump(out/"SUCCESS.json",dict(utc=now(),seconds=time.perf_counter()-tic,locality_checked=verified_local,feature_rows=n,video_cache_signatures=sig,
        features={k:sha(out/(k+".npy")) for k in ["video","local_audio"]},WavLM_revision=REV,
        audio_weights_sha256=sha(MODEL/"pytorch_model.bin"),allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        reserved_MiB=torch.cuda.max_memory_reserved()/2**20,device=torch.cuda.get_device_name(),raw_video_decode_check_splits=sorted(checked),
        source_archive_hashes_from_prior_full_audit=read(DATA/"DATA_AUDIT.json")["archive_hashes"]))

def deliver():
    from numpy.lib.format import open_memmap
    d=R/"construction"
    f=pd.read_csv(d/"manifest.csv")
    bank=R/"trusted_features"
    receipt=read(bank/"SUCCESS.json")
    a,v=[np.load(bank/(k+".npy"),mmap_mode="r") for k in ["local_audio","video"]]
    for key,sha_value in receipt["features"].items():assert sha(bank/(key+".npy"))==sha_value
    paths=[]
    for s,g in f.groupby("split",sort=False):
        ids,y=g.idx.to_numpy(),g.y.to_numpy()
        with np.load(d/f"{s}_mask.npz") as z:
            assert np.array_equal(ids,z["idx"]);st=z["starts"]
        if s=="test":
            folder=R/"visible_test";folder.mkdir()
            np.save(folder/"idx.npy",ids);np.save(folder/"v.npy",v[ids]);np.save(folder/"reverse_starts.npy",st)
            for k in range(6):
                used=np.flatnonzero((st==k).any(0));slots=[j for j in range(8) if not k<=j<k+3]
                path=folder/f"start{k}.npz"
                np.savez(path,rows=used,visible=a[ids[used,None],slots]);paths.append(path)
            paths.extend(folder.glob("*.npy"));continue
        gap=(np.arange(8)>=st[0,:,None])&(np.arange(8)<st[0,:,None]+3)
        for pct in [0,100]:
            folder=R/f"data/{pct}";folder.mkdir(parents=True,exist_ok=True)
            path=folder/(s+".npz")
            assert not path.exists()
            access=np.full(len(y),s=="train" and pct==100)
            value=a[ids].copy();value[gap&~access[:,None]]=0
            assert not value[gap&~access[:,None]].any()
            np.savez(path,a=value,v=v[ids],idx=ids,y=y,start=st[0],access=access);paths.append(path)
    dump(d/"deliveries.json",dict(utc=now(),hashes={p.relative_to(R).as_posix():sha(p) for p in paths}))
if __name__=="__main__":
    {"manifest":manifest,"extract":extract,"deliver":deliver}[sys.argv[1]]()
