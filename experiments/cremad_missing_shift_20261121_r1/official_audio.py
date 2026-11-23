"""Fixed-source sensitivity. Decode the official MP3 used by the historical AV pipeline."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prepare
import numpy as np
import pandas as pd
import torch
import audit
import experiment_v2 as exp
import analyze_sources as analysis

BASE = Path(__file__).resolve().parent
ALT = BASE/"official_mp3"
FFMPEG = Path(sys.executable).parent/"Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"


def read_clip(row):
    with np.load(row.video,allow_pickle=False) as cache:
        meta=json.loads(cache["metadata"].item())
    source=Path(meta["audio_source"]["path"])
    assert source.stem==row.clip_id
    h=prepare.sha(source)
    pointer=(prepare.DATA/"AudioMP3"/source.name).read_text()
    assert "oid sha256:"+h in pointer
    proc=subprocess.run([str(FFMPEG),"-v","error","-i",str(source),"-vn","-ac","1","-ar","16000","-f","f32le","pipe:1"],
                        capture_output=True,check=True)
    wave=np.frombuffer(proc.stdout,"<f4")
    assert abs(len(wave)/16000-meta["audio_duration"])<.5/16000 and np.isfinite(wave).all()
    assert np.abs(wave).max()>1e-10
    return str(source),h,wave


def prepare_official():
    begin=time.perf_counter()
    ALT.mkdir()
    out=ALT/"features"
    out.mkdir()
    shutil.copy2(BASE/"experiment_v2.py",ALT/"experiment_v2.py")
    shutil.copy2(BASE/"config.json",ALT/"config.json")
    shutil.copy2(BASE/"features/visual.npy",out/"visual.npy")
    frame=pd.read_csv(BASE/"features/manifest.csv").rename(columns={"clip":"clip_id"})
    with ThreadPoolExecutor(max_workers=6) as pool:
        data=list(pool.map(read_clip,frame.itertuples(index=False)))
    groups=defaultdict(list)
    energy=[]
    for i,(path,h,w) in enumerate(data):
        n=len(w)//8
        frame.loc[i,["wav","wav_sha256","n","bin_samples","silent"]]=[path,h,len(w),n,0]
        groups[((n+1599)//1600)*1600].append(i)
        energy.append((w[:8*n].reshape(8,n).astype("d")**2).sum(1))
    frame.rename(columns={"clip_id":"clip"}).to_csv(out/"manifest.csv",index=False)
    np.save(out/"energy.npy",energy)
    torch.manual_seed(exp.SEEDS[0])
    model,info=prepare.WavLMModel.from_pretrained(str(prepare.MODEL),local_files_only=True,output_loading_info=True)
    assert not any(info.values()),info
    model.eval().requires_grad_(False).cuda()
    audio=np.empty((len(frame),8,769),dtype="f")
    for width,idx in sorted(groups.items()):
        for i in range(0,len(idx),12):
            ids=idx[i:i+12]
            audio[ids]=prepare.encode(model,[data[j][2] for j in ids],width)
    np.save(out/"audio.npy",audio)
    exp.save_json(out/"SUCCESS.json",dict(seconds=time.perf_counter()-begin,source="historical ffmpeg f32le; every official LFS digest checked",
                 peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                 command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),hashes={p.name:prepare.sha(p) for p in
                 [FFMPEG,Path(__file__),out/"manifest.csv",out/"energy.npy",out/"audio.npy",out/"visual.npy"]}))
    print("Official MP3 cache verified",len(frame),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","seed","summarize"])
    parser.add_argument("seed",type=int,nargs="?")
    args=parser.parse_args()
    exp.ROOT=audit.ROOT=analysis.ROOT=ALT
    exp.FEAT=audit.FEAT=analysis.FEAT=ALT/"features"
    if args.stage=="prepare":
        prepare_official()
    elif args.stage=="seed":
        exp.main(args.seed)
        audit.audit(args.seed)
    else:
        analysis.main()
