"""Fit paired audio heads from authorized permanent-gap files; score label-free panels separately."""
import os
import sys
import time
import json
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from voice_model import VisibleEnergyHead

R = Path(__file__).resolve().parent
P = next(p for p in R.parents if (p/"STATUS.md").is_file() and (p/"protocol_lock.json").is_file())
S7 = P/"stage7_segment_visibility_weighting"
sys.path.insert(0,str(S7))
import settings as old
from settings import M,T,G,H,read,hashfile,now
ARMS=("prosody","sham")
VAL=G/"inputs/val.npz"

def save(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,indent=2,ensure_ascii=False)

def perms(ids):
    # The same recording gets the same permutation for all arms, starts and fits.
    # All 5! permutations, including identity, are eligible. No enforced derangement.
    return np.stack([np.random.default_rng(np.random.SeedSequence([703021,int(i)])).permutation(5) for i in ids])

def folder(m,t):
    return R/"fits"/f"{m}_{t}"

def lock():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    hist=read(S7/"config_lock.json")["selected"]
    assert hist=={"lr":.001,"epochs":12,"aux":.25}
    past=P/"cremad_adjacent_segment_order/source_hashes.json"
    hashes=read(past)
    # All data paths used here have already been fingerprinted in the previous experiment.
    paths=[VAL,S7/"split.csv",S7/"config_lock.json",H/"visible_test/idx.npy",H/"visible_test/v.npy",
           H/"analysis/cluster_draws.npz",H/"evaluation_inputs/locked_test_masks.npz",S7/"analysis/repeat_metrics.csv",S7/"analysis/intervals.csv",
           old.S1/"prepare.py",old.S1/"official_mp3/features/SUCCESS.json",S7/"settings.py",P/"STATUS.md",P/"protocol_lock.json"]
    paths += [H/f"visible_test/start{k}.npy" for k in range(6)]
    for t in T: paths += [old.vfiles(t)/"E.pt",old.vfiles(t)/"scale.npz",S7/f"predictions/video_{t}.npz"]
    for m in M:
        paths.append(old.trainpack(m))
        for t in T:
            paths.extend([old.fitdir(m,t)/n for n in ("equal.pt","audio_scale.npz","video_outputs.npz","val_equal.npz")])
            paths.append(S7/f"predictions/{m}_{t}.npz")
    sources={str(p):hashfile(p) for p in paths}
    assert all(hashes[n]==h for n,h in sources.items())
    truth=str(H/"evaluation_inputs/truth_final_evaluation_only.csv")
    sources[truth]=hashes[truth]  # check at evaluation only
    save(R/"inputs_sha256.json",sources)
    import pandas as pd
    split=pd.read_csv(S7/"split.csv")
    assert split.idx.is_unique and split.groupby("actor").split.nunique().max()==1
    roles=split.groupby("split").agg(n=("idx","size"),speakers=("actor","nunique")).to_dict("index")
    assert roles=={"train":{"n":4485,"speakers":55},"val":{"n":1468,"speakers":18},"test":{"n":1456,"speakers":18}}
    cfg=dict(dataset="CREMA-D A only; historical exploratory speaker-disjoint set", roles=roles,assignment=M,training=T,
             voice="raw per-segment log RMS e; b=tanh((e-mean(e))/1 natural log RMS unit); w=b-mean(b); c=mean(w*(h-mean(h))), h 64d frozen post-ReLU segment activation, new bias-free zero-initialized 64->6 residual. Raw stage7 equal audio logits and frozen video logits have unit weight.",
             sham="Within-recording uniform permutation of w relative to h, 5! including identity, independent of labels, features and mask. PCG64 SeedSequence([703021,opaque_idx]), fixed across epochs, conditions, and mask/train seeds. The actual original (energy-including) segment embeddings stay intact in both arms.",
             training_rule="Frozen WavLM, stage7 equal head, video head and visible-data scaler. Both residuals alone train utterance CE, 384 parameters; identical zero initialization, AdamW lr=.001 wd=.001, 12 epochs, approx 256 batch same historical shuffled order.",
             primary="reverse Macro-F1: prosody minus equal; mechanism control prosody minus sham; gate for each 9/9 >0 and paired speaker CI lower >0. Only retain candidate if both pass. Keep and versus video descriptive. No grids or additional seeds.",
             uncertainty="8 shared draws per condition; per draw per-model six-class Macro-F1; equal across draws and nine models; 10000 paired historical speaker draws conditional on fits and masks.",
             role_boundary="known historical CREMA-D outcomes informed research design; no new test outcomes before freezing; no other corpus; no extension if gate fails.",resources="RTX 4060 Ti; per-process CUDA peak allocation saved")
    save(R/"protocol.json",cfg)
    save(R/"design_lock.json",dict(utc=now(),code={p.name:hashfile(p) for p in sorted(R.glob("*.py"))},
         protocol=hashfile(R/"protocol.json"),inputs=hashfile(R/"inputs_sha256.json"),torch=torch.__version__,numpy=np.__version__,
         gpu=torch.cuda.get_device_name()))

def guarded(files,dst,denied):
    stamp=read(R/"design_lock.json")
    assert hashfile(R/"protocol.json")==stamp["protocol"] and hashfile(R/"inputs_sha256.json")==stamp["inputs"]
    assert all(hashfile(R/p)==h for p,h in stamp["code"].items())
    source=read(R/"inputs_sha256.json")
    calls=old.guard(files,dst,denied)
    for p in files:
        if str(p) in source:assert hashfile(p)==source[str(p)]
    return calls

def ready():
    torch.set_num_threads(2)
    torch.cuda.init();torch.cuda.reset_peak_memory_stats()

def model(m,t):
    net=VisibleEnergyHead().cuda().eval()
    olddir=old.fitdir(m,t)
    net.segment.load_state_dict(torch.load(olddir/"equal.pt",map_location="cpu",weights_only=True))
    with np.load(olddir/"audio_scale.npz") as z:
        net.mean.copy_(torch.from_numpy(z["mean"]));net.std.copy_(torch.from_numpy(z["std"]))
    return net

def fit(m,t):
    tic=time.perf_counter();assert m in M and t in T
    dst=folder(m,t);dst.mkdir(parents=True)
    ready();torch.optim.AdamW(torch.nn.Linear(1,1).parameters())
    olddir=old.fitdir(m,t)
    files=[old.trainpack(m),VAL,*[olddir/n for n in ("equal.pt","audio_scale.npz","video_outputs.npz","val_equal.npz")]]
    calls=guarded(files,dst,[old.S2/"data/100/train.npz",old.S1/"official_mp3/features/audio.npy",G/f"inputs/{m}_B.npz",
                             H/"evaluation_inputs/truth_final_evaluation_only.csv",H/"visible_test/start0.npy"])
    net=model(m,t);data={};qsha={};ranges={}
    with np.load(olddir/"video_outputs.npz") as vid:
        for role,p in [("train",files[0]),("val",VAL)]:
            with np.load(p) as pack:
                assert set(pack.files)=={"visible","slots","v","y","idx"}
                x=pack["visible"];ids=pack["idx"];y=pack["y"];slots=pack["slots"]
            assert x.shape==(len(ids),5,769) and np.isfinite(x).all()
            visible=np.zeros((len(ids),8),dtype=bool)
            visible[np.arange(len(ids))[:,None],slots]=True
            start=np.argmin(visible,axis=1)
            assert np.array_equal(~visible,(np.arange(8)>=start[:,None])&(np.arange(8)<start[:,None]+3))
            assert np.array_equal(vid[role+"_idx"],ids)
            if role=="train":
                raw=x.reshape(-1,769)
                assert np.array_equal(raw.mean(0,dtype=float).astype("f"),net.mean.cpu().numpy())
                assert np.array_equal(raw.std(0,dtype=float).astype("f").clip(1e-5),net.std.cpu().numpy())
            order=perms(ids)
            assert np.array_equal(np.sort(order,axis=1),np.broadcast_to(np.arange(5),order.shape))
            qsha[role]=old.digest(order)
            e=x[:,:,-1];ranges[role]=dict(median_within_clip_sd=float(np.median(np.std(e,axis=1))),flat_n=int((np.ptp(e,axis=1)<1e-5).sum()),
                                           sham_identity_n=int((order==np.arange(5)).all(1).sum()))
            with torch.no_grad():
                x=torch.from_numpy(x).cuda()
                b,c=net.describe(x);b2,s=net.describe(x,torch.from_numpy(order).cuda())
                assert torch.equal(b,b2) and torch.equal(net(x[:53]),net.describe(x[:53])[0])
                shuffle=[3,0,4,2,1]
                _,reord=net.describe(x[:53,shuffle])
                assert torch.allclose(reord,c[:53],atol=2e-5,rtol=1e-5)
                constant=x[:53].clone();constant[:,:,-1]=0.5
                assert net.describe(constant)[1].abs().max().item()==0
                assert net.weights(x[:53,:,-1]).sum(1).abs().max().item()<1e-5
                base=b+torch.from_numpy(vid[role]).cuda()
                if role=="val":
                    with np.load(olddir/"val_equal.npz") as ref:
                        assert np.array_equal(ref["idx"],ids) and np.array_equal(ref["pred"],base.argmax(1).cpu().numpy())
                data[role]=(ids,torch.from_numpy(y).long().cuda(),base,{"prosody":c,"sham":s})
    ids,y,base,feat=data["train"];vid,vy,vbase,vfeat=data["val"]
    assert not np.intersect1d(ids,vid).size
    records=[]
    for arm in ARMS:
        torch.nn.init.zeros_(net.contrast.weight)
        assert sum(p.numel() for p in net.parameters() if p.requires_grad)==384
        opt=torch.optim.AdamW(net.contrast.parameters(),lr=.001,weight_decay=.001)
        rng=np.random.default_rng(t+111);digest=hashlib.sha256()
        for _ in range(12):
            order=rng.permutation(len(y));digest.update(order.astype("<i8").tobytes())
            for batch in np.array_split(order,math.ceil(len(y)/256)):
                ix=torch.from_numpy(batch).cuda()
                loss=F.cross_entropy(base[ix]+net.contrast(feat[arm][ix]),y[ix])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            valid=vbase+net.contrast(vfeat[arm]);assert torch.isfinite(valid).all()
            pred=valid.argmax(1).cpu().numpy()
            cm=np.bincount(vy.cpu().numpy()*6+pred,minlength=36).reshape(6,6)
        records.append(dict(arm=arm,parameters=384,batches_sha256=digest.hexdigest(),validation_f1=float((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean())))
        torch.save(net.state_dict(),dst/(arm+".pt"))
    assert records[0]["batches_sha256"]==records[1]["batches_sha256"]
    save(dst/"receipt.json",dict(utc=now(),mask=m,training=t,seconds=time.perf_counter()-tic,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        reserved_MiB=torch.cuda.max_memory_reserved()/2**20,arms=records,sham_sha=qsha,energy=ranges,allowed=sorted(calls[0]),denied=calls[1],
        flat_energy_zero=True,joint_permutation_invariant=True,baseline_validation_replay=True))

if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock()
    else:
        fit(int(sys.argv[1]),int(sys.argv[2]))

