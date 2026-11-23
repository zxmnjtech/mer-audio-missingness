"""One fixed split. A call fits all heads before constructing any test condition."""
import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

if os.name == "nt":
    dll_handle = os.add_dll_directory(str(Path(sys.executable).parent/"Library/bin"))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
FEAT = ROOT/"features"
LABELS = ["ANG","DIS","FEA","HAP","NEU","SAD"]
CONDITIONS = ["keep","unlink","reverse"]
FUSIONS = ["ERM","Random","GroupDRO"]
METHODS = FUSIONS + ["Mask","Video","AudioRandom"]
SLOTS = 8
DRAWS = 8
VAL_DRAWS = 3
DRO_ETAS = [0.01,0.1]
SEEDS = json.loads((ROOT.parent/"protocol_lock.json").read_text())["budget"]["training_seeds"]
ARGS = json.loads((ROOT.parent/"protocol_lock.json").read_text())["budget"]["experts"]
SPEC = dict(classes=LABELS,preferred_early=LABELS[:3],conditional_strength=0.8,global_early="floor(N/2)",
            segments=8,missing_consecutive=3,test_draws=DRAWS,val_draws=VAL_DRAWS,test_rng=97123,val_rng=18123,
            train_seeds=SEEDS,head="flatten 8 independent standardized audio slots + full video; Linear-64-ReLU-Linear-6",
            epochs=ARGS["max_epochs"],batch=ARGS["batch"],lr=ARGS["learning_rate"],wd=ARGS["weight_decay"],dro_etas=DRO_ETAS,
            selection="maximize worst validation Macro-F1 of 3 mean-draw conditions; earliest epoch then first eta on ties; mask uses keep",
            primary="ERM keep minus reverse Macro-F1",secondary="UAR, unlink, method + modality comparisons",
            stability="all 3 seed differences positive and paired actor percentile 95% CI above zero",
            practical_tolerance_pp=2,scope="illustrative tolerance: upper 95% limit of keep-change drop <=2pp on BOTH metrics, both changes",
            bootstrap_seed=424242,bootstrap_reps=10000,methods=METHODS)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")


def labels(frame):
    return np.array([LABELS.index(k.split("_")[2]) for k in frame.clip_id],dtype=np.int64)


def sample_starts(y, rng, condition):
    """Jointly balance the family marginal; jitter frequencies identical for all conditions."""
    n = len(y)
    ordering = rng.random(n)
    jitter = rng.random(n)
    early = np.zeros(n,dtype=bool)
    if condition == "random":
        early[np.argsort(ordering)[:n//2]] = True  # never index the labels
    else:
        target = {"keep":np.r_[[.9]*3,[.1]*3], "reverse":np.r_[[.1]*3,[.9]*3],
                  "unlink":np.full(6,.5)}[condition]
        counts = np.bincount(y,minlength=6)
        quota = counts*(target + (n//2-np.dot(counts,target))/n)
        assert (quota>=0).all() and (quota<=counts).all()
        number = np.floor(quota).astype(int)
        remainder = n//2-number.sum()
        number[np.argsort(-(quota-number),kind="stable")[:remainder]] += 1
        for c in range(6):
            ids = np.flatnonzero(y==c)
            early[ids[np.argsort(ordering[ids])[:number[c]]]] = True
    starts = np.empty(n,dtype=np.int64)
    for flag in [False,True]:
        ids = np.flatnonzero(early==flag)
        ranks = ids[np.argsort(jitter[ids])]
        offsets = np.arange(len(ids))%3
        starts[ranks] = offsets if flag else 5-offsets
    assert early.sum() == n//2
    return starts


def bank(y, seed, count):
    starts = {(c,d):sample_starts(y,np.random.default_rng(seed+d),c) for c in CONDITIONS for d in range(count)}
    for d in range(count):
        hist = [np.bincount(starts[c,d],minlength=6) for c in CONDITIONS]
        assert np.array_equal(hist[0],hist[1]) and np.array_equal(hist[1],hist[2])
    return starts


def save_masks(path,frame,bank_items):
    arrays = []
    for (cond,d),starts in bank_items.items():
        b = frame.bin_samples.to_numpy()
        arrays.append(pd.DataFrame(dict(idx=frame.idx,condition=cond,draw=d,start_bin=starts,
                                        start_sample=b*starts,end_sample=b*(starts+3))))
    pd.concat(arrays,ignore_index=True).to_csv(path,index=False,compression="gzip")


def device(a):
    return torch.as_tensor(a,device="cuda")


def inputs(parts, start, view):
    a,v = parts
    slots = torch.arange(SLOTS,device=a.device)
    gap = (slots>=start[:,None]) & (slots<start[:,None]+3)
    if view=="mask":
        return torch.cat([gap.float(),gap.float().mean(1,keepdim=True),start[:,None].float()/8],dim=1)
    if view=="video_head":
        return v
    heard = a.masked_fill(gap[:,:,None],0).flatten(1)
    if view=="audio_head":
        return heard
    if view=="video_only":
        heard = torch.zeros_like(heard)
    if view=="remaining_audio":
        v = torch.zeros_like(v)
    return torch.cat([heard,v],dim=1)


def native(method):
    return {"Mask":"mask","Video":"video_head","AudioRandom":"audio_head"}.get(method,"av")


def score(y,pred):
    cm = np.bincount(6*y+pred,minlength=36).reshape(6,6)
    return (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()


@torch.no_grad()
def infer(model, parts, starts, view):
    pred = []
    for i in range(0,len(starts),512):
        x = inputs([p[i:i+512] for p in parts],device(starts[i:i+512]),view)
        pred.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(pred)


def fit(method, seed, train, yt, val, yv, train_masks, val_masks, dest):
    view = native(method)
    dim = inputs([p[:1] for p in train],device([0]),view).shape[1]
    best = -1
    records = []
    choices = DRO_ETAS if method=="GroupDRO" else [0.]
    for eta in choices:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,6)).cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=SPEC["lr"],weight_decay=SPEC["wd"])
        log_q = torch.zeros(12,device="cuda")
        gen = np.random.default_rng(seed+111)
        target = device(yt)
        for epoch in range(SPEC["epochs"]):
            regime = "random" if method in ("Random","AudioRandom") else "keep"
            starts = device(train_masks[regime,epoch])
            group = target*2+(starts>=3).long()
            assert torch.all(group.bincount(minlength=12)>0)
            for ids in np.array_split(gen.permutation(len(yt)),math.ceil(len(yt)/SPEC["batch"])):
                idx = device(ids)
                x = inputs([p[idx] for p in train],starts[idx],view)
                losses = F.cross_entropy(model(x),target[idx],reduction="none")
                if method=="GroupDRO":
                    g = group[idx]
                    counts = g.bincount(minlength=12)
                    means = torch.zeros(12,device="cuda").scatter_add(0,g,losses)/counts.clamp_min(1)
                    log_q += eta*means.detach()
                    log_q -= log_q.max()
                    weights = torch.softmax(log_q.masked_fill(counts==0,-torch.inf),dim=0)
                    loss = weights.dot(means)
                else:
                    loss = losses.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            conditions = ["keep"] if method in ["Mask","Video"] else CONDITIONS
            scores = []
            for c in conditions:
                values = [score(yv,infer(model,val,val_masks[c,d],view)) for d in range(1 if method=="Video" else VAL_DRAWS)]
                scores.append(np.mean(values))
            metric = min(scores)
            records.append(dict(method=method,epoch=epoch+1,eta=eta,criterion=metric,by_condition=dict(zip(conditions,scores))))
            if metric>best:
                best = metric
                chosen = dict(epoch=epoch+1,eta=eta,criterion=best,params=sum(p.numel() for p in model.parameters()))
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            model.train()
    model.load_state_dict(state)
    torch.save(state,dest/(method+".pt"))
    save_json(dest/(method+"_validation.json"),dict(chosen=chosen,epochs=records))
    return model.eval()


def main(seed):
    assert seed in SEEDS and (FEAT/"SUCCESS.json").exists()
    timer = time.perf_counter()
    dest = ROOT/"runs_v2"/f"seed_{seed}"
    dest.mkdir(parents=True)
    lock = ROOT/"config.json"
    if lock.exists():
        assert json.loads(lock.read_text())==SPEC
    else:
        save_json(lock,SPEC)
    torch.set_num_threads(2)
    frame = pd.read_csv(FEAT/"manifest.csv").rename(columns={"clip":"clip_id"})
    a = np.load(FEAT/"audio.npy",mmap_mode="r")
    v = np.load(FEAT/"visual.npy",mmap_mode="r")
    frames = {s:frame[frame.split==s].reset_index(drop=True) for s in ["train","val","test"]}
    actors = [set(f.actor) for f in frames.values()]
    assert sum(map(len,actors))==len(set.union(*actors)) and frame.idx.is_unique
    tr = frames["train"].idx.to_numpy()
    am,ast = a[tr].mean(axis=(0,1),dtype="d").astype("f"),a[tr].std(axis=(0,1),dtype="d").astype("f").clip(1e-5)
    vm,vst = v[tr].mean(0,dtype="d").astype("f"),v[tr].std(0,dtype="d").astype("f").clip(1e-5)
    np.savez(dest/"scaler.npz",audio_mean=am,audio_std=ast,video_mean=vm,video_std=vst,fit_ids=tr)
    def features(split):
        idx = frames[split].idx.to_numpy()
        return device((a[idx]-am)/ast),device((v[idx]-vm)/vst)
    train,val = features("train"),features("val")
    yt,yv = labels(frames["train"]),labels(frames["val"])
    tm = {(c,e):sample_starts(yt,np.random.default_rng(seed+e*217),c)
          for c in ["keep","random"] for e in range(SPEC["epochs"])}
    vmasks = bank(yv,SPEC["val_rng"],VAL_DRAWS)
    save_masks(dest/"train_masks.csv.gz",frames["train"],tm)
    save_masks(dest/"val_masks.csv.gz",frames["val"],vmasks)
    models = {m:fit(m,seed,train,yt,val,yv,tm,vmasks,dest) for m in METHODS}
    assert len({sum(p.numel() for p in models[m].parameters()) for m in FUSIONS})==1
    # Only after all checkpoints are written: apply prespecified stress-test generator and score later.
    testframe = frames["test"]
    test = features("test")
    test_masks = bank(labels(testframe),SPEC["test_rng"],DRAWS)
    save_masks(dest/"test_masks.csv.gz",testframe,test_masks)
    clean = np.full(len(testframe),-8)
    rows = []
    def record(m,view,c,d,starts):
        preds = infer(models[m],test,starts,view)
        rows.append(pd.DataFrame(dict(seed=seed,idx=testframe.idx,method=m,view=view,condition=c,draw=d,pred=preds)))
    for m in METHODS:
        if m!="Mask":
            record(m,native(m),"clean",-1,clean)
        if m in FUSIONS:
            record(m,"video_only","clean",-1,clean)
            record(m,"remaining_audio","clean",-1,clean)
        if m=="Video":
            continue
        for (c,d),starts in test_masks.items():
            record(m,native(m),c,d,starts)
            if m in FUSIONS:
                record(m,"remaining_audio",c,d,starts)
    predictions = pd.concat(rows,ignore_index=True)
    assert not predictions.duplicated(["idx","method","view","condition","draw"]).any()
    predictions.to_csv(dest/"predictions.csv.gz",index=False,compression="gzip")
    cost = dict(seed=seed,seconds=time.perf_counter()-timer,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,script_sha256=digest(Path(__file__)),
                config_sha256=digest(lock),features_success_sha256=digest(FEAT/"SUCCESS.json"),
                predictions=len(predictions),unique_test=len(testframe),command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]))
    cost["sha256"] = {p.name:digest(p) for p in dest.iterdir() if p.is_file()}
    save_json(dest/"SUCCESS.json",cost)
    print("finished",seed,cost["seconds"],cost["predictions"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",required=True,type=int)
    main(parser.parse_args().seed)
