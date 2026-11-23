"""Restricted fitting entry point. It never imports the construction or evaluation code."""
import sys,os,time,json,argparse,hashlib,subprocess
from pathlib import Path
import numpy as np
import torch
from design import rates as family_rates
from torch import nn
from torch.nn import functional as F

R=Path(__file__).resolve().parent

def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2),encoding="utf8")

def gap(starts):
    slots=np.arange(8)
    return (slots>=starts[:,None])&(slots<starts[:,None]+3)

def metric(y,p,w):
    cm=np.bincount(y*6+p,weights=w,minlength=36).reshape(6,6)
    return (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()

def masks(initial,access,epoch,seed,budget,full_match=False):
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,957]))
    # Both vectors are generated without consulting class labels or initial positions.
    starts=rng.integers(0,6,len(initial))
    add=rng.random(len(initial))<budget
    choice=rng.random((len(initial),8))
    redraw=access | full_match
    base=gap(np.where(redraw,starts,initial))
    extra=np.zeros_like(base)
    which=np.flatnonzero(~access & add)
    extra[which,np.where(base,-1,choice).argmax(1)[which]]=True
    final=base|extra
    if not full_match:
        assert (final[~access] | ~gap(initial[~access])).all()
    return final,extra,base

def validation_weights(y,start):
    # Hold label frequencies fixed. For each target condition assign its exact historical
    # family mass to the available class-family cells, without moving any original gap.
    early=start<3
    weights=[]
    for c in ["keep","unlink","reverse"]:
        rates=family_rates(y,c)
        w=np.empty(len(y))
        for k in range(6):
            for e in [True,False]:
                subset=(y==k)&(early==e)
                assert subset.any()
                w[subset]=(y==k).sum()*(rates[k] if e else 1-rates[k])/subset.sum()
        weights.append(w)
    return weights

def fit(seed,pct,mode,budget_override=None):
    ts=time.perf_counter()
    torch.set_num_threads(2)
    device=torch.device("cuda")
    torch.manual_seed(seed)
    # Initialize lazy optimizer imports before installing the data access policy.
    warm=nn.Linear(1,1)
    torch.optim.AdamW(warm.parameters())
    cfg=json.loads((R/"protocol.json").read_text())
    ds=R/"data"/str(100 if mode=="matched" else pct)
    dest=R/"fits"/str(seed)/f"{mode}_{pct}"
    dest.mkdir(parents=True)
    allowed={str((ds/(s+".npz")).resolve()).casefold() for s in ["train","val"]}
    ref=R/"fits"/str(seed)/"shared_0"/"choices.json"
    if mode!="shared":
        allowed.add(str(ref.resolve()).casefold())
    if mode=="matched":
        allowed.add(str((R/"data"/"25"/"train_grants.npy").resolve()).casefold()) if pct==25 else None
    events=[]
    def guard(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):
            return
        p=Path(os.fsdecode(args[0])).resolve()
        name=str(p).casefold()
        if name in allowed:
            events.append(["permit",str(p)])
            return
        if p.is_relative_to(dest) or p.is_relative_to(Path(sys.prefix)) or p.is_relative_to(Path(os.environ["SystemRoot"])):
            return
        events.append(["deny",str(p)])
        raise PermissionError("outside training input allowlist: "+str(p))
    sys.addaudithook(guard)
    for forbidden in [R/"data/test_eval.npz",R/"construction/activity_eval_only.npz",R.parent/"cremad_missing_shift_20261121_r1/official_mp3/features/audio.npy",
                      R/"data"/str(0 if ds.name=="100" else 100)/"train.npz"]:
        try:
            with open(forbidden,"rb"): pass
        except PermissionError:
            continue
        raise AssertionError("unexpected successful open")
    def load(s):
        with np.load(ds/(s+".npz"),allow_pickle=False) as z:
            assert set(z.files)=={"a","v","idx","y","start","access"}
            obj={k:z[k] for k in z.files}
        hidden=gap(obj["start"]) & ~obj["access"][:,None]
        assert not obj["a"][hidden].any()
        return obj
    tr,va=load("train"),load("val")
    assert not np.intersect1d(tr["idx"],va["idx"]).size
    fixed=gap(tr["start"])
    present=tr["a"][~fixed]
    def stats(x):
        return x.mean(0,dtype="d").astype("f"),x.std(0,dtype="d").astype("f").clip(1e-5)
    am,ast=stats(present)
    vm,vst=stats(tr["v"])
    np.savez(dest/"scale.npz",am=am,ast=ast,vm=vm,vst=vst)
    tensor=lambda x:torch.as_tensor(x,device=device)
    def features(b):
        a=(b["a"]-am)/ast
        a[gap(b["start"]) & ~b["access"][:,None]]=0
        return tensor(a),tensor((b["v"]-vm)/vst)
    a,v=features(tr)
    av,vv=features(va)
    def fuse(a,v,g):
        return torch.cat((a.masked_fill(tensor(g)[:,:,None],0).flatten(1),v),dim=1)
    valid=fuse(av,vv,gap(va["start"]))
    weights=validation_weights(va["y"],va["start"])
    y=tr["y"]
    yt=tensor(y)
    g=y*2+(tr["start"]>=3)
    gt=tensor(g)
    n=np.bincount(g,minlength=12)
    assert n.sum()==len(y)
    valess=[w.sum()**2/(w@w) for w in weights]
    choices={} if mode=="shared" else json.loads(ref.read_text())
    histories={}
    fits={}
    saved_masks={}
    access=tr["access"]
    if mode=="matched":
        access=np.load(R/"data/25/train_grants.npy") if pct==25 else np.zeros(len(y),bool)
    def run(method,options):
        selected=None
        curves=[]
        for lr,param in options:
            if method=="B" and pct==0 and param==0:
                candidate=dict(choices["A"],param=0,ref="shared_0/A")
                if selected is None or candidate["score"]>selected["score"]:
                    selected=candidate
                curves.append(dict(reuse="A",score=candidate["score"]))
                continue
            torch.manual_seed(seed)
            dim=vv.shape[1] if method=="E" else valid.shape[1]
            model=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,6)).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg["wd"])
            rng=np.random.default_rng(seed+111)
            q=torch.zeros(12,device=device)
            inv=np.divide(len(y),12*n,out=np.zeros(12),where=n>0)
            groupweight=np.minimum(inv,param) if method=="C" else np.ones(12)
            sw=groupweight[g]
            sw=sw/sw.mean()
            wt=tensor(sw.astype("f"))
            for ep in range(cfg["epochs"]):
                if method in ["B","M"]:
                    final,_,_=masks(tr["start"],access,ep,seed,param,method=="M")
                else:
                    final=fixed
                x=v if method=="E" else fuse(a,v,final)
                for ids in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/cfg["batch"]))):
                    ix=tensor(ids)
                    losses=F.cross_entropy(model(x[ix]),yt[ix],reduction="none")
                    if method=="D":
                        group=gt[ix]
                        cnt=group.bincount(minlength=12)
                        mean=torch.zeros_like(q).scatter_add_(0,group,losses)/cnt.clamp_min(1)
                        q+=param*mean.detach()
                        q-=q.max()
                        loss=q.masked_fill(cnt==0,-torch.inf).softmax(0).dot(mean)
                    else:
                        loss=(losses*wt[ix]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    pred=model(vv if method=="E" else valid).argmax(1).cpu().numpy()
                vals=[metric(va["y"],pred,w) for w in weights] if method!="E" else [metric(va["y"],pred,None)]
                score=float(min(vals))
                curves.append(dict(lr=lr,param=param,epoch=ep+1,validation=vals))
                if selected is None or score>selected["score"]:
                    selected=dict(lr=lr,param=param,epoch=ep+1,score=score,params=sum(p.numel() for p in model.parameters()),
                        weights=(groupweight/sw.dtype.type(np.mean(groupweight[g]))).tolist(),ess=sw.sum()**2/(sw@sw))
                    if method=="D":
                        selected["q"]=q.softmax(0).tolist()
                    state={k:t.cpu().clone() for k,t in model.state_dict().items()}
        if "ref" not in selected:
            torch.save(state,dest/(method+".pt"))
        fits[method]=selected
        histories[method]=curves
        if method in ["B","M"]:
            all_masks=[masks(tr["start"],access,ep,seed,selected["param"],method=="M") for ep in range(cfg["epochs"])]
            for j,key in enumerate(["final","extra","base"]):
                saved_masks[key]=np.packbits(np.stack([m[j] for m in all_masks]),axis=-1,bitorder="little").squeeze(-1)
            np.savez_compressed(dest/"masks.npz",idx=tr["idx"],**saved_masks)
    if mode=="shared":
        run("E",[(lr,0) for lr in cfg["lr"]])
        run("A",[(lr,0) for lr in cfg["lr"]])
    elif mode=="B":
        lr=choices["A"]["lr"]
        run("B",[(lr,p) for p in ([0] if pct==100 else cfg["budget"])])
    else:
        run("M",[(choices["A"]["lr"],budget_override)])
    dump(dest/"choices.json",fits)
    dump(dest/"validation.json",histories)
    dump(dest/"run.json",dict(seed=seed,pct=pct,mode=mode,seconds=time.perf_counter()-ts,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        reserved_MiB=torch.cuda.max_memory_reserved()/2**20,reads=events,groups=n.tolist(),val_ESS=valess,command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv])))

if __name__=="__main__":
    fit(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],float(sys.argv[4]) if len(sys.argv)>4 else None)
