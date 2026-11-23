"""Isolated train/validation worker. All audio input archives contain only five visible embeddings."""
import sys,os,time,json,subprocess,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from common import *

def train(ds,m,s,arm):
    start=time.perf_counter()
    cfg=read(R/"protocol.json")
    assert m in MASKS and s in SEEDS and arm in ["A","B"]
    dst=runpath(ds,m,s,arm);dst.mkdir(parents=True)
    base=R/ds/"inputs"
    trainfile=base/f"{m}_{arm}.npz"; valfile=base/"val.npz"
    torch.set_num_threads(2)
    torch.manual_seed(s)
    model=nn.Sequential(nn.Linear(8*769+1536,64),nn.ReLU(),nn.Linear(64,6)).cuda()
    initial=digest(np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()]))
    hp=cfg["training"][ds]
    opt=torch.optim.AdamW(model.parameters(),lr=hp["lr"],weight_decay=cfg["wd"])
    events=[]
    def allow(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)): return
        p=Path(os.fsdecode(args[0])).resolve()
        if p in (trainfile,valfile):
            events.append(["input",str(p)]);return
        if p.is_relative_to(dst) or p.is_relative_to(Path(sys.prefix)) or p.is_relative_to(Path(os.environ["SystemRoot"])): return
        events.append(["deny",str(p)])
        raise PermissionError(f"unapproved input {p}")
    sys.addaudithook(allow)
    for p in [old(ds)/"data/100/train.npz",old(ds)/"data/test_eval.npz",base/f"{m}_{'B' if arm=='A' else 'A'}.npz",
              R/ds/"audit/content_per_clip.csv.gz",S1/"official_mp3/features/audio.npy"]:
        try:
            with open(p,"rb"): pass
        except PermissionError: continue
        raise AssertionError("access guard failed")
    def load(p):
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)=={"visible","slots","v","y","idx"}
            d={k:z[k] for k in z.files}
        slots=d["slots"]
        assert d["visible"].shape==(len(slots),5,769) and d["v"].shape==(len(slots),1536)
        assert ((slots>=0)&(slots<8)).all() and (np.diff(slots)>0).all()
        keep=np.zeros((len(slots),8),bool);keep[np.arange(len(slots))[:,None],slots]=True
        assert np.array_equal(~keep,gap((~keep).argmax(1)))
        return d
    tr,va=load(trainfile),load(valfile)
    assert not np.intersect1d(tr["idx"],va["idx"]).size
    def moments(x):
        return x.mean(0,dtype="d").astype("f"),x.std(0,dtype="d").astype("f").clip(1e-5)
    am,ast=moments(tr["visible"].reshape(-1,769))
    vm,vst=moments(tr["v"])
    np.savez(dst/"scale.npz",am=am,ast=ast,vm=vm,vst=vst)
    def pack(d):
        a=np.zeros((len(d["y"]),8,769),dtype="f")
        a[np.arange(len(a))[:,None],d["slots"]]=(d["visible"]-am)/ast
        x=np.column_stack([a.reshape(len(a),-1),(d["v"]-vm)/vst])
        return torch.as_tensor(x,device="cuda")
    x,xv=pack(tr),pack(va)
    y=torch.as_tensor(tr["y"],device="cuda")
    rand=np.random.default_rng(s+111);orders=hashlib.sha256()
    for ep in range(hp["epochs"]):
        ix=rand.permutation(len(y))
        orders.update(ix.astype("<i8").tobytes())
        for ids in np.array_split(ix,int(np.ceil(len(y)/cfg["batch"]))):
            b=torch.as_tensor(ids,device="cuda")
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[b]),y[b],reduction="none").mean().backward()
            opt.step()
    with torch.no_grad():
        pred=model(xv).argmax(1).cpu().numpy()
    cm=np.bincount(6*va["y"]+pred,minlength=36).reshape(6,6)
    np.savez_compressed(dst/"val_predictions.npz",idx=va["idx"],pred=pred)
    torch.save(model.state_dict(),dst/"head.pt")
    save(dst/"fit.json",dict(dataset=ds,assignment=m,training_seed=s,arm=arm,epochs=hp["epochs"],lr=hp["lr"],
        init_sha256=initial,order_sha256=orders.hexdigest(),reads=events,params=sum(p.numel() for p in model.parameters()),
        train_input=sha(trainfile),val_input=sha(valfile),val_MacroF1=float((2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()),
        seconds=time.perf_counter()-start,allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        reserved_MiB=torch.cuda.max_memory_reserved()/2**20,command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv])))

if __name__=="__main__": train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
