"""Restricted worker. Only the assigned training and validation delivery can be opened."""
import copy,time
import torch
from torch import nn
from torch.nn import functional as F
from scope import *

def train(ds,arm,m):
    assert arm in ["A","B","S","P","video_linear"] and m in M
    signal=arm in ["S","P"];video=arm=="video_linear"
    src=origin(ds,arm,m)
    val=(R/ds/"inputs/video_val.npz" if video else R/ds/"inputs/signal_val.npz" if signal else S3/ds/"inputs/val.npz")
    root=R/ds/"fits";root.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.cuda.init()
    # Complete the optimizer module's lazy imports before restricting project reads.
    torch.optim.AdamW(nn.Linear(1,1).parameters())
    access=set();permitted([src,val],root,access)
    def load(path):
        with np.load(path,allow_pickle=False) as z:
            keys={"idx","v","y"} if video else {"idx","v","y","slots","visible"}
            assert set(z.files)==keys
            data={k:z[k] for k in keys}
        idx=data["idx"];assert np.unique(idx).size==len(idx)
        if not video:
            slots=data["slots"];assert slots.shape==(len(idx),5) and np.all(np.diff(slots)>0) and np.all((slots>=0)&(slots<8))
            keep=np.zeros((len(idx),8),bool);keep[np.arange(len(idx))[:,None],slots]=True
            k=np.argmin(keep,axis=1)
            assert np.array_equal(~keep,(np.arange(8)>=k[:,None])&(np.arange(8)<k[:,None]+3))
            assert data["visible"].shape==(len(idx),5,769)
            data["starts"]=k
        return data
    tr,va=load(src),load(val)
    assert np.intersect1d(tr["idx"],va["idx"]).size==0
    def moments(arr):
        return arr.mean(0,dtype=float).astype("f"),arr.std(0,dtype=float).astype("f").clip(1e-5)
    vm,vst=moments(tr["v"]);scale=dict(vm=vm,vst=vst)
    if not video:
        am,ast=moments(tr["visible"].reshape(-1,769));scale.update(am=am,ast=ast)
    def features(d):
        v=(d["v"]-vm)/vst
        if not video:
            a=np.zeros((len(v),8,769),dtype="f");a[np.arange(len(v))[:,None],d["slots"]]=(d["visible"]-am)/ast
            v=np.column_stack([a.reshape(len(v),-1),v])
        assert np.isfinite(v).all()
        return torch.from_numpy(v).cuda()
    x,xv=features(tr),features(va)
    y=torch.tensor(tr["y"],device="cuda");yv=va["y"];n=len(y)
    for seed in T:
        dst=destination(ds,arm,m,seed);dst.mkdir()
        tic=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        epochs=[6 if ds==SETS[0] else 11] if signal else GRID_EP
        rates=[.001] if signal else GRID_LR
        bestkey=None;candidates=[];torch.manual_seed(seed)
        model=(nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,6)) if signal else nn.Linear(x.shape[1],6)).cuda()
        init=copy.deepcopy(model.state_dict()); init_digest=sha_arr(np.concatenate([v.cpu().numpy().ravel() for v in init.values()]))
        for rate in rates:
            model.load_state_dict(init);opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.001)
            rng=np.random.default_rng(seed+111);order=hashlib.sha256()
            for ep in range(1,max(epochs)+1):
                ids=rng.permutation(n);order.update(ids.astype("<i8").tobytes());model.train()
                for batch in np.array_split(ids,int(np.ceil(n/256))):
                    ix=torch.as_tensor(batch,device="cuda")
                    opt.zero_grad(set_to_none=True);F.cross_entropy(model(x[ix]),y[ix]).backward();opt.step()
                if ep not in epochs:continue
                model.eval()
                with torch.no_grad(): yhat=model(xv).argmax(1).cpu().numpy()
                cm=np.bincount(6*yv+yhat,minlength=36).reshape(6,6)
                f1=(2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()
                candidates.append(dict(lr=rate,epochs=ep,raw_val_MacroF1=f1,order=order.hexdigest()))
                key=(f1,-ep,-rate)
                if bestkey is None or key>bestkey:
                    bestkey=key;best=copy.deepcopy(model.state_dict());winning=candidates[-1];val_pred=yhat.copy()
        torch.save(best,dst/"head.pt");np.savez(dst/"scale.npz",**scale)
        np.savez_compressed(dst/"val_predictions.npz",idx=va["idx"],pred=val_pred)
        if arm=="A":
            counts=np.bincount(6*tr["y"]+tr["starts"],minlength=36).reshape(6,6)
            assert counts.sum()==n;np.save(dst/"A_counts.npy",counts)
        dump(dst/"fit.json",dict(dataset=ds,arm=arm,assignment=None if video else m,train_seed=seed,winner=winning,grid=candidates,init_hash=init_digest,
              seconds=time.perf_counter()-tic,reads=sorted(access),denied_probes=3,train_index=sha_arr(tr["idx"]),val_index=sha_arr(va["idx"]),
              parameters=sum(q.numel() for q in model.parameters()),allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
              reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
if __name__=="__main__":train(sys.argv[1],sys.argv[2],int(sys.argv[3]))

