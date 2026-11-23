"""Score all actual starts without access to test labels, energy, beta scores or condition membership."""
import time
import torch
from torch import nn
from scope import *

def infer(ds,phase):
    tic=time.perf_counter()
    base=R/ds;out=base/"scores";out.mkdir(exist_ok=True);bank=S4/ds/"visible_test"
    files=[bank/"idx.npy",bank/"v.npy",*[bank/f"start{k}.npy" for k in range(6)]]
    fits=[]
    for arm in ["video_linear","A","B","S","P"]:
        for m in (M[:1] if arm=="video_linear" else M):
            for s in T:
                is_first=ds==SETS[0] and (m,s)==(M[0],T[0])
                if is_first!=(phase=="smoke"):continue
                folder=destination(ds,arm,m,s);files.extend(folder/k for k in ["head.pt","scale.npz"])
                if arm in ["A","S"]:files.append(base/"priors"/f"{m}_{arm}.npy")
                fits.append((arm,m,s,folder))
    torch.set_num_threads(2);torch.cuda.init();seen=set();permitted(files,out,seen)
    idx=np.load(bank/"idx.npy");v=np.load(bank/"v.npy")
    slots=[np.flatnonzero((np.arange(8)<k)|(np.arange(8)>=k+3)) for k in range(6)]
    visible=[np.load(bank/f"start{k}.npy") for k in range(6)]
    for arm,m,s,folder in fits:
        video=arm=="video_linear";width=1536 if video else 7688
        net=nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,6)) if arm in ["S","P"] else nn.Linear(width,6)
        net.cuda().eval();net.load_state_dict(torch.load(folder/"head.pt",map_location="cpu",weights_only=True))
        with np.load(folder/"scale.npz") as z:
            vv=(v-z["vm"])/z["vst"]
            if not video:am,ast=z["am"],z["ast"]
        pred=[]
        for k in (range(1) if video else range(6)):
            x=vv
            if not video:
                a=np.zeros((len(idx),8,769),"f");a[:,slots[k]]=(visible[k]-am)/ast
                x=np.column_stack([a.reshape(len(idx),-1),vv])
            with torch.inference_mode():pred.append(torch.cat([net(t) for t in torch.tensor(x,device="cuda").split(512)]).cpu().numpy())
        raw=np.stack(pred);data=dict(idx=idx,classes=np.arange(6),starts=np.arange(6) if not video else np.array([-1]),raw=raw,pred=raw.argmax(-1).astype("i1"))
        if arm in ["A","S"]:
            n=np.load(base/"priors"/f"{m}_{arm}.npy");q=prior(n,1)
            data["corrected"]=adjust(raw,q,1);data["pred_corrected"]=data["corrected"].argmax(-1).astype("i1")
            assert np.allclose(q.sum(1),1) and np.array_equal(adjust(raw,q,0),raw)
        assert np.isfinite(raw).all()
        target=out/(folder.name+".npz")
        with target.open("xb") as f:np.savez_compressed(f,**data)
    dump(out/(phase+"_receipt.json"),dict(seconds=time.perf_counter()-tic,reads=sorted(seen),fits=len(fits),test_truth_denied=True,
          peak_gpu_MiB=torch.cuda.max_memory_allocated()/2**20,CPU_prior_gpu_MiB=None))
if __name__=="__main__":infer(sys.argv[1],sys.argv[2])

