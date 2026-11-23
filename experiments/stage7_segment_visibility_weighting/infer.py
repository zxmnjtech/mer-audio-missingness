"""Inference with five visible segment features and frozen video logits; no missing-position feature."""
from settings import *

def score():
    tic=time.perf_counter();dest=R/"predictions";dest.mkdir()
    bank=H/"visible_test";files=[bank/"idx.npy",bank/"v.npy",*[bank/f"start{k}.npy" for k in range(6)]]
    for t in T:files.extend([vfiles(t)/"E.pt",vfiles(t)/"scale.npz"])
    for m in M:
        for t in T:files.extend([fitdir(m,t)/"audio_scale.npz",*[fitdir(m,t)/f"{a}.pt" for a in ARMS]])
    torch.set_num_threads(2);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    opened,blocked=guard(files,dest,[H/"evaluation_inputs/truth_final_evaluation_only.csv",H/"evaluation_inputs/locked_test_masks.npz",S2/"data/test_eval.npz",trainpack(M[0])])
    ids=np.load(bank/"idx.npy");v=np.load(bank/"v.npy");assert len(ids)==1456 and np.unique(ids).size==len(ids)
    videos={t:vhead(t,v) for t in T}
    for t,vid in videos.items():np.savez_compressed(dest/f"video_{t}.npz",idx=ids,logits=vid.cpu().numpy(),pred=vid.argmax(1).cpu().numpy())
    for m in M:
        for t in T:
            folder=fitdir(m,t)
            with np.load(folder/"audio_scale.npz") as z:mu,sigma=z["mean"],z["std"]
            nets={a:mlp().cuda().eval() for a in ARMS}
            for a,net in nets.items():net.load_state_dict(torch.load(folder/f"{a}.pt",weights_only=True,map_location="cpu"))
            scores={a:[] for a in ARMS}
            for k in range(6):
                heard=np.load(bank/f"start{k}.npy");assert heard.shape==(len(ids),5,769)
                x=torch.as_tensor((heard-mu)/sigma,device="cuda")
                with torch.inference_mode():
                    for a,net in nets.items():
                        z=net(x).mean(1)+videos[t]
                        scores[a].append(z.cpu().numpy())
            data=dict(idx=ids,starts=np.arange(6),classes=np.arange(6))
            for a,rows in scores.items():
                data[a]=np.stack(rows);assert np.isfinite(data[a]).all()
                data["pred_"+a]=data[a].argmax(2).astype("i1")
            np.savez_compressed(dest/f"{m}_{t}.npz",**data)
    dump(dest/"receipt.json",dict(utc=now(),seconds=time.perf_counter()-tic,reads=sorted(opened),denied=blocked,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
if __name__=="__main__":score()

