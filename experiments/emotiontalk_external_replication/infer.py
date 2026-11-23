"""Generate reverse-test scores from label-free visible views and selected weights."""
import os
import sys
import time
import torch
import numpy as np
from torch import nn
from design import R, SEEDS, read, dump, now, sha
from pipeline import METHODS

@torch.inference_mode()
def infer():
    t=time.perf_counter()
    frozen=read(R/"training_frozen.json")
    analysis=read(R/"analysis_lock.json")
    assert sha(R/"infer.py")==analysis["input_sha256"]["infer.py"]
    folder=R/"visible_test"; out=R/"predictions";out.mkdir(exist_ok=True)
    assert not (R/"predictions_frozen.json").exists()
    delivery=read(R/"construction/deliveries.json")["hashes"]
    selected=set()
    for seed in SEEDS:
        for sub,key in frozen["checks"][str(seed)]["heads"].values():
            base=R/f"fits/{seed}/{sub}"
            for p in [base/(key+".pt"),base/"scale.npz"]:
                assert sha(p)==frozen["sha256"][p.relative_to(R).as_posix()]
                selected.add(p)
    visible=list(folder.iterdir())
    assert {p.name for p in visible}=={"idx.npy","v.npy","reverse_starts.npy",*[f"start{k}.npz" for k in range(6)]}
    for p in visible:assert sha(p)==delivery[p.relative_to(R).as_posix()]
    # Warm the framework before installing the file policy. Only CPU constants are initialized here.
    torch.set_num_threads(2); torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    allowed={str(p.resolve()).casefold() for p in [*visible,*selected]}
    permits=set();denies=[];system=os.environ["SystemRoot"]
    def guard(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).resolve()
        if str(p).casefold() in allowed:permits.add(str(p));return
        if p.is_relative_to(out) or p.is_relative_to(Path(sys.prefix)) or p.is_relative_to(Path(system)) or p==R/"predictions_frozen.json":return
        denies.append(str(p));raise PermissionError(str(p))
    from pathlib import Path
    sys.addaudithook(guard)
    for p in [R/"construction/truth_evaluation_only.csv",R/"construction/manifest.csv",R/"data/100/train.npz",R/"trusted_features/local_audio.npy"]:
        try:
            with p.open("rb"): pass
        except PermissionError:continue
        raise AssertionError(p)
    ids=np.load(folder/"idx.npy");starts=np.load(folder/"reverse_starts.npy");v=np.load(folder/"v.npy")
    assert starts.shape==(8,len(ids)) and set(np.unique(starts))==set(range(6)) and len(np.unique(ids))==len(ids)
    panels=[]
    for k in range(6):
        with np.load(folder/f"start{k}.npz") as z:
            assert set(z.files)=={"rows","visible"}
            rows,heard=z["rows"],z["visible"]
        assert np.array_equal(rows,np.flatnonzero((starts==k).any(0))) and heard.shape==(len(rows),5,769)
        assert np.isfinite(heard).all()
        panels.append((rows,heard))
    hashes={}
    for seed in SEEDS:
        record={"idx":ids,"reverse_starts":starts}
        memo={}
        for m in METHODS:
            sub,key=frozen["checks"][str(seed)]["heads"][m]
            if (sub,key) in memo:
                scores=memo[sub,key]
            else:
                base=R/f"fits/{seed}/{sub}"
                with np.load(base/"scale.npz") as z: am,ast,vm,vst=[z[k] for k in ["am","ast","vm","vst"]]
                vid=torch.as_tensor((v-vm)/vst,device="cuda")
                input_size=1536 if m=="E" else 8*769+1536
                net=nn.Sequential(nn.Linear(input_size,64),nn.ReLU(),nn.Linear(64,6)).cuda().eval()
                net.load_state_dict(torch.load(base/(key+".pt"),map_location="cuda",weights_only=True))
                def forward(x):
                    return torch.cat([net(piece) for piece in x.split(512)]).cpu().numpy()
                if m=="E":
                    scores=np.broadcast_to(forward(vid),(8,len(ids),6)).copy()
                else:
                    scores=np.full((8,len(ids),6),np.nan,"float32")
                    coverage=np.zeros(starts.shape,"int8")
                    for k,(rows,heard) in enumerate(panels):
                        slots=[j for j in range(8) if not k<=j<k+3]
                        group=np.zeros((len(rows),8,769),"float32")
                        group[:,slots,:]=(heard-am)/ast
                        assert not group[:,k:k+3,:].any()
                        av=torch.cat((torch.as_tensor(group,device="cuda").flatten(1),vid[torch.as_tensor(rows,device="cuda")]),1)
                        predicted=forward(av)
                        for d in range(len(starts)):
                            use=starts[d,rows]==k
                            scores[d,rows[use]]=predicted[use];coverage[d,rows[use]]+=1
                    assert (coverage==1).all()
                assert scores.shape==(8,len(ids),6) and np.isfinite(scores).all()
                memo[sub,key]=scores
            record["logits_"+m]=scores
            record["pred_"+m]=scores.argmax(axis=2).astype("int8")
        if frozen["checks"][str(seed)]["M0_reuses_B100"]:assert np.array_equal(record["logits_M0"],record["logits_B100"])
        p=out/f"{seed}.npz"
        assert not p.exists()
        np.savez_compressed(p,**record);hashes[p.relative_to(R).as_posix()]=sha(p)
        print("frozen reverse predictions",seed,len(ids),flush=True)
    dump(R/"predictions_frozen.json",dict(utc=now(),test_labels_read=False,seconds=time.perf_counter()-t,
         allocated_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
         permits=sorted(permits),denied_probes=denies,sha256=hashes))
if __name__=="__main__":infer()
