"""Label-blind score generation. References run only for evaluation after A scores are committed."""
import os,sys,time
import torch
from torch import nn
from design import *

def predict(model,x):
    with torch.inference_mode():
        return torch.cat([model(t) for t in torch.as_tensor(x,device="cuda").split(512)]).cpu().numpy()
def run(ds,m,s,ref):
    assert ds in SETS and m in M and s in T
    start=time.perf_counter()
    base=ROOT/ds; out=pair(ds,m,s);delivery=base/"visible_test"
    if not ref: out.mkdir(parents=True)
    else: assert (out/"A.npz").is_file()
    arm="B" if ref else "A"
    modeldir=S3/ds/f"fits/{m}_{s}_{arm}"
    edir=hist(ds)/f"fits/{s}/shared_0"
    efile=base/"scores"/f"video_{s}.npz"
    video_needed=ref and not efile.exists()
    allowed=[modeldir/"head.pt",modeldir/"scale.npz",delivery/"idx.npy",delivery/"v.npy",*[delivery/f"start{k}.npy" for k in range(6)]]
    if not ref: allowed.append(base/f"audit/counts_{m}.npy")
    if video_needed: allowed += [edir/"E.pt",edir/"scale.npz"]
    log=out/(arm+"_receipt.json"); target=out/(arm+".npz")
    assert not target.exists() and not log.exists()
    outputs={log,target}
    if video_needed: outputs.add(efile)
    seen=set()
    def guard(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)): return
        p=Path(os.fsdecode(args[0])).resolve()
        if not p.is_relative_to(PROJECT): return
        if p in allowed:
            assert args[1] is None or all(ch not in args[1] for ch in "wax+")
            seen.add(str(p));return
        if p in outputs and args[1] and any(ch in args[1] for ch in "wx"): return
        raise PermissionError(str(p))
    torch.set_num_threads(2);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    sys.addaudithook(guard)
    try:
        with open(hist(ds)/"construction/test.csv","rb"): pass
    except PermissionError: pass
    else: raise AssertionError("test-label guard failed")
    idx=np.load(delivery/"idx.npy");v=np.load(delivery/"v.npy")
    def head(path,width):
        model=nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,6)).cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        return model
    net=head(modeldir/"head.pt",7688)
    with np.load(modeldir/"scale.npz") as scales:
        am,ast,vm,vst=[scales[k] for k in ["am","ast","vm","vst"]]
    vv=(v-vm)/vst
    rows=[]
    for k in range(6):
        slots=[j for j in range(8) if j not in range(k,k+3)]
        visible=np.load(delivery/f"start{k}.npy")
        assert visible.shape==(len(idx),5,769)
        x=np.zeros((len(idx),8,769),dtype="f");x[:,slots]=(visible-am)/ast
        rows.append(predict(net,np.column_stack([x.reshape(len(idx),-1),vv])))
    raw=np.stack(rows)
    if video_needed:
        video=head(edir/"E.pt",1536)
        with np.load(edir/"scale.npz") as scales: z=predict(video,(v-scales["vm"])/scales["vst"])
        np.savez_compressed(efile,idx=idx,E=z,pred_E=z.argmax(-1).astype("i1"),prob_E=prob(z))
    infer_time=time.perf_counter()-start
    archive=dict(idx=idx,start=np.arange(6),class_id=np.arange(6))
    archive[arm]=raw
    cpu_start=time.perf_counter()
    if not ref:
        n=np.load(base/f"audit/counts_{m}.npy")
        assert n.shape==(6,6) and (n>=0).all()
        for name,(alpha,strength) in V.items():
            q=prior(n,alpha)
            assert np.allclose(q.sum(1),1,rtol=0,atol=2e-15)
            archive[name]=adjust(raw,q,strength)
        assert np.array_equal(adjust(raw,prior(n,1),0),raw)
        # Identical class-conditional position rows add the same score to all classes.
        common=np.broadcast_to(np.arange(1,7)/21,(6,6))
        assert np.array_equal(adjust(raw,common,1).argmax(-1),raw.argmax(-1))
    for name in ([arm] if ref else [arm,*V]):
        logits=archive[name]
        archive["pred_"+name]=logits.argmax(-1).astype("i1");archive["prob_"+name]=prob(logits)
        assert np.isfinite(logits).all() and np.allclose(archive["prob_"+name].sum(-1),1,rtol=0,atol=1e-14)
    cpu_time=time.perf_counter()-cpu_start
    np.savez_compressed(target,**archive)
    dump(log,dict(utc=now(),inference_device=torch.cuda.get_device_name(),inference_and_load_seconds=infer_time,
        cpu_score_probability_seconds=cpu_time,cpu_correction_vram_MiB=None,peak_inference_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_inference_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,seconds=time.perf_counter()-start,
        read=sorted(seen),test_truth_denied=True,reference_only=ref,lambda0_exact=not ref if not ref else None,identical_q_invariant=not ref if not ref else None))
if __name__=="__main__": run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=="reference")

