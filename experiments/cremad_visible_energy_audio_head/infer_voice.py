"""Run the audio module's normal forward on historical label-free visible panels."""
from experiment import *

@torch.inference_mode()
def predict():
    tic=time.perf_counter();ready()
    dst=R/"predictions";dst.mkdir()
    bank=H/"visible_test"
    files=[bank/"idx.npy",bank/"v.npy",*[bank/f"start{k}.npy" for k in range(6)]]
    for t in T:
        files.extend([old.vfiles(t)/n for n in ("E.pt","scale.npz")])
        files.append(S7/f"predictions/video_{t}.npz")
    checkpoints=[]
    for m in M:
        for t in T:
            checkpoints.extend([folder(m,t)/(a+".pt") for a in ARMS])
            files.append(S7/f"predictions/{m}_{t}.npz")
    frozen=read(R/"fits_frozen.json")["files"]
    calls=guarded(files+checkpoints,dst,[H/"evaluation_inputs/truth_final_evaluation_only.csv",H/"evaluation_inputs/locked_test_masks.npz",
                                       old.trainpack(M[0]),old.S1/"official_mp3/features/audio.npy"])
    for p in checkpoints:assert hashfile(p)==frozen[p.relative_to(R).as_posix()]
    ids=np.load(bank/"idx.npy");v=np.load(bank/"v.npy")
    assert len(ids)==len(set(ids))==1456
    perm=torch.from_numpy(perms(ids)).cuda()
    views=[torch.from_numpy(np.load(bank/f"start{k}.npy")).cuda() for k in range(6)]
    vids={}
    for t in T:
        vids[t]=old.vhead(t,v)
        with np.load(S7/f"predictions/video_{t}.npz") as ref:
            assert np.array_equal(ref["idx"],ids) and np.allclose(ref["logits"],vids[t].cpu().numpy(),rtol=0,atol=1e-5)
            assert np.array_equal(ref["pred"],vids[t].argmax(-1).cpu().numpy())
    error=0.;math_error=0.
    for m in M:
        for t in T:
            with np.load(S7/f"predictions/{m}_{t}.npz") as ref:
                assert np.array_equal(ids,ref["idx"])
                original=ref["equal"]
            scores=dict(equal=original,video=np.broadcast_to(vids[t].cpu().numpy(),(6,len(ids),6)))
            for arm in ARMS:
                net=VisibleEnergyHead.load(folder(m,t)/(arm+".pt"),"cuda")
                row=[]
                for k,x in enumerate(views):
                    shuffle=perm if arm=="sham" else None
                    raw=(net(x,shuffle)+vids[t]).cpu().numpy()
                    b=(net.describe(x)[0]+vids[t]).cpu().numpy()
                    assert np.isfinite(raw).all() and np.array_equal(b.argmax(-1),original[k].argmax(-1))
                    error=max(error,float(np.abs(b-original[k]).max()))
                    # Independent CPU reconstruction of the centered energy statistic from raw feature rows.
                    pick=np.arange(0,len(x),163)
                    xx=x[pick].cpu().numpy().astype("d");e=xx[:,:,-1]
                    q=np.tanh(e-e.mean(1,keepdims=True));q-=q.mean(1,keepdims=True)
                    if arm=="sham":q=np.take_along_axis(q,perm[pick].cpu().numpy(),axis=1)
                    arr=lambda a:a.detach().cpu().numpy().astype("d")
                    hn=np.maximum(((xx-arr(net.mean))/arr(net.std))@arr(net.segment[0].weight).T+arr(net.segment[0].bias),0.)
                    cov=(q[:,:,None]*(hn-hn.mean(1,keepdims=True))).mean(1)
                    expected=original[k,pick]+cov@arr(net.contrast.weight).T
                    math_error=max(math_error,float(np.abs(expected-raw[pick]).max()))
                    row.append(raw)
                scores[arm]=np.stack(row)
            np.savez_compressed(dst/f"{m}_{t}.npz",idx=ids,starts=np.arange(6),classes=np.arange(6),**scores)
    assert max(error,math_error)<1e-4
    save(dst/"receipt.json",dict(utc=now(),seconds=time.perf_counter()-tic,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
         historical_equal_logit_error=error,independent_forward_max_abs=math_error,denied=calls[1],opened=sorted(calls[0])))
if __name__=="__main__":predict()

