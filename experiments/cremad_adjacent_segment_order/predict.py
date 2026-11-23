"""Infer on the six previously materialized visible views without labels or stress-test draws."""
import time
from order_core import *

@torch.inference_mode()
def main():
    check_code();tic=time.perf_counter()
    fit_hash=read(R/"fits_frozen.json")["files"];src=read(R/"source_hashes.json")
    pair_hash={q["name"]:q["sha256"] for q in read(R/"pairs_frozen.json")["rows"]}
    dest=R/"predictions";dest.mkdir()
    bank=H/"visible_test"
    files=[bank/"idx.npy",bank/"v.npy",*[bank/f"start{k}.npy" for k in range(6)]]
    for t in T:files.extend([old.vfiles(t)/"E.pt",old.vfiles(t)/"scale.npz",S7/f"predictions/video_{t}.npz"])
    for m in M:
        for t in T:files.extend([old.fitdir(m,t)/"equal.pt",old.fitdir(m,t)/"audio_scale.npz",S7/f"predictions/{m}_{t}.npz"])
    new=[fitpath(m,t)/(arm+".pt") for m in M for t in T for arm in ARMS]
    pairs=[pair_pack(f"test_{k}") for k in range(6)]
    torch.set_num_threads(2);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    access=locked_guard(files+new+pairs,dest,[TRUTH,MASKS,old.trainpack(M[0]),old.S1/"official_mp3/features/audio.npy"])
    for f in files:assert hashfile(f)==src[str(f)]
    for f in new:assert hashfile(f)==fit_hash[f.relative_to(R).as_posix()]
    for f in pairs:assert hashfile(f)==pair_hash[f.stem]
    ids=np.load(bank/"idx.npy");v=np.load(bank/"v.npy");assert len(ids)==1456
    audio=[np.load(bank/f"start{k}.npy") for k in range(6)]
    pairs=[load_pair_rows(pp,ids,np.broadcast_to(slots_for(k),(len(ids),5))) for k,pp in enumerate(pairs)]
    vs={};maxequal=0.;maxvid=0.;max_cpu=0.
    for t in T:
        with np.load(S7/f"predictions/video_{t}.npz") as ref:
            assert np.array_equal(ref["idx"],ids)
            vs[t]=old.vhead(t,v)
            z=vs[t].cpu().numpy()
            maxvid=max(maxvid,float(np.abs(z-ref["logits"]).max()))
            assert np.array_equal(z.argmax(1),ref["pred"])
    for m in M:
        for t in T:
            anchor=frozen_audio(m,t)
            with np.load(old.fitdir(m,t)/"audio_scale.npz") as z:mu,sd=z["mean"],z["std"]
            heads={}
            for arm in ARMS:
                net=pair_net().cuda().eval()
                net.load_state_dict(torch.load(fitpath(m,t)/(arm+".pt"),map_location="cpu",weights_only=True))
                heads[arm]=net
            with np.load(S7/f"predictions/{m}_{t}.npz") as ref:
                assert np.array_equal(ref["idx"],ids) and np.array_equal(ref["starts"],range(6)) and np.array_equal(ref["classes"],range(6))
                original=ref["equal"]
                assert np.array_equal(original.argmax(2),ref["pred_equal"])
            scores={a:[] for a in ARMS}
            for k in range(6):
                x=torch.as_tensor((audio[k]-mu)/sd,device="cuda")
                assert x.shape==(len(ids),5,769)
                base=anchor(x).mean(1)+vs[t]
                b=base.cpu().numpy()
                maxequal=max(maxequal,float(np.abs(b-original[k]).max()))
                assert np.array_equal(b.argmax(1),original[k].argmax(1))
                heard=gather(x,pairs[k])
                for arm,net in heads.items():
                    logits=(base+correction(net,heard,arm)).cpu().numpy()
                    assert logits.shape==(len(ids),6) and np.isfinite(logits).all()
                    # Explicit two-pair CPU replay on spaced real rows, independent of gather/flatten and the GPU forward.
                    sel=np.arange(0,len(ids),137)
                    normalized=(audio[k][sel].astype(float)-mu)/sd
                    w1,d1,w2,d2=[a.detach().cpu().numpy().astype(float) for a in net.parameters()]
                    def direct(u,v):
                        return np.maximum(np.concatenate((u,v),axis=1)@w1.T+d1,0)@w2.T+d2
                    ref=original[k,sel].astype(float).copy()
                    for pi in range(2):
                        a,b=pairs[k][sel,pi].T
                        u=normalized[np.arange(len(sel)),a];vv=normalized[np.arange(len(sel)),b]
                        fwd=direct(u,vv)
                        ref+=.5*(fwd if arm=="ordered" else .5*(fwd+direct(vv,u)))
                    max_cpu=max(max_cpu,float(np.abs(ref-logits[sel]).max()))
                    assert np.array_equal(ref.argmax(1),logits[sel].argmax(1))
                    scores[arm].append(logits)
            outputs={a:np.stack(rows) for a,rows in scores.items()}
            outputs.update(equal=original,video=np.broadcast_to(vs[t].cpu().numpy(),(6,len(ids),6)))
            np.savez_compressed(dest/f"{m}_{t}.npz",idx=ids,starts=np.arange(6),classes=np.arange(6),**outputs,
                              **{"pred_"+a:z.argmax(2).astype(np.int8) for a,z in outputs.items()})
    assert max(maxequal,maxvid,max_cpu)<1e-4
    write(dest/"receipt.json",dict(utc=now(),seconds=time.perf_counter()-tic,max_abs_stage7_equal=maxequal,
        max_abs_stage7_video=maxvid,max_abs_independent_cpu_replay=max_cpu,baseline_argmax_disagreements=0,unique_test_recordings=len(ids),
        number_of_starts=6,reads=sorted(access[0]),denied=access[1],peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
if __name__=="__main__":main()

