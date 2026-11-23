"""Fit the two matched pair residuals. Only permanent A and legal validation inputs can be opened."""
import copy
import time
import math
import os
from torch.nn import functional as F
from order_core import *

def fit(m,t):
    assert m in M and t in T
    check_code()
    cfg=read(R/"protocol.json")["fitting"]
    src=read(R/"source_hashes.json")
    pairhash={q["name"]:q["sha256"] for q in read(R/"pairs_frozen.json")["rows"]}
    base=old.fitdir(m,t); dst=fitpath(m,t);dst.mkdir(parents=True)
    tic=time.perf_counter()
    torch.set_num_threads(2); torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    torch.optim.AdamW(nn.Linear(1,1).parameters())
    sources=[old.trainpack(m),VAL,base/"audio_scale.npz",base/"equal.pt",base/"video_outputs.npz",base/"val_equal.npz",
             old.vfiles(t)/"scale.npz",old.vfiles(t)/"E.pt"]
    manifests=[pair_pack(f"train_{m}"),pair_pack("val")]
    policy=locked_guard(sources+manifests,dst,[old.S1/"official_mp3/features/audio.npy",old.S2/"data/100/train.npz",
                        G/f"inputs/{m}_B.npz",TRUTH,H/"visible_test/start0.npy",MASKS,pair_pack("test_0")])
    for p in sources: assert hashfile(p)==src[str(p)]
    for p in manifests: assert hashfile(p)==pairhash[p.stem]
    with np.load(base/"audio_scale.npz") as z: mu,sd=z["mean"],z["std"]
    shared=frozen_audio(m,t)
    prepared={};input_hash={};calibration={}
    with np.load(base/"video_outputs.npz") as prior:
        for role,pack,pp in zip(("train","val"),sources[:2],manifests):
            with np.load(pack,allow_pickle=False) as z:
                ids,y,visible,slots,v=[z[k] for k in ("idx","y","visible","slots","v")]
            assert np.isfinite(visible).all() and visible.shape==(len(ids),5,769)
            if role=="train":
                raw=visible.reshape(-1,769)
                assert np.array_equal(raw.mean(0,dtype=float).astype("f"),mu)
                assert np.array_equal(raw.std(0,dtype=float).astype("f").clip(1e-5),sd)
            pairs=load_pair_rows(pp,ids,slots)
            x=torch.as_tensor((visible-mu)/sd,device="cuda")
            with torch.no_grad():
                video=old.vhead(t,v)
                assert np.array_equal(prior[role+"_idx"],ids)
                verr=float(np.abs(prior[role]-video.cpu().numpy()).max())
                assert verr<1e-4 and np.array_equal(prior[role].argmax(1),video.argmax(1).cpu().numpy())
                equal=shared(x).mean(1)+video
            if role=="val":
                with np.load(base/"val_equal.npz") as z:
                    assert np.array_equal(ids,z["idx"]) and np.array_equal(equal.argmax(1).cpu().numpy(),z["pred"])
            p=gather(x,pairs)
            prepared[role]=(ids,torch.as_tensor(y,device="cuda"),equal,p)
            input_hash[role]={"ids":old.digest(ids),"visible_five":old.digest(visible),"pairs":old.digest(pairs),
                              "voice_pair_features":old.digest(p.cpu().numpy()),"base_logits":old.digest(equal.cpu().numpy())}
            calibration[role]=verr
    train_id,y,anchor,p=prepared["train"];val_id,vy,va,vp=prepared["val"]
    assert not np.intersect1d(train_id,val_id).size and not p.requires_grad and not anchor.requires_grad
    torch.manual_seed(t);net=pair_net().cuda()
    init=copy.deepcopy(net.state_dict());init_hash=state_hash(net)
    checks={};records=[];num=sum(q.numel() for q in net.parameters())
    for arm in ARMS:
        start=time.perf_counter();net.load_state_dict(init);net.train();assert state_hash(net)==init_hash
        with torch.no_grad():
            assert torch.equal(anchor[:32],anchor[:32]+correction(net,p[:32],arm))
        opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
        rng=np.random.default_rng(t+111);orders=hashlib.sha256()
        for epoch in range(cfg["epochs"]):
            order=rng.permutation(len(y));orders.update(order.astype("<i8").tobytes())
            for batch in np.array_split(order,math.ceil(len(y)/cfg["batch"])):
                b=torch.as_tensor(batch,device="cuda")
                logits=anchor[b]+correction(net,p[b],arm)
                loss=F.cross_entropy(logits,y[b]);assert torch.isfinite(loss).item()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            net.eval();res=correction(net,vp,arm);valid=va+res
            assert torch.isfinite(valid).all()
            sample=vp[:128];swapped=sample.clone();swapped[:,0]=sample[:,0].flip(1)
            delta=(correction(net,sample,arm)-correction(net,swapped,arm)).abs().max().item()
            permutation_delta=(correction(net,sample,arm)-correction(net,sample.flip(1),arm)).abs().max().item()
            assert permutation_delta < 1e-5
            if arm=="symmetric":assert delta<1e-5
            pred=valid.argmax(1).cpu().numpy()
        cm=np.bincount(vy.cpu().numpy()*6+pred,minlength=36).reshape(6,6)
        records.append(dict(arm=arm,init_sha256=init_hash,order_sha256=orders.hexdigest(),parameters=num,
                            validation_MacroF1=float((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()),
                            seconds=time.perf_counter()-start,state_sha256=state_hash(net)))
        checks[arm]=dict(zero_residual_replays_frozen_equal=True,swap_within_first_pair_max_abs=delta,
                         swap_whole_pairs_max_abs=permutation_delta)
        torch.save(net.state_dict(),dst/(arm+".pt"))
        np.savez_compressed(dst/f"val_{arm}.npz",idx=val_id,pred=pred,logits=valid.cpu().numpy())
    assert num==98886 and records[0]["order_sha256"]==records[1]["order_sha256"]
    assert shared.training==False and all(k.grad is None for k in shared.parameters())
    write(dst/"receipt.json",dict(utc=now(),assignment=m,training=t,rows=[len(y),len(vy)],runs=records,
        input_sha256_both_arms=input_hash,checks=checks,historical_video_replay_max_abs=calibration,
        validated_reads=sorted(policy[0]),denied_probes=policy[1],seconds=time.perf_counter()-tic,
        device=torch.cuda.get_device_name(),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
if __name__=="__main__":fit(int(sys.argv[1]),int(sys.argv[2]))

