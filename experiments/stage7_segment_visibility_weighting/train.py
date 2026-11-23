"""Training is whitelisted to one A pack, one validation pack, its weights and the matched video head."""
import copy
import pandas as pd
from torch.nn import functional as F
from settings import *

def fused(head,x,v):
    scores=head(x)
    return scores.mean(dim=1)+v,scores
def loss_terms(sent,segments,y,w,alpha):
    sentence=F.cross_entropy(sent,y)
    if alpha==0:return sentence
    per=F.cross_entropy(segments.transpose(1,2),y[:,None].expand(-1,5),reduction="none")
    return sentence+alpha*(per*w).mean()
def macro(y,p):
    mat=np.bincount(6*y+p,minlength=36).reshape(6,6)
    return float((2*np.diag(mat)/(mat.sum(1)+mat.sum(0))).mean())
def train(m,t,dev):
    filelock()
    assert m in M and t in T
    if dev:
        assert (m,t)==(M[0],T[0])
        rates,epochs,coeff=LR,EP,AUX
        dst=R/"development"
    else:
        choice=read(R/"config_lock.json")["selected"]
        rates,epochs,coeff=[choice["lr"]],[choice["epochs"]],[choice["aux"]]
        dst=fitdir(m,t)
    dst.mkdir(parents=True)
    start=time.perf_counter();vf=G/"inputs/val.npz";wf=R/f"weights/{m}.npz";trf=trainpack(m);vr=vfiles(t)
    torch.set_num_threads(2);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    torch.optim.AdamW(nn.Linear(1,1).parameters())
    probes=[S2/"data/100/train.npz",S2/"data/test_eval.npz",S1/"official_mp3/features/audio.npy",S1/"official_mp3/features/energy.npy",
            G/f"inputs/{m}_B.npz",H/"evaluation_inputs/truth_final_evaluation_only.csv",H/"visible_test/start0.npy"]
    opened,blocked=guard([trf,vf,wf,vr/"E.pt",vr/"scale.npz"],dst,probes)
    def load(p):
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)=={"idx","y","slots","v","visible"}
            return {k:z[k] for k in ["idx","y","v","visible"]}
    tr,va=load(trf),load(vf)
    for d in [tr,va]:
        assert d["visible"].shape==(len(d["idx"]),5,769) and d["v"].shape==(len(d["idx"]),1536)
    assert not np.intersect1d(tr["idx"],va["idx"]).size
    with np.load(wf) as z:
        assert np.array_equal(z["idx"],tr["idx"])
        weights={a:torch.as_tensor(z[a].astype("f"),device="cuda") for a in ("record","segment")}
    weights["equal"]=torch.ones_like(weights["record"]);weights["sentence"]=weights["equal"]
    x=tr["visible"].reshape(-1,769)
    mu=x.mean(0,dtype=float).astype("f");sd=x.std(0,dtype=float).astype("f").clip(1e-5)
    np.savez(dst/"audio_scale.npz",mean=mu,std=sd)
    train_x,val_x=[torch.as_tensor((d["visible"]-mu)/sd,device="cuda") for d in [tr,va]]
    train_v,val_v=[vhead(t,d["v"]) for d in [tr,va]]
    assert not train_v.requires_grad and not val_v.requires_grad
    target=torch.as_tensor(tr["y"],dtype=torch.long,device="cuda");n=len(target)
    torch.manual_seed(t);net=mlp().cuda();initial=copy.deepcopy(net.state_dict())
    init_hash=digest(np.concatenate([p.cpu().numpy().ravel() for p in initial.values()]))
    np.savez_compressed(dst/"video_outputs.npz",train_idx=tr["idx"],train=train_v.cpu().numpy(),val_idx=va["idx"],val=val_v.cpu().numpy())
    with torch.no_grad():
        first,seg=fused(net,train_x[:23],train_v[:23])
        swapped,_=fused(net,train_x[:23,[2,4,1,3,0],:],train_v[:23])
        assert torch.allclose(first,swapped,rtol=1e-5,atol=2e-6)
        yy=target[:23];rr=torch.arange(23,device="cuda")
        weak=-(seg.log_softmax(-1)[rr,:,yy]*weights["segment"][:23]).mean()
        direct=-first.log_softmax(-1)[rr,yy].mean()+.25*weak
        assert torch.allclose(direct,loss_terms(first,seg,yy,weights["segment"][:23],.25))
    rows=[]
    for arm in ARMS:
        for lr in rates:
            for alpha in ([0.] if arm=="sentence" else coeff):
                net.load_state_dict(initial);opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001)
                rand=np.random.default_rng(t+111);orders=hashlib.sha256();tic=time.perf_counter()
                for ep in range(1,max(epochs)+1):
                    ix=rand.permutation(n);orders.update(ix.astype("<i8").tobytes())
                    net.train()
                    for batch in np.array_split(ix,int(np.ceil(n/256))):
                        ids=torch.as_tensor(batch,device="cuda");sent,seg=fused(net,train_x[ids],train_v[ids])
                        opt.zero_grad(set_to_none=True)
                        loss_terms(sent,seg,target[ids],weights[arm][ids],alpha).backward();opt.step()
                    if ep not in epochs:continue
                    net.eval()
                    with torch.no_grad():sc,_=fused(net,val_x,val_v);pred=sc.argmax(-1).cpu().numpy()
                    rows.append(dict(arm=arm,lr=lr,epochs=ep,aux=alpha,validation_MacroF1=macro(va["y"],pred),init_sha256=init_hash,order_sha256=orders.hexdigest(),seconds=time.perf_counter()-tic))
                    if not dev:
                        torch.save(net.state_dict(),dst/f"{arm}.pt")
                        np.savez_compressed(dst/f"val_{arm}.npz",idx=va["idx"],pred=pred)
    frame=pd.DataFrame(rows);frame.to_csv(dst/"validation.csv",index=False)
    assert frame.init_sha256.nunique()==1 and frame.groupby("epochs").order_sha256.nunique().max()==1
    dump(dst/"receipt.json",dict(mask=m,training=t,mode="development" if dev else "final",seconds=time.perf_counter()-start,init=init_hash,params=sum(p.numel() for p in net.parameters()),
          allowed_reads=sorted(opened),training_pack_members=["visible","v","idx","y"],weight_pack_members=["idx","record","segment"],
          denied=blocked,permutation_check=True,loss_check=True,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
if __name__=="__main__":train(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=="dev")

