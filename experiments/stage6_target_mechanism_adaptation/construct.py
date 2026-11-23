"""Trusted partition/mask builder. Test and adaptation labels live only in private artifacts."""
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score,recall_score
from settings import *
def lock():
    files=[P/"STATUS.md",P/"protocol_lock.json",S1/"experiment_v2.py",S1/"official_audio.py",S1/"prepare.py",S1/"official_mp3/features/SUCCESS.json",
           S2/"train.py",S2/"ravdess.py",S3/"protocol.json",S3/"fit.py",S3/"construct.py",S4/"design.py",S4/"score.py",S4/"evaluate.py",S4/"source_audit.json",S4/"protocol.json",S5/"build.py",S5/"protocol.json",*list((S3/"report_zh").glob("*.html")),*list(S4.glob("*.html"))]
    complete=next(p for p in S5.iterdir() if p.is_dir() and (p/"论文证据汇总.csv").is_file())
    files.extend([complete/"protocol.json",*complete.glob("*.html")])
    base4=read(S4/"source_sha256.json");out4=read(S4/"result_sha256.json")
    for ds in SETS:
        g=S3/ds;h=S4/ds
        files.extend([h/"audit/split_ids.csv",h/"evaluation_inputs/truth_final_evaluation_only.csv",h/"evaluation_inputs/locked_test_masks.npz",g/"inputs/val.npz",
                      h/"analysis/repeat_metrics.csv",h/"analysis/cluster_draws.npz",S5/ds/"audit/signal_probabilities.npz",S5/ds/"audit/build.json"])
        for m in M:
            files.extend([h/f"audit/train_{m}.csv.gz",h/f"audit/counts_{m}.npy"])
            for s in T:files.extend([g/f"fits/{m}_{s}_A"/k for k in ["fit.json","head.pt","scale.npz"]]+[h/f"scores/{m}_{s}/A.npz"])
        for s in T:files.extend([hist(ds)/f"fits/{s}/shared_0"/k for k in ["E.pt","scale.npz","choices.json"]]+[h/f"scores/video_{s}.npz"])
    inventory={str(p):hashfile(p) for p in files}
    for p,h in inventory.items():
        pp=Path(p)
        if p in base4:assert base4[p]==h,p
        if pp.is_relative_to(S4) and pp.relative_to(S4).as_posix() in out4:assert h==out4[pp.relative_to(S4).as_posix()],p
    dump(R/"protocol.json",DES);dump(R/"input_sha256.json",inventory)
    dump(R/"design_lock.json",dict(utc=now(),protocol=hashfile(R/"protocol.json"),inputs=hashfile(R/"input_sha256.json"),
         code={p.name:hashfile(p) for p in R.glob("*.py")},python=sys.version,torch=torch.__version__,numpy=np.__version__,cpu=os.environ.get("PROCESSOR_IDENTIFIER"),gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip()))
def prepare(ds):
    locked();tic=time.perf_counter();b=R/ds;b.mkdir()
    for name in ["cal","adapt","private","deploy","source","test","batches"]: (b/name).mkdir()
    g=S3/ds;h=S4/ds;sp=pd.read_csv(h/"audit/split_ids.csv").sort_values("idx")
    assert sp.idx.is_unique and sp.groupby("actor").split.nunique().max()==1
    actors=np.random.default_rng(SPLIT_SEED).permutation(sorted(sp.loc[sp.split=="val","actor"].unique()))
    cal_actors=actors[:len(actors)//2]
    sp["role"]=sp.split.replace({"train":"source_train","test":"final_test","val":"target_adapt"})
    sp.loc[sp.actor.isin(cal_actors),"role"]="source_cal"
    sp.to_csv(b/"roles.csv",index=False)
    assert sp.groupby("actor").role.nunique().max()==1
    with np.load(g/"inputs/val.npz") as z:ids,y,v=z["idx"],z["y"],z["v"]
    val=sp.set_index("idx").loc[ids];assert (val.split=="val").all()
    test=pd.read_csv(h/"evaluation_inputs/truth_final_evaluation_only.csv");assert np.array_equal(test.idx,sp.loc[sp.role=="final_test","idx"])
    np.savez(b/"private/test_truth.npz",idx=test.idx,y=test.y,actor=test.actor)
    cv=val.role.to_numpy()=="source_cal";ad=~cv
    np.savez(b/"private/adapt_truth.npz",idx=ids[ad],y=y[ad],actor=val.actor.to_numpy()[ad])
    vids={}
    for s in T:
        folder=hist(ds)/f"fits/{s}/shared_0"
        with np.load(folder/"scale.npz") as sc:x=(v-sc["vm"])/sc["vst"]
        state=torch.load(folder/"E.pt",weights_only=True,map_location="cpu")
        def video(x):
            return np.maximum(0,x@state["0.weight"].numpy().T+state["0.bias"].numpy())@state["2.weight"].numpy().T+state["2.bias"].numpy()
        vids[str(s)]=video(x)
    np.savez(b/"cal/source.npz",idx=ids[cv],y=y[cv],actor=val.actor.to_numpy()[cv],**{k:v[cv] for k,v in vids.items()})
    np.savez(b/"adapt/video.npz",idx=ids[ad],**{k:v[ad] for k,v in vids.items()})
    ntrain=[]
    for m in M:
        df=pd.read_csv(h/f"audit/train_{m}.csv.gz")
        assert df.idx.is_unique and np.array_equal(np.sort(df.idx),sp.loc[sp.role=="source_train","idx"])
        n=np.bincount(6*df.y+df.start,minlength=36).reshape(6,6)
        assert np.array_equal(n,np.load(h/f"audit/counts_{m}.npy"))
        np.save(b/f"source/n_{m}.npy",n);ntrain.append(n)
    assert all(np.array_equal(n.sum(1),ntrain[0].sum(1)) for n in ntrain)
    np.save(b/"source/class_prior.npy",ntrain[0].sum(1)/ntrain[0].sum())
    lookup={};routing={};opaque=np.random.default_rng(913377)
    with np.load(S5/ds/"audit/signal_probabilities.npz") as en:ei=en["idx"];energy=en["high"]
    conditions=COND+([ENERGY] if ds==SETS[0] else [])
    for ci,c in enumerate(conditions):
        tokens={}
        for role,uid,yy,seeds in [("a",ids[ad],y[ad],AD),("t",test.idx.to_numpy(),test.y.to_numpy(),TEST)]:
            if c==ENERGY:
                ii=np.searchsorted(ei,uid);assert np.array_equal(ei[ii],uid);q=energy[ii]
            else:
                early=np.full(6,.5) if c=="unlink" else (np.r_[[.9]*3,[.1]*3] if c=="keep" else np.r_[[.1]*3,[.9]*3])
                kernel=np.column_stack([early]*3+[1-early]*3)/3;q=kernel[yy]
            target=np.eye(6)[yy].T@q/len(yy)
            np.save(b/f"private/{role}_{c}_expected.npy",target)
            tok=[]
            for j,seed in enumerate(seeds):
                token=opaque.bytes(8).hex();tok.append(token)
                k=mask(q,np.random.default_rng(np.random.SeedSequence([seed,ci])))
                folder=b/("batches" if role=="a" else "test")
                np.savez(folder/f"{token}.npz",idx=uid,start=k)
                lookup[token]=dict(role=role,condition=c,draw=j,seed=seed)
            tokens[role]=tok
        for a in tokens["a"]:routing[a]=tokens["t"]
    dump(b/"private/map.json",lookup);dump(b/"deploy/routes.json",routing)
    dump(b/"role_audit.json",dict(dataset=ds,speakers={k:sorted(v.actor.unique().astype(int).tolist()) for k,v in sp.groupby("role")},
         clips=sp.groupby("role").size().to_dict(),no_overlaps=True,val_history="historical phase2 video grid and fusion selection used entire val; phase3 validation/runs recorded",seconds=time.perf_counter()-tic))
def replay(ds,pairs):
    from evaluate import stats_by_actor,measures
    b=R/ds;h=S4/ds
    with np.load(b/"private/test_truth.npz") as f:y=f["y"];ids=f["idx"]
    idx=np.arange(len(y));old=pd.read_csv(h/"analysis/repeat_metrics.csv").set_index(["assignment","train_seed","method","panel"])
    err=0.;hard=0
    with np.load(h/"evaluation_inputs/locked_test_masks.npz") as bank:
        assert np.array_equal(ids,bank["idx"])
        for m,s in pairs:
            with np.load(h/f"scores/{m}_{s}/A.npz") as z:
                raw=z["A"];fixed=adjust(raw,prior(np.load(b/f"source/n_{m}.npy"),1),1)
                assert np.array_equal(fixed,z["main"]) and np.array_equal(ids,z["idx"])
                for method,sc in [("A",raw),("main",fixed)]:
                    pred=sc.argmax(-1);hard+=np.count_nonzero(pred!=z["pred_"+method])
                    lp=sc.astype(float)-np.logaddexp.reduce(sc.astype(float),axis=-1,keepdims=True)
                    for c in ["six",*COND]:
                        vals=[]
                        for j in range(6 if c=="six" else 8):
                            k=bank[f"{c}_{j}"];sl=lp[k,idx]
                            vals.append(measures(stats_by_actor(y,pred[k,idx],sl,np.exp(sl),np.zeros(len(y),int),1)[0]))
                        err=max(err,float(np.max(abs(np.mean(vals,0)-old.loc[(m,s,method,c),MET].to_numpy(float)))))
    assert hard==0 and err<1e-12
    dump(b/("replay_smoke.json" if len(pairs)==1 else "replay_all.json"),dict(pairs=len(pairs),hard_mismatches=int(hard),max_metric_abs_error=err,utc=now()))
def gate():
    ds=SETS[0];b=R/ds;replay(ds,[(M[0],T[0])]);idsmap=read(b/"private/map.json")
    with np.load(b/"private/test_truth.npz") as f:y=f["y"];uid=f["idx"]
    with np.load(S4/ds/f"scores/{M[0]}_{T[0]}/A.npz") as z:raw=z["A"];fixed=z["main"]
    n=np.load(b/f"source/n_{M[0]}.npy");_,src=source_post(n);r=np.arange(len(y));vals={};raws={}
    for c in COND:
        joint=np.load(b/f"private/t_{c}_expected.npy");off=np.log(joint/joint.sum(0))-np.log(src);scores=[]
        for key,info in idsmap.items():
            if (info["role"],info["condition"])!=("t",c):continue
            with np.load(b/f"test/{key}.npz") as z:k=z["start"];assert np.array_equal(z["idx"],uid)
            scores.append([f1_score(y,z.argmax(1),average="macro") for z in [raw[k,r],fixed[k,r],raw[k,r]+off.T[k]]])
        means=np.mean(scores,0);raws[c]=means.tolist();vals[c]=float(means[2]-means[1])
    passed=vals["keep"]>=.02 and np.mean(list(vals.values()))>=.01 and min(vals["unlink"],vals["reverse"])>=-.02
    dump(R/"oracle_gate.json",dict(utc=now(),model=[M[0],T[0]],order=["raw","fixed","oracle"],macro_f1=raws,delta=vals,passed=bool(passed)))
if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="prepare":prepare(sys.argv[2])
    elif sys.argv[1]=="replay":replay(sys.argv[2],[(m,s) for m in M for s in T])
    else:gate()

