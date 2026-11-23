"""Separate privileged-oracle and unlabelled prediction processes. No access to test labels while scoring."""
from settings import *
def dispatch(ds):
    b=R/ds;mp=read(b/"private/map.json")
    jobs={a:([[M[0],T[0]]] if v["condition"]==ENERGY else [[m,t] for m in M for t in T]) for a,v in mp.items() if v["role"]=="a"}
    dump(b/"deploy/jobs.json",jobs)
def score(ds,oracle):
    b=R/ds;out=b/("oracle_predictions" if oracle else "predictions");out.mkdir()
    jobs=read(b/"deploy/jobs.json");routes=read(b/"deploy/routes.json");check=S4/ds/"scores"
    files=[b/f"source/n_{m}.npy" for m in M]+list((b/"test").glob("*.npz"))
    files +=[check/f"{m}_{t}/A.npz" for m in M for t in T]+[check/f"video_{t}.npz" for t in T]
    if oracle:
        mp=read(b/"private/map.json");files+=list((b/"private").glob("t_*_expected.npy"))
    else:files+=list((b/"estimates").glob("*.npz"))
    if not oracle:seen=guard(files,out)
    else:seen=set()
    allhash={};caps=[]
    for m in M:
        n=np.load(b/f"source/n_{m}.npy");pi,src=source_post(n)
        for t in T:
            with np.load(check/f"{m}_{t}/A.npz") as z:raw=z["A"];fixed=z["main"];ids=z["idx"]
            with np.load(check/f"video_{t}.npz") as z:video=z["E"];assert np.array_equal(z["idx"],ids)
            assert np.array_equal(fixed,adjust(raw,prior(n,1),1))
            at=np.arange(len(ids))
            for a,pairs in jobs.items():
                if [m,t] not in pairs:continue
                outputs={};rows={}
                if oracle:
                    c=mp[a]["condition"];joint=np.load(b/f"private/t_{c}_expected.npy")
                    rows["oracle"]=np.log(joint/joint.sum(0))-np.log(src)
                else:
                    for name in ["bbse","ridge"]:
                        with np.load(b/f"estimates/{a}_{t}_{name}.npz") as z:
                            lr=np.log(z["conditional"])-np.log(src)
                            bounded=np.clip(lr,-np.log(20),np.log(20))
                            forced=(z["column_n"]==0)|bool(z["fallback"])
                            bounded[:,forced]=(np.log(pi[:,None])-np.log(src))[:,forced]
                            caps.append(dict(m=m,t=t,batch=a,method=name,capped=int(np.count_nonzero(abs(lr[:,~forced])>np.log(20))),fallback=bool(z["fallback"])))
                            rows[name]=bounded
                for name,offset in rows.items():outputs["offset_"+name]=offset
                for j,tok in enumerate(routes[a]):
                    with np.load(b/f"test/{tok}.npz") as z:k=z["start"];assert np.array_equal(z["idx"],ids)
                    vals={nm:raw[k,at]+v.T[k] for nm,v in rows.items()}
                    if not oracle:vals.update(raw=raw[k,at],fixed=fixed[k,at],video=video)
                    for nm,val in vals.items():outputs.setdefault("pred_"+nm,[]).append(val.argmax(1).astype("i1"))
                fn=out/f"{a}_{m}_{t}.npz"
                np.savez_compressed(fn,idx=ids,test_tokens=routes[a],**outputs)
                allhash[fn.name]=hashfile(fn) if oracle else None
    # Independent supervisor seals actual files outside this read-restricted process.
    dump(out/"receipt.json",dict(utc=now(),files=list(allhash),reads=sorted(seen),clipping=caps,device="CPU",vram=None))
if __name__=="__main__":
    if sys.argv[1]=="dispatch":dispatch(sys.argv[2])
    else:score(sys.argv[2],sys.argv[1]=="oracle")

