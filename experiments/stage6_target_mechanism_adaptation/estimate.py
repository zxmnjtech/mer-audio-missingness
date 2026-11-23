"""Blind moment estimators. A target batch is identified by an opaque string only."""
from itertools import combinations
from functools import lru_cache
import pandas as pd
from settings import *
def confusion(y,h):
    cells=np.bincount(6*h.astype(int)+y,minlength=36).reshape(6,6)
    return cells/np.maximum(cells.sum(0),1),cells
@lru_cache(maxsize=96)
def faces(key,lam):
    c=np.frombuffer(key,dtype=np.float64).reshape(6,6);h=c.T@c+lam*np.eye(6);out=[]
    for k in range(1,7):
        for subset in combinations(range(6),k):
            ix=np.array(subset)
            mat=np.block([[h[np.ix_(ix,ix)],np.ones((k,1))],[np.ones((1,k)),np.zeros((1,1))]])
            out.append((ix,np.linalg.pinv(mat,rcond=1e-12)[:k]))
    return out
def fit(c,h,m,pi,lam,nclass):
    counts=np.bincount(6*h.astype(int)+m,minlength=36).reshape(6,6)
    n=counts.sum(0);p=n/n.sum();B=counts/n.sum();obs=counts/np.maximum(n,1)
    # Scale each column to conditional probabilities, then multiply by observed p(m);
    # this is equivalent to a joint Frobenius loss with separable column constraints.
    g=c.T@obs+lam*pi[:,None];best=np.full(6,np.inf);u=np.tile(pi[:,None],(1,6))
    fallback=bool(min(nclass)==0 or (np.linalg.matrix_rank(c)<6 and lam==0))
    if not fallback:
        for ix,A in faces(np.ascontiguousarray(c,dtype=np.float64).tobytes(),lam):
            part=A@np.vstack((g[ix],np.ones(6)))
            cand=np.zeros((6,6));cand[ix]=part
            losses=((c@cand-obs)**2).sum(0)+lam*((cand-pi[:,None])**2).sum(0)
            valid=(part.min(0)>=-1e-9)&(losses<best)
            u[:,valid]=cand[:,valid];best[valid]=losses[valid]
        fallback=bool(not np.isfinite(best).all())
    if fallback:u[:]=pi[:,None]
    u=np.maximum(u,0);u/=u.sum(0);u[:,n==0]=pi[:,None]
    joint=u*p;reg=(n*u+.5)/(n+3)
    reg[:,n==0]=pi[:,None]
    if fallback:reg[:]=pi[:,None]
    assert np.allclose(joint.sum(0),p) and abs(joint.sum()-1)<1e-12
    return dict(U=joint,conditional=reg,B=B,column_n=n,video_cells=counts,observed=p,
                residual=float(np.linalg.norm(c@joint-B)),mass_error=float(abs(joint.sum()-1)),
                column_error=float(np.max(abs(joint.sum(0)-p))),fallback=fallback,empty_columns=int((n==0).sum()))
def tuning():
    b=R/SETS[0];src=b/"cal/source.npz";pfile=b/"source/class_prior.npy";out=R/"tuning";out.mkdir()
    seen=guard([src,pfile],out)
    z=np.load(src);pi=np.load(pfile);y=z["y"];actors=z["actor"]
    groups=np.array_split(np.random.default_rng(60916).permutation(np.unique(actors)),3)
    rows=[]
    for t in T:
        h=z[str(t)].argmax(1)
        for i in range(3):
            ca,ad,ev=[np.isin(actors,groups[(i+j)%3]) for j in range(3)]
            c,cells=confusion(y[ca],h[ca])
            for j in range(8):
                rng=np.random.default_rng(np.random.SeedSequence([71613,i,j]))
                q=rng.dirichlet(np.full(6,[.4,1.5][j%2]),size=6)
                m=mask(q[y],rng)
                for lam in [.001,.01,.1,1.]:
                    mod=fit(c,h[ad],m[ad],pi,lam,cells.sum(0))
                    loss=-np.log(mod["conditional"][y[ev],m[ev]]).mean()
                    rows.append(dict(train_seed=t,fold=i,scenario=j,ridge=lam,heldout_class_NLL=loss,fallback=mod["fallback"]))
    tab=pd.DataFrame(rows);tab.to_csv(out/"source_cv.csv",index=False)
    losses=tab.groupby("ridge").heldout_class_NLL.mean()
    lam=min(losses.index,key=lambda k:(losses[k],-k))
    dump(out/"locked_choice.json",dict(utc=now(),ridge=lam,source_only_paths=sorted(seen),fold_actors=[v.tolist() for v in groups],NLL={str(k):v for k,v in losses.items()}))
def estimate(ds):
    b=R/ds;out=b/"estimates";out.mkdir()
    choice=R/"tuning/locked_choice.json";src=b/"cal/source.npz";ad=b/"adapt/video.npz";pfile=b/"source/class_prior.npy"
    jobs=b/"deploy/jobs.json"
    packets=sorted((b/"batches").glob("*.npz"));seen=guard([src,ad,pfile,choice,jobs,*packets],out)
    tasks=read(jobs)
    source=np.load(src);target=np.load(ad);pi=np.load(pfile);lam=read(choice)["ridge"]
    rows=[]
    for t in T:
        c,counts=confusion(source["y"],source[str(t)].argmax(1))
        sv=np.linalg.svd(c,compute_uv=False);rank=np.linalg.matrix_rank(c)
        np.savez(out/f"C_{t}.npz",C=c,counts=counts,singular_values=sv,rank=rank,condition=np.linalg.cond(c),n_class=counts.sum(0))
        for f in packets:
            if not any(pair[1]==t for pair in tasks[f.stem]):continue
            z=np.load(f);assert np.array_equal(z["idx"],target["idx"]) and np.unique(z["idx"]).size==len(z["idx"])
            for name,strength in [("bbse",0.),("ridge",lam)]:
                mod=fit(c,target[str(t)].argmax(1),z["start"],pi,strength,counts.sum(0))
                np.savez(out/f"{f.stem}_{t}_{name}.npz",**mod)
                rows.append(dict(token=f.stem,training=t,method=name,ridge=strength,rank=rank,condition=np.linalg.cond(c),
                                 **{k:mod[k] for k in ["residual","mass_error","column_error","fallback","empty_columns"]}))
    pd.DataFrame(rows).to_csv(out/"solver.csv",index=False)
    dump(out/"permissions.json",dict(read=sorted(seen),forbidden_probes=3))
if __name__=="__main__":
    if sys.argv[1]=="tune":tuning()
    else:estimate(sys.argv[1])

