"""Lock analysis; fit from physically restricted packs; check masks and freeze checkpoints."""
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from design import R, SEEDS, read, sha, now, dump

METHODS=("B100","B0","M0","E")
CONTRASTS=(("B100","B0"),("M0","B0"),("B100","E"),("B0","E"),("M0","E"))
ROLES={"B100":"Full access, uniform redraw, delete 3",
       "B0":"Permanently fixed three-bin gap, development-selected additional budget",
       "M0":"Full access, uniform redraw, B0-matched number of deleted bins per clip/epoch",
       "E":"Independent complete video head"}
def freeze_analysis():
    p=R/"analysis_lock.json"
    scripts=[R/(k+".py") for k in ["design","construct","train","pipeline","infer","score"]]
    sources=[*scripts,R/"design_lock.json",R/"protocol.json",R/"prior_use.json",R/"split.csv",
             R/"construction/split_lock.json",R/"construction/deliveries.json",R/"trusted_features/SUCCESS.json"]
    hashes={str(x.relative_to(R)):sha(x) for x in sources}
    if p.exists():
        assert read(p)["input_sha256"]==hashes
        return
    assert not (R/"fits").exists() and not (R/"predictions").exists()
    dump(p,dict(utc=now(),methods=ROLES,contrasts=CONTRASTS,primary="B100 minus B0; all 3 signs positive and lower 95% endpoint >2 pp",
                scoring="ONLY reverse, eight locked common draws, score six-class Macro-F1 separately per draw; arithmetic mean over draws, then equally over three preassigned seeds. Full access is an access grant, never a clean test input.",
                precedence="design_lock and this analysis lock specify external test. Stale CREMA/RAV test text, unused caps/eta in inherited training defaults are inapplicable here.",
                uncertainty="Paired percentile cluster bootstrap, six test speakers with replacement, all their clips and mask versions; seed 424242, 10000 draws; fixed six-class ontology and zero for a zero denominator. Secondary intervals unadjusted.",
                matching="M0 and B0 match the deletion count in every corresponding epoch and recording, with potentially different removed content; validation early-stopping may choose different epochs. At zero budget B100=M0.",
                label_policy="New test labels used only to construct the synthetic reverse schedule and after prediction freeze to score; no label is input to the inference program.",
                input_sha256=hashes))
def commands(args):
    import sys
    dest=R/"commands.jsonl"
    cmd=[sys.executable,"-B",*map(str,args)]
    start=now();tic=time.perf_counter()
    proc=subprocess.run(cmd,capture_output=True,encoding="utf8",errors="replace",cwd=R)
    with dest.open("a",encoding="utf8") as stream:
        import json
        stream.write(json.dumps(dict(start_utc=start,end_utc=now(),args=cmd,cwd=str(R),seconds=time.perf_counter()-tic,
                                     code=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))+"\n")
    print(Path(str(args[0])).name,*args[1:],"exit",proc.returncode,"seconds",round(time.perf_counter()-tic,1),flush=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-4000:]+"\n"+proc.stdout[-1000:])
def train(seed,pct,kind,*other):
    out=R/f"fits/{seed}/{kind}_{pct}"
    if (out/"run.json").exists():
        assert (out/"choices.json").is_file() and read(out/"run.json")["seed"]==seed
        return
    commands([R/"train.py",seed,pct,kind,*other])
def get_heads(seed):
    path=R/"fits"/str(seed)
    choice=read(path/"B_0/choices.json")["B"]
    b=("shared_0","A") if "ref" in choice else ("B_0","B")
    m=("B_100","B") if choice["param"]==0 else ("matched_0","M")
    return dict(B100=("B_100","B"),B0=b,M0=m,E=("shared_0","E"))
def train_all():
    freeze_analysis()
    if (R/"training_frozen.json").exists():
        assert all(sha(R/k)==v for k,v in read(R/"training_frozen.json")["sha256"].items())
        return
    locks=read(R/"construction/deliveries.json")["hashes"]
    for name,h in locks.items():
        if name.startswith("data/"):assert sha(R/name)==h
    with np.load(R/"data/0/train.npz") as z:
        idx=z["idx"];init=z["start"]
        assert not z["access"].any()
    with np.load(R/"data/100/train.npz") as z:
        assert np.array_equal(z["idx"],idx) and np.array_equal(init,z["start"]) and z["access"].all()
    with np.load(R/"data/0/val.npz") as a,np.load(R/"data/100/val.npz") as b:
        assert all(np.array_equal(a[k],b[k]) for k in a.files) and not a["access"].any()
    checks={};paths=[]
    for seed in SEEDS:
        train(seed,0,"shared");train(seed,0,"B");train(seed,100,"B")
        path=R/"fits"/str(seed)
        choice=read(path/"B_0/choices.json")["B"];budget=choice["param"]
        if budget:train(seed,0,"matched",budget)
        heads=get_heads(seed)
        with np.load(path/"B_0/masks.npz") as z:
            assert np.array_equal(z["idx"],idx)
            base0=z["base"];f0=z["final"];ex=z["extra"]
        initial=((1<<init)*7)[None,:]
        assert (base0==initial).all() and ((f0&initial)==initial).all()
        assert ((ex&base0)==0).all() and np.array_equal(ex|base0,f0)
        assert ((ex.astype("int32")&(ex.astype("int32")-1))==0).all()
        with np.load(path/"B_100/masks.npz") as z:
            assert np.array_equal(z["idx"],idx) and not z["extra"].any()
            b100=z["base"];assert np.array_equal(b100,z["final"])
        mf=path/("matched_0" if budget else "B_100")/"masks.npz"
        counts=np.array([int(k).bit_count() for k in range(256)]) if hasattr(int,"bit_count") else np.array([bin(k).count("1") for k in range(256)])
        with np.load(mf) as z:
            assert np.array_equal(z["idx"],idx) and np.array_equal(z["base"],b100)
            assert np.array_equal(counts[z["extra"]],counts[ex]) and np.array_equal(counts[z["final"]],counts[f0])
        assert np.all(counts[b100]==3)
        folders=list(path.glob("*"))
        with np.load(path/"shared_0/scale.npz") as root:
            for folder in folders:
                with np.load(folder/"scale.npz") as s:assert all(np.array_equal(root[k],s[k]) for k in root.files)
        for folder in folders:
            run=read(folder/"run.json")
            assert sum(i[0]=="deny" for i in run["reads"])>=4 and min(run["val_ESS"])>0
            granted=str((R/"data"/("100" if folder.name in ["matched_0","B_100"] else "0")).resolve())
            actual=[s for a,s in run["reads"] if a=="permit" and s.endswith(".npz")]
            assert len(actual)==2 and all(str(Path(q).parent)==granted for q in actual)
            paths.extend(p for p in folder.iterdir() if p.is_file())
        checks[str(seed)]=dict(budget=float(budget),M0_reuses_B100=not bool(budget),epochs_checked=len(f0),
            clip_epochs=int(f0.size),B0_M0_identical_deletion_count_each_clip_epoch=True,
            mean_deleted_bins_B0=float(counts[f0].mean()),mean_deleted_bins_M0=float(counts[f0].mean()),
            mean_deleted_bins_B100=3,redraw_changes_initial_fraction=float((b100!=initial).mean()),
            heads={k:list(v) for k,v in heads.items()},initial_gap_preserved_for_every_B0=True,
            validation_packs_physically_identical=True,all_training_scalers_identical=True)
    dump(R/"training_frozen.json",dict(utc=now(),checks=checks,sha256={p.relative_to(R).as_posix():sha(p) for p in paths}))
if __name__=="__main__":train_all()
