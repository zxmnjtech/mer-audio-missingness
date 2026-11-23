"""Run immutable stages sequentially; endpoint receipts gate subsequent jobs."""
import json,sys,time,subprocess,hashlib
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent
seeds=json.loads((R/"protocol.json").read_text())["seeds"]
def call(script,*args):
    cmd=[sys.executable,"-B",str(R/script),*map(str,args)]
    start=time.perf_counter()
    p=subprocess.run(cmd,capture_output=True,text=True,errors="replace")
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(command=cmd,code=p.returncode,seconds=time.perf_counter()-start,stdout=p.stdout,stderr=p.stderr))+"\n")
    if p.returncode:
        raise RuntimeError(p.stderr)

def train(s,p,method,*args):
    call("train.py",s,p,method,*args)

def eval_(s,p,method):
    call("evaluate.py",s,method,p)

def verify(s,p):
    folder=R/"fits"/str(s)/f"B_{p}"
    rec=json.loads((folder/"run.json").read_text())
    assert sum(x[0]=="deny" for x in rec["reads"])==4
    with np.load(R/"data"/str(p)/"train.npz") as z,np.load(folder/"masks.npz") as m:
        assert np.array_equal(z["idx"],m["idx"])
        initial=(np.arange(8)>=z["start"][:,None])&(np.arange(8)<z["start"][:,None]+3)
        absent=~z["access"]
        final=np.unpackbits(m["final"][:,:,None],axis=2,bitorder="little").astype(bool)
        extra=np.unpackbits(m["extra"][:,:,None],axis=2,bitorder="little").astype(bool)
        base=np.unpackbits(m["base"][:,:,None],axis=2,bitorder="little").astype(bool)
        assert (final==(extra|base)).all() and not (extra&base).any()
        assert (base.sum(2)==3).all() and (extra.sum(2)<=1).all()
        assert (base[:,absent]==initial[absent]).all() and not extra[:,~absent].any()
        assert not np.any(z["a"][initial&absent[:,None]])
    ev=json.loads((R/"evaluation"/str(s)/f"B_{p}"/"audit.json").read_text())
    assert ev["n"]==1456 and 0<ev["first_draw_F1"]["B"]<1

def main(stage):
    if stage=="endpoints":
        assert (R/"construction/verified.json").exists()
        files=["protocol.json","train.py","evaluate.py","build.py","run.py"]
        (R/"lock.json").write_text(json.dumps({k:hashlib.sha256((R/k).read_bytes()).hexdigest() for k in files},indent=2))
        s=seeds[0]
        eval_(s,0,"prior")
        eval_(s,0,"shared")
        for p in [0,100]:
            train(s,p,"B")
            eval_(s,p,"B")
            verify(s,p)
        (R/"endpoints_passed.json").write_text(json.dumps(dict(seed=s,verified=[0,100],test_clips=1456)))
    else:
        assert (R/"endpoints_passed.json").exists()
        for k,h in json.loads((R/"lock.json").read_text()).items():
            assert hashlib.sha256((R/k).read_bytes()).hexdigest()==h
        with np.load(R/"data/25/train.npz") as z:
            np.save(R/"data/25/train_grants.npy",z["access"])
        for s in seeds:
            if s!=seeds[0]:
                train(s,0,"shared")
                eval_(s,0,"shared")
                eval_(s,0,"prior")
            for p in ([25] if s==seeds[0] else [0,100,25]):
                train(s,p,"B")
                eval_(s,p,"B")
                verify(s,p)
            for p in [0,25]:
                choice=json.loads((R/"fits"/str(s)/f"B_{p}/choices.json").read_text())["B"]
                if choice["param"]>0:
                    train(s,p,"matched",choice["param"])
                    eval_(s,p,"matched")
                    folder=R/"fits"/str(s)
                    with np.load(folder/f"B_{p}"/"masks.npz") as arm,np.load(folder/f"matched_{p}"/"masks.npz") as ctl:
                        count=np.array([int(i).bit_count() for i in range(256)])
                        e=min(choice["epoch"],json.loads((folder/f"matched_{p}/choices.json").read_text())["M"]["epoch"])
                        assert np.array_equal(count[arm["final"]],count[ctl["final"]])
        (R/"training_complete.json").write_text(json.dumps(dict(seeds=seeds,ratios=[0,25,100])))

if __name__=="__main__":
    main(sys.argv[1])
