import subprocess,time
from concurrent.futures import ThreadPoolExecutor
from scope import *

def call(script,*args):
    cmd=[sys.executable,"-B",str(R/script),*map(str,args)];start=now();tic=time.perf_counter()
    proc=subprocess.run(cmd,cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace")
    row=dict(utc=start,command=subprocess.list2cmdline(cmd),seconds=time.perf_counter()-tic,returncode=proc.returncode,output=proc.stdout)
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    if proc.returncode:raise RuntimeError(proc.stdout)
    print(script,*args,round(row["seconds"],2),flush=True)
def checklock():
    lock=read(R/"lock.json");assert all(hashfile(R/k)==v for k,v in lock["code"].items())
    assert hashfile(R/"protocol.json")==lock["protocol"] and hashfile(R/"input_sha256.json")==lock["input_inventory"]
def fit_check(ds):
    for m in M:
        for s in T:
            for arms in [["A","B"],["S","P"]]:
                a,b=[read(destination(ds,arm,m,s)/"fit.json") for arm in arms]
                for key in ["init_hash","train_index","val_index","parameters"]:assert a[key]==b[key],key
                assert [(c["lr"],c["epochs"],c["order"]) for c in a["grid"]]==[(c["lr"],c["epochs"],c["order"]) for c in b["grid"]]
    assert len(list((R/ds/"fits").glob("*/fit.json")))==39
if __name__=="__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",PYTHONIOENCODING="utf8")
    mode=sys.argv[1]
    if mode=="lock":call("build.py","lock")
    elif mode=="construct":
        checklock()
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda ds:call("build.py",ds),SETS))
    elif mode=="train":
        checklock()
        for ds in SETS:
            for arm in ["video_linear","A","B","S","P"]:
                for m in (M[:1] if arm=="video_linear" else M):
                    call("train_scope.py",ds,arm,m)
            fit_check(ds)
        dump(R/"training_complete.json",dict(utc=now(),fits=78,selected_linear_heads=42,mlp_fits=36,tests_opened_by_train=False))
    elif mode=="test":
        checklock();assert read(R/"training_complete.json")["fits"]==78
        for ds in SETS:call("infer.py",ds)
        for ds in SETS:call("analysis.py",ds)
    else:raise ValueError(mode)

