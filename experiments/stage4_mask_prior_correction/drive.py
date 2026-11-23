"""Run in a new directory within the original project. Derivative inputs and outputs never replace history."""
import subprocess,time,os
from design import *
def call(file,*args):
    cmd=[sys.executable,"-B",str(ROOT/file),*map(str,args)]
    tic=time.perf_counter();utc=now()
    p=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace")
    log=dict(start_utc=utc,command=subprocess.list2cmdline(cmd),seconds=time.perf_counter()-tic,returncode=p.returncode,output=p.stdout)
    with (ROOT/"commands.jsonl").open("a",encoding="utf8") as f: f.write(json.dumps(log,ensure_ascii=False)+"\n")
    if p.returncode: raise RuntimeError(p.stdout)
    print(file,*args,round(log["seconds"],2),flush=True)
if __name__=="__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",PYTHONIOENCODING="utf8")
    mode=sys.argv[1]
    if mode=="lock":
        call("prepare_inputs.py","lock")
    else:
        lock=read(ROOT/"lock.json")
        assert all(hashfile(ROOT/k)==h for k,h in lock["code"].items())
        assert hashfile(ROOT/"protocol.json")==lock["protocol_sha256"]
        if mode=="smoke":
            call("prepare_inputs.py",SETS[0])
            for worker in ["A","reference"]: call("score.py",SETS[0],M[0],T[0],worker)
            call("evaluate.py","smoke")
        elif mode=="grid":
            assert (ROOT/"smoke_pass.json").is_file()
            for ds in SETS:
                if ds!=SETS[0]: call("prepare_inputs.py",ds)
                for m in M:
                    for s in T:
                        if (ds,m,s)==(SETS[0],M[0],T[0]): continue
                        call("score.py",ds,m,s,"A")
                # Frozen B/E checkpoints are replayed for final comparison only.
                for m in M:
                    for s in T:
                        if (ds,m,s)==(SETS[0],M[0],T[0]): continue
                        call("score.py",ds,m,s,"reference")
                call("evaluate.py",ds)
        else: raise ValueError(mode)

