"""Run a fresh timestamped revision under stage5_scope_validation."""
import subprocess,time
from scope import *
def call(name,*args):
    cmd=[sys.executable,"-B",str(R/name),*map(str,args)];tic=time.perf_counter();started=now()
    p=subprocess.run(cmd,cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf8",errors="replace")
    rec=dict(utc=started,command=subprocess.list2cmdline(cmd),seconds=time.perf_counter()-tic,returncode=p.returncode,output=p.stdout)
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    if p.returncode:raise RuntimeError(p.stdout)
    print(name,*args,round(rec["seconds"],2),flush=True)
def seal(ds,phase):
    path=R/ds/"scores"
    files={p.name:hashfile(p) for p in sorted(path.glob("*.npz"))}
    assert len(files)==(5 if phase=="smoke" else 39)
    refs={str(p):hashfile(p) for p in sorted((S4/ds/"scores").glob("video_*.npz"))}
    assert len(refs)==3
    dump(R/ds/(phase+"_frozen.json"),dict(utc=now(),files=files,video_reference=refs))
def verify(ds,phase):
    seal=read(R/ds/(phase+"_frozen.json"))
    assert all(hashfile(R/ds/"scores"/name)==v for name,v in seal["files"].items())
    assert all(hashfile(Path(k))==v for k,v in seal["video_reference"].items())
if __name__=="__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",PYTHONIOENCODING="utf8")
    mode=sys.argv[1]
    if mode=="lock":call("audit_inputs.py","lock");sys.exit()
    lock=read(R/"lock.json")
    assert hashfile(R/"protocol.json")==lock["protocol"] and hashfile(R/"inputs_sha256.json")==lock["source_inventory"]
    assert all(hashfile(R/k)==h for k,h in lock["code"].items())
    if mode=="smoke":
        ds=SETS[0];call("audit_inputs.py","counts",ds)
        for arm in ["A","B","video_linear","S","P"]:call("train_scope.py",ds,arm,M[0],T[0])
        call("infer.py",ds,"smoke");seal(ds,"smoke");verify(ds,"smoke");call("check_results.py",ds,"smoke")
    elif mode=="grid":
        assert read(R/SETS[0]/"smoke_pass.json")["pairs"]==1
        verify(SETS[0],"smoke")
        for ds in SETS:
            if ds!=SETS[0]:call("audit_inputs.py","counts",ds)
            call("audit_inputs.py","reuse",ds);call("infer.py",ds,"grid");seal(ds,"grid")
        for ds in SETS:
            verify(ds,"grid");call("analysis.py",ds);call("check_results.py",ds,"full")
    else:raise ValueError(mode)

