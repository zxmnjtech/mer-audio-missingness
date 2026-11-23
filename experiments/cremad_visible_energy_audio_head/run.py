"""Run inside a fresh sibling result directory under the historical project."""
from experiment import *
import subprocess

def call(script,*arg):
    cmd=[sys.executable,"-B",str(R/script),*map(str,arg)]
    start=now();tic=time.perf_counter()
    res=subprocess.run(cmd,cwd=R,capture_output=True,text=True,encoding="utf8",errors="replace")
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(start=start,command=cmd,seconds=time.perf_counter()-tic,exit=res.returncode,stdout=res.stdout,stderr=res.stderr),ensure_ascii=False)+"\n")
    print(script,*arg,"exit",res.returncode,flush=True)
    if res.returncode:raise RuntimeError(res.stderr[-4500:])
    if res.stdout:print(res.stdout.strip(),flush=True)

def main():
    if (R/"analysis/receipt.json").exists():raise FileExistsError("Use a new directory for a new experiment.")
    if not (R/"design_lock.json").exists():call("experiment.py","lock")
    for m in M:
        for t in T:
            if not (folder(m,t)/"receipt.json").exists():call("experiment.py",m,t)
    if not (R/"fits_frozen.json").exists():
        pts=sorted((R/"fits").rglob("*.pt"));assert len(pts)==18
        save(R/"fits_frozen.json",dict(utc=now(),files={p.relative_to(R).as_posix():hashfile(p) for p in pts}))
    if not (R/"predictions_frozen.json").exists():
        call("infer_voice.py")
        pts=sorted((R/"predictions").glob("*.npz"));assert len(pts)==9
        save(R/"predictions_frozen.json",dict(utc=now(),files={p.name:hashfile(p) for p in pts}))
    call("eval_prosody.py")
if __name__=="__main__":main()

