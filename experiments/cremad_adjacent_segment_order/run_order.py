"""Run once in a new directory under the original project. Lock -> smoke pair -> remaining eight -> freeze -> score."""
import time
import os
import subprocess
from order_core import *

def execute(script,*args):
    cmd=[sys.executable,"-B",str(R/script),*map(str,args)]
    start=now();tic=time.perf_counter()
    result=subprocess.run(cmd,cwd=R,capture_output=True,text=True,encoding="utf8",errors="replace")
    entry=dict(utc=start,end=now(),args=cmd,seconds=time.perf_counter()-tic,exit=result.returncode,
               stdout=result.stdout,stderr=result.stderr)
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(entry,ensure_ascii=False)+"\n")
    print(script,*args,"exit",result.returncode,round(entry["seconds"],1),"s",flush=True)
    if result.returncode: raise RuntimeError(result.stderr[-5500:]+result.stdout[-550:])
    if result.stdout: print(result.stdout.strip(),flush=True)

def run():
    if (R/"complete.json").exists():
        raise FileExistsError("Use a fresh result directory to reproduce this completed run.")
    if not (R/"design_lock.json").exists():execute("lock_pairs.py")
    check_code()
    assert (R/"pairs_frozen.json").is_file()
    for m in M:
        for t in T:
            folder=fitpath(m,t)
            if not (folder/"receipt.json").exists():execute("fit_pair.py",m,t)
            stamp=read(folder/"receipt.json")
            assert (stamp["assignment"],stamp["training"])==(m,t)
            a,b=stamp["runs"]
            assert a["init_sha256"]==b["init_sha256"] and a["order_sha256"]==b["order_sha256"]
            if (m,t)==(M[0],T[0]) and not (R/"smoke.json").exists():
                write(R/"smoke.json",dict(utc=now(),first_pair=[m,t],dev_only=True,checks=stamp["checks"],
                                          parameters_each=a["parameters"],no_test_scoring=True,passed=True))
    if not (R/"fits_frozen.json").exists():
        paths=sorted((R/"fits").rglob("*.pt"))
        assert len(paths)==18
        write(R/"fits_frozen.json",dict(utc=now(),files={p.relative_to(R).as_posix():hashfile(p) for p in paths},
                                         nine_matched_pairs=True))
    if not (R/"predictions_frozen.json").exists():
        execute("predict.py")
        files=sorted((R/"predictions").glob("*.npz"));assert len(files)==9
        write(R/"predictions_frozen.json",dict(utc=now(),files={p.name:hashfile(p) for p in files},labels_opened=False))
    if not (R/"analysis/receipt.json").exists():execute("evaluate_order.py")
    execute("report.py")
if __name__=="__main__":run()

