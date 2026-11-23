"""Stage 3 paths, fixed design and audit utilities."""
import hashlib,json
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent
PROJECT=next(p for p in R.parents if (p/"STATUS.md").exists() and (p/"protocol_lock.json").exists())
S2=PROJECT/"stage2_train_access"
S1=PROJECT/"cremad_missing_shift_20261121_r1"
MASKS=[731035,731036,731037]
SEEDS=[20260929,20260930,20261001]
SETS=["CREMA-D","RAVDESS"]
LABELS=["ANG","DIS","FEA","HAP","NEU","SAD"]
PANELS=["six","keep","unlink","reverse","complete"]
def old(ds):
    assert ds in SETS
    return S2 if ds=="CREMA-D" else S2/"ravdess_locked"
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(path,obj):
    with path.open("x",encoding="utf8") as f: json.dump(obj,f,indent=2,ensure_ascii=False)
def read(path):
    return json.loads(path.read_text(encoding="utf8"))
def runpath(ds,m,s,arm):
    return R/ds/"fits"/f"{m}_{s}_{arm}"
def gap(starts):
    return (np.arange(8)>=starts[:,None]) & (np.arange(8)<starts[:,None]+3)
