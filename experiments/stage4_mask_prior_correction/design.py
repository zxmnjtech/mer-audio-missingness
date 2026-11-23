"""Frozen fourth-stage definitions. All IDs in score files are opaque integer row IDs."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=next(p for p in ROOT.parents if (p/"STATUS.md").is_file() and (p/"protocol_lock.json").is_file())
S3=PROJECT/"stage3_fixed_mask_assignment"
S2=PROJECT/"stage2_train_access"
S1=PROJECT/"cremad_missing_shift_20261121_r1"
SETS=["CREMA-D","RAVDESS"]
M=[731035,731036,731037]
T=[20260929,20260930,20261001]
C=["ANG","DIS","FEA","HAP","NEU","SAD"]
V={"main":(1,1),"half_strength":(1,.5),"half_alpha":(.5,1),"double_alpha":(2,1)}
METHODS=["A",*V,"E","B"]
PANELS=["six","keep","unlink","reverse"]
METRICS=["MacroF1","UAR",*C,"NLL","Brier"]
DESIGN=dict(datasets=SETS,masks=M,training=T,classes=C,starts=list(range(6)),bins=8,width=3,
    versions=V,temperature=1,formula="z[y] - lambda*log((n[y,m]+alpha)/(n[y]+6*alpha)); retain source label prior",
    primary="main-A / six / MacroF1",key_secondary="main-E / six / MacroF1",references="E independent video; B final reference only",
    selection="all fixed; no training, validation, early stopping, tuning, or test prior estimation",
    draws="score six starts separately then average; each historical supplementary condition average its 8 draws",
    worst="each model and metric within each bootstrap: min(keep,unlink,reverse); max for probability losses",
    drop="keep minus reverse for recognition; reverse minus keep for probability losses; positive means deterioration",
    cluster="10000 paired test-speaker percentile draws, seed 424242, preserve all clips, masks and models; within-pair differences then equal mean of nine",
    probability="multiclass NLL natural log; Brier sum over six squared errors per recording",
    stable="all nine paired differences positive AND lower speaker CI > 0; assessed separately for each corpus",
    rare="observed train cell <10 clips incl zero; diagnostic grouping by true class and actual test start, no exclusions",
    secondary="nominal 95% intervals, exploratory; no familywise adjustment",
    complete="complete inputs have no mask start, outside this question",
    data_scope="Both corpora informed design. CREMA-D exploratory, RAVDESS locked follow-up on previously used dataset.")
def hist(ds):
    assert ds in SETS
    return S2 if ds==SETS[0] else S2/"ravdess_locked"
def hashfile(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def dump(p,data):
    with p.open("x",encoding="utf8") as f: json.dump(data,f,ensure_ascii=False,indent=2)
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def now():
    return datetime.now(timezone.utc).isoformat()
def pair(ds,m,s):
    return ROOT/ds/"scores"/f"{m}_{s}"
def prior(n,alpha):
    return (n+alpha)/(n.sum(1,keepdims=True)+6*alpha)
def adjust(z,q,strength):
    assert z.ndim==3 and z.shape[0]==6 and z.shape[2]==6 and q.shape==(6,6)
    return z.astype(np.float64)-strength*np.log(q.T)[:,None,:]
def prob(z):
    shift=z.astype(np.float64)-z.max(axis=-1,keepdims=True)
    exp=np.exp(shift)
    return exp/exp.sum(axis=-1,keepdims=True)

