"""Score four gap policies from unreduced, anonymous speaker-level count data."""
import csv
import hashlib
import itertools
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

BASE = Path(__file__).resolve().parent
ARMS = ("FC","FB","RB","RC")
PAIRS = list(itertools.product((731035,731036,731037),(20260929,20260930,20261001)))
METRICS = ("MacroF1","UAR")
CONTRASTS = {
    "RC-FC":(-1,0,0,1), "RB-FB":(0,-1,1,0), "FB-FC":(-1,1,0,0),
    "RB-RC":(0,0,1,-1), "(RC-FC)-(RB-FB)":(-1,1,-1,1),
}


def rates(counts):
    tp, actual, predicted = np.split(counts, 3, axis=-1)
    def divide(num, den):
        return np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den!=0)
    return 100*np.stack([divide(2*tp,actual+predicted).mean(-1), divide(tp,actual).mean(-1)],axis=-1)


def writer(name,rows):
    with (BASE/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def records(name):
    with (BASE/name).open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify(reference,rows,keys,values):
    expected = {tuple(r[n] for n in keys):[float(r[v]) for v in values] for r in records(reference)}
    assert len(rows)==len(expected)
    for row in rows:
        actual = [row[v] for v in values]
        np.testing.assert_allclose(actual,expected.pop(tuple(str(row[n]) for n in keys)),atol=1e-9,rtol=0)
    assert not expected


def main():
    f=BASE/"counts.npz"
    assert hashlib.sha256(f.read_bytes()).hexdigest()==(BASE/"counts.sha256").read_text().strip()
    scores, by_fit, arm_scores = [], [], []
    with np.load(f,allow_pickle=False) as data:
        for corpus,k,n in (("CREMA-D",18,1456),("RAVDESS",8,352)):
            draws=np.random.default_rng(424242).integers(k,size=(10000,k))
            weights=np.array([np.bincount(d,minlength=k) for d in draws],dtype=float)
            for panel,views in (("six",6),("keep",8),("unlink",8),("reverse",8)):
                cnt=data[corpus+"_"+panel]
                assert cnt.shape==(k,9,4,views,18) and (cnt>=0).all()
                assert (cnt[...,6:12].sum(axis=(0,4))==n).all()
                point=rates(cnt.sum(0)).mean(axis=2)
                boot=np.zeros((len(weights),4,2))
                for pair,arm in itertools.product(range(9),range(4)):
                    flat=cnt[:,pair,arm].reshape(k,-1).astype(float)
                    for off in range(0,len(weights),256):
                        w=weights[off:off+256]
                        tally=(w@flat).reshape(len(w),views,18)
                        boot[off:off+len(w),arm]+=rates(tally).mean(1)/9
                for t,metric in enumerate(METRICS):
                    base=dict(dataset=corpus,panel=panel,metric=metric)
                    for a,arm in enumerate(ARMS):
                        lo,hi=np.percentile(boot[:,a,t],(2.5,97.5))
                        arm_scores.append(dict(**base,arm=arm,score_pct=point[:,a,t].mean(),lo95_pct=lo,hi95_pct=hi))
                    for name,v in CONTRASTS.items():
                        delta=point[:,:,t]@v
                        lo,hi=np.percentile(boot[:,:,t]@v,(2.5,97.5))
                        scores.append(dict(**base,contrast=name,delta_pp=delta.mean(),lo95_pp=lo,hi95_pp=hi))
                        for i,(m,s) in enumerate(PAIRS):
                            by_fit.append(dict(**base,contrast=name,assignment=m,training_seed=s,delta_pp=delta[i]))
    keys=("dataset","panel","metric")
    verify("reference_contrasts.csv",scores,(*keys,"contrast"),("delta_pp","lo95_pp","hi95_pp"))
    verify("reference_arms.csv",arm_scores,(*keys,"arm"),("score_pct","lo95_pct","hi95_pct"))
    verify("reference_fits.csv",by_fit,(*keys,"contrast","assignment","training_seed"),("delta_pp",))
    for name,rows in (("recalculated_contrasts.csv",scores),("recalculated_arms.csv",arm_scores),("recalculated_fits.csv",by_fit)):
        writer(name,rows)
    print(f"Verified {len(scores)} contrasts and intervals, {len(arm_scores)} arm summaries and {len(by_fit)} fit-level differences.")
    for row in scores:
        if (row["contrast"],row["panel"],row["metric"])==("(RC-FC)-(RB-FB)","six","MacroF1"):
            print("{dataset}: {delta_pp:.2f} [{lo95_pp:.2f}, {hi95_pp:.2f}]".format(**row))


if __name__=="__main__":
    main()
