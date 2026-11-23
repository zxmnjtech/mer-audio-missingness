"""Lock both datasets before the first fit. A verified first pair gates the remaining grid."""
import sys,time,subprocess,datetime,platform
import numpy as np
from common import *

def lock():
    training={}
    for ds in SETS:
        hist=old(ds)
        assert read(hist/"analysis/independent_checks.json")["passed"]
        selected=read(hist/"fits"/str(SEEDS[0])/"shared_0/choices.json")["A"]
        training[ds]=dict(lr=selected["lr"],epochs=selected["epoch"])
    cfg=dict(assignment_seeds=MASKS,training_seeds=SEEDS,datasets=SETS,training=training,batch=256,wd=.001,
        source_rule="fixed-gap ERM hyperparameters previously chosen at the historical first seed of each dataset; fixed for entire grid",
        validation="one independent location-balanced fixed mask per validation clip, seed 417301, both arms same; diagnostic only, no reselection",
        A="stage 1 sample_starts keep, same as stage 2 initial assignment; reapply three predeclared seeds",
        B="condition on the exact A column totals, balance six starts within each class to floor/ceil; random cyclic table and uniform within-class permutation, seed sequence [assignment_seed,33]",
        masks="permanent three contiguous missing bins out of eight, six starts; ship only five visible independent WavLM vectors",
        primary_panel="six; score the 6 complete recording panels separately then equal-weight; Macro-F1 and UAR on the six classes",
        worst="per repeat, per arm, per metric minimum over keep/unlink/reverse after draw averaging; recompute minima in every bootstrap",
        contrasts=["B-A balanced","B-A worst","A-video and B-video"],supplement="historical keep/unlink/reverse, 8 draws each; complete is auxiliary",
        inference="within each paired repeat calculate contrast; equal-weight all 9. 10000 paired test-speaker percentiles seed 424242, all recordings, mask versions, arms and training fits co-resampled",
        seed_variation="report all 9 differences and marginal means across each other seed axis; descriptive SD of level means, no combined pseudo-N",
        stable="for a metric, all nine paired differences positive and speaker CI lower limit above zero; evaluate each corpus separately. Balance effect and video benefit distinct.",
        scope="CREMA-D exploratory; RAVDESS prior stage 2 informed design, prospectively locked follow-up")
    save(R/"protocol.json",cfg)
    refs=[PROJECT/"STATUS.md",PROJECT/"protocol_lock.json",S1/"prepare.py",S1/"experiment_v2.py",S1/"official_audio.py",
          S1/"official_mp3/features/SUCCESS.json",S1/"official_mp3/features/energy.npy",S2/"train.py",S2/"build.py",S2/"ravdess.py",S2/"summarize.py",
          next(S2.glob("*.html")),S2/"lock.json",S2/"ravdess_locked/replication_lock.json"]
    for ds in SETS:
        b=old(ds)
        refs.extend([b/"construction/test_masks.npz",b/"construction/test.csv",b/"construction/permissions.csv",b/"data/100/train.npz",
                     b/"data/100/val.npz",b/"data/test_eval.npz",b/"construction/activity_eval_only.npz",b/"protocol.json",b/"analysis/independent_checks.json"])
        for s in SEEDS: refs.extend([b/"fits"/str(s)/"shared_0/choices.json",b/"evaluation"/str(s)/"shared_0/predictions.npz"])
    save(R/"lock.json",dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.version,executable=sys.executable,
         sources={str(p):sha(p) for p in refs},code={p.name:sha(p) for p in [R/"protocol.json",*[R/n for n in ["common.py","construct.py","fit.py","eval_pair.py","analyze.py","drive.py"]]]}))
def call(script,*args):
    start=time.perf_counter()
    cmd=[sys.executable,"-B",str(R/script),*map(str,args)]
    proc=subprocess.run(cmd,capture_output=True,text=True,errors="replace")
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:
        import json
        f.write(json.dumps(dict(command=cmd,exit=proc.returncode,seconds=time.perf_counter()-start,stdout=proc.stdout,stderr=proc.stderr))+"\n")
    if proc.returncode: raise RuntimeError(proc.stderr)
def pair(ds,m,s):
    for arm in "AB": call("fit.py",ds,m,s,arm)
    call("eval_pair.py",ds,m,s)
def main(mode):
    if mode=="lock": lock();return
    frozen=read(R/"lock.json")
    for name,h in frozen["code"].items(): assert sha(R/name)==h
    if mode=="smoke":
        for name,h in frozen["sources"].items(): assert sha(Path(name))==h
        call("construct.py","CREMA-D")
        pair("CREMA-D",MASKS[0],SEEDS[0])
        save(R/"smoke_passed.json",dict(passed=True,assignment=MASKS[0],training_seed=SEEDS[0],
            checks=["frozen code and inputs","identical paired initialization, order, epochs and validation pack",
                    "five-bin-only loader","denied five forbidden inputs per fit","NumPy checkpoint replay for all six starts and complete input",
                    "full-sample sklearn balanced evaluation"]))
    elif mode=="grid":
        assert read(R/"smoke_passed.json")["passed"]
        for ds in SETS:
            if ds=="RAVDESS": call("construct.py",ds)
            for m in MASKS:
                for s in SEEDS:
                    if (ds,m,s)!=("CREMA-D",MASKS[0],SEEDS[0]): pair(ds,m,s)
            call("analyze.py",ds)

if __name__=="__main__": main(sys.argv[1])
