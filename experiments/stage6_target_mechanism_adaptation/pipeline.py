import shutil
from settings import *
def seal(ds,outroot):
    base=outroot/ds
    choices=[p for d in ["predictions","oracle_predictions"] for p in (base/d).glob("*.npz")]
    dump(base/"predictions_frozen.json",dict(utc=now(),hashes={p.relative_to(base).as_posix():hashfile(p) for p in choices}))
def pilot_job(mode):
    import estimate,predict,analyse
    root=R/"pilot";ds=SETS[0];b=root/ds
    if mode=="setup":
        root.mkdir();b.mkdir()
        for name in ["source","cal","adapt","deploy","test","batches","private"]:shutil.copytree(R/ds/name,b/name)
        shutil.copytree(R/"tuning",root/"tuning")
        jobs={k:[[M[0],T[0]]] for k in read(b/"deploy/routes.json")};dump(b/"deploy/jobs.json",jobs)
        return
    for module in [estimate,predict,analyse]:module.R=root
    if mode=="fit":
        estimate.T=T[:1];estimate.estimate(ds)
    elif mode in ["oracle","actual"]:
        predict.M=M[:1];predict.T=T[:1];predict.score(ds,mode=="oracle")
    elif mode=="evaluate":
        seal(ds,root);analyse.compute(ds,True)
        f=__import__("pandas").read_csv(b/"pilot_evaluation/intervals.csv")
        gate=read(R/"oracle_gate.json")
        for j,c in enumerate(COND):
            for i,nm in enumerate(["raw","fixed","oracle"]):
                q=f[(f.panel==c)&(f.metric=="MacroF1")&(f.contrast==nm)]
                assert abs(q.estimate.item()-gate["macro_f1"][c][i])<1e-12
        dump(R/"pipeline_smoke.json",dict(utc=now(),passed=True,model=[M[0],T[0]],oracle_replay_exact=True,all_methods_finite=bool(np.isfinite(f.estimate).all())))
def full(ds):
    assert read(R/"pipeline_smoke.json")["passed"]
    if ds==SETS[1]:
        assert read(R/"rav_gate.json")["passed"]
        call("construct.py","prepare",ds)
    call("construct.py","replay",ds)
    call("predict.py","dispatch",ds);call("estimate.py",ds)
    for mode in ["actual","oracle"]:call("predict.py",mode,ds)
    seal(ds,R);call("analyse.py",ds,"full");call("verify.py",ds)
if __name__=="__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",PYTHONIOENCODING="utf8")
    mode=sys.argv[1]
    locked()
    assert all(hashfile(R/k)==v for k,v in read(R/"estimator_lock.json").items())
    if mode=="analysis_lock":
        dump(R/"analysis_lock.json",dict(utc=now(),code={k:hashfile(R/k) for k in ["pipeline.py","verify.py","analyse.py"]},source_choice=hashfile(R/"tuning/locked_choice.json")))
    else:
        lock=read(R/"analysis_lock.json")
        assert all(hashfile(R/k)==v for k,v in lock["code"].items()) and lock["source_choice"]==hashfile(R/"tuning/locked_choice.json")
        if mode=="pilot_job":pilot_job(sys.argv[2])
        elif mode=="pilot":
            for k in ["setup","fit","actual","oracle","evaluate"]:call("pipeline.py","pilot_job",k)
        elif mode=="full":
            full(SETS[0]);call("analyse.py","rav_gate")
            if read(R/"rav_gate.json")["passed"]:full(SETS[1])
        else:raise ValueError(mode)

