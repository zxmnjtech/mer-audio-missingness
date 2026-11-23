from pathlib import Path
import sys,os,json,hashlib,time,subprocess
import numpy as np
R=Path(__file__).resolve().parent
P=next(x for x in R.parents if (x/"STATUS.md").is_file() and (x/"protocol_lock.json").is_file())
S4=P/"stage4_mask_prior_correction";S5=P/"stage5_scope_validation"
sys.path.insert(0,str(S4))
from design import SETS,C,M,T,S3,S2,S1,hist,read,dump,hashfile,now,prior,adjust,prob
SPLIT_SEED=618301
AD=[310991,310997,311009];TEST=[411013,411031,411041]
COND=["keep","unlink","reverse"];ENERGY="energy_high"
METHOD=["raw","fixed","video","bbse","ridge","oracle"]
MET=["MacroF1","UAR",*C,"NLL","Brier"]
DES=dict(models="9 permanent-A MLPs and 3 frozen independent video heads per corpus. No training audio or retraining.",assignment=M,training=T,
    roles="sort historical validation actors, default_rng(618301).permutation; first half calibration and second half adaptation, preserve test and train. Historical validation used in previous model HP selection. Historical tests informed direction.",
    adaptation=AD,test=TEST,conditions=COND,draws="3 independent adaptation masks x 3 independent test masks; one start per recording/batch. Roles and repeats never pooled for estimation",
    mechanism="common across roles: known nominal early-family probabilities .9/.1 (opposite halves of classes), .5/.5, .1/.9; within family equiprobable 3 starts. Independent categorical draws. Historical exact quotas only for reproduction.",
    signal="CREMA-D first assignment/training pair only, beta=+2 fifth-stage saved probabilities. Diagnostic conditional average oracle only. Same 3x3 draws, outside primary worst.",
    source="empirical train class prior times Laplace(1) conditional position distribution, normalize by column; no reweighting",
    oracle="true test class mix and generator-expected joint, never realized cross-tab for oracle. No estimation software until first oracle gate",
    gate="first CREMA pair mean over 3 test draws: oracle-fixed keep >=.02, average >=.01, unlink and reverse each >=-.02 MacroF1",
    methods="BBSE nonnegative simplex least squares, and Tikhonov shrinkage to independent positions with source class mix; hard video confusion. Each column sum constrained to empirical position frequency.",
    selection="CREMA calibration-only three disjoint actor folds, rotate C-fit / unlabeled pseudo-adapt / heldout source labels. 8 internal random class-to-position kernels. Choose ridge from [.001,.01,.1,1] by heldout class NLL given position; tie larger ridge. Transfer unchanged to RAVDESS. No target error or mechanism name.",
    numerics="minimum-norm via faces of simplex; smoothing .5 per class per column at scoring; abs log-ratio cap log(20). On empty column use source class prior. Missing calibration class or solver failure: fixed; rank deficient: BBSE fixed, ridge still regularized. Constants prespecified, source-only qualification before use.",
    rav_gate="valid CREMA ridge fit on >50% main batches; mean keep gain ridge-fixed >=.01 and mean of 3 conditions >= fixed-.01. No RAV-specific tuning.",
    deployment_criterion="standard ridge practically adequate if keep vs raw, unlink and reverse vs fixed each have lower paired bound >=-.02 and worst vs fixed lower bound >=-.02. Describe point and interval separately. Two percentage points are a feasibility margin.",
    bootstrap="10000 paired test-speaker percentiles seed 424242; same weights all methods/conditions; per mask/train/adapt average test draws, recompute worst within each bootstrap; then equal mean. Conditional on frozen models and realized adaptation batches. Report three seed axes and test-draw variation separately.",
    analytic="Full test labels only in trusted constructor/oracle and final evaluator. Actual estimator accepts source calibration video predictions+labels, counts and anonymous target video predictions+positions only.")
def locked():
    v=read(R/"design_lock.json")
    assert all(hashfile(R/k)==h for k,h in v["code"].items()) and hashfile(R/"protocol.json")==v["protocol"]
def source_post(n):
    p=n.sum(1)/n.sum();u=p[:,None]*prior(n,1)
    return p,u/u.sum(0)
def mask(q,rng):
    return np.minimum((rng.random(len(q))[:,None]>=q.cumsum(1)).sum(1),5).astype("i1")
def guard(allow,out):
    allow=set(p.resolve() for p in allow); seen=set()
    runtime=[Path(sys.prefix).resolve(),Path(os.environ["SystemRoot"]).resolve()]
    def f(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or ""
        if p in allow and not any(ch in mode for ch in "wx+a"):seen.add(str(p));return
        if p.is_relative_to(out) and any(ch in mode for ch in "wx"):return
        if any(p.is_relative_to(home) for home in runtime):return
        raise PermissionError(str(p))
    sys.addaudithook(f)
    for forbidden in [S4/"CREMA-D/evaluation_inputs/truth_final_evaluation_only.csv",R/"CREMA-D/private/map.json",S5/"CREMA-D/audit/signal_probabilities.npz"]:
        try:open(forbidden,"rb").close()
        except PermissionError:continue
        raise AssertionError("guard")
    return seen
def call(file,*args):
    cmd=[sys.executable,"-B",str(R/file),*map(str,args)]
    tic=time.perf_counter();start=now()
    p=subprocess.run(cmd,cwd=R,capture_output=True,text=True,encoding="utf8",errors="replace")
    row=dict(utc=start,command=subprocess.list2cmdline(cmd),seconds=time.perf_counter()-tic,returncode=p.returncode,output=p.stdout+p.stderr)
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    if p.returncode:raise RuntimeError(p.stderr)
    print(file,*args,round(row["seconds"],2),flush=True)

