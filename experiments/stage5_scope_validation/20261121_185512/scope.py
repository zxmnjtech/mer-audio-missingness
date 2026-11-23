from pathlib import Path
from datetime import datetime,timezone
import sys,os,json,hashlib
import numpy as np

R=Path(__file__).resolve().parent
OLD=R.parent
P=next(p for p in R.parents if (p/"STATUS.md").is_file() and (p/"protocol_lock.json").is_file())
S3=P/"stage3_fixed_mask_assignment"; S4=P/"stage4_mask_prior_correction"
sys.path.insert(0,str(S4))
from design import SETS,M,T,C,hist,S1,S2,hashfile,read,dump,now,adjust,prior,prob
FF=Path(sys.executable).parent/"Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"
EPS=1e-12
FLOOR=1e-6
BETAS={"high":2,"uniform":0,"low":-2}
GRID_LR=[0.0001,0.0005]
GRID_EP=[4,10]
DESIGN=dict(datasets=SETS,classes=C,assignment_seeds=M,train_seeds=T,
    experiment1=dict(arms=["A","A_fixed","B","video_linear"],structure="single affine softmax on identical frozen input",
       training="same LR x epoch candidates per head per repeat, raw val MacroF1; tie: fewer epochs, then lower LR; use best checkpoint; independent video once per training seed",
       validation="third-stage val.npz: seed 417301, fixed five visible slots, starts balanced within label, shared across A/B/video",
       learning_rates=GRID_LR,epochs=GRID_EP,prior="A training count once per row; alpha=lambda=T=1; A validation never corrected",panels=["six","keep","unlink","reverse"]),
    experiment2=dict(arms=["S","S_fixed","P","video_mlp"],prior="A and S independently: once per training recording at its initial start; smoothing=1, strength=1, T=1; no tuning. For S the source mask depends on content",structure="original third-stage MLP",train="one +2 draw per recording per allocation seed; permute donor recordings via random cycle without self-donors, may retain same start",
       params="original stage3 LR .001, epochs 6 CREMA-D / 11 RAVDESS, diagnostic fixed uniform validation; no new selection",
       beta=BETAS,uniform_mix=.2,epsilon=EPS,within_clip_sd_floor=FLOOR,variance_ddof=0,sampling="one common uniform per example/draw across the three beta conditions; inverse CDF",
       boundary="mono 16k f32le, floor(length/8) bins, ignore 0-7 trailing samples. float64 window SSE/(3*bin_samples); natural log; if sd<=floor uniform",
       validation_seed=417302,test_seed=519203,draws=8,panels=["six","high","uniform","low"],train_rng="SeedSequence([mask_seed, 501]) for S, [mask_seed,502] for P, default_rng, sorted historical IDs",
       test_rng="SeedSequence([519203,draw]); shared across all fitted models; same ordered test recordings",evaluation="S/P and independent historical MLP video on same test masks"),
    optimizer="AdamW, no class weights, weight_decay=.001, batch 256, permutation(seed+111), equal near-sized minibatches, no augmentation",
    stats="per recording balanced test covers all six starts; metric per start or draw then mean, per repeat then equal mean of nine; 10000 paired speaker clusters, seed 424242, percentile 95%; min F1/UAR or max losses inside every resample and repeat",
    targets={"linear":["B-A","A_fixed-A","A-video_linear","A_fixed-video_linear","B-video_linear"],"signal":["P-S","S_fixed-S","S-video_mlp","S_fixed-video_mlp","P-video_mlp"]},
    primary={"linear":"B-A / six / MacroF1","signal":"P-S / six / MacroF1"},
    secondary="all other comparisons, including fixed-original and fusion-video; nominal 95% CIs, no multiplicity control; stability requires nine positive and a positive lower limit",
    history="Previous stage5 already evaluated these data. Revised primary designations follow the complete instruction, not a claim of preregistration before original results. S_fixed is new. Same recordings, splits, masks, fits and hyperparameters. First replay one CREMA-D training pair of each experiment, then reuse remaining frozen heads and re-evaluate all nine.",
    scope="both databases previously informed design; no adaptive expansion",metrics=["MacroF1","UAR",*C,"NLL","Brier"])
def origin(ds,arm,m):
    if arm in ["A","B"]: return S3/ds/f"inputs/{m}_{arm}.npz"
    if arm=="video_linear": return OLD/ds/"inputs/video_train.npz"
    return OLD/ds/f"inputs/{m}_{arm}.npz"
def destination(ds,arm,m,s):
    return R/ds/"fits"/(f"{s}_{arm}" if arm=="video_linear" else f"{m}_{s}_{arm}")
def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def permitted(reads,writes,log):
    # Guard all non-runtime project/data reads. This guard runs after imports and optimizer initialization.
    reads={p.resolve() for p in reads};writes=writes.resolve()
    runtime=[Path(sys.prefix).resolve(),Path(os.environ["SystemRoot"]).resolve()]
    def guard(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)): return
        p=Path(os.fsdecode(args[0])).resolve()
        if p in reads:
            if args[1] and any(ch in args[1] for ch in "wax+"): raise PermissionError(str(p))
            log.add(str(p));return
        if p.is_relative_to(writes) and args[1] and any(ch in args[1] for ch in "wx"):return
        if any(p.is_relative_to(folder) for folder in runtime):return
        raise PermissionError(str(p))
    sys.addaudithook(guard)
    for p in [hist("CREMA-D")/"data/100/train.npz",S4/"CREMA-D/evaluation_inputs/truth_final_evaluation_only.csv",S1/"official_mp3/features/energy.npy"]:
        try:
            with p.open("rb"):pass
        except PermissionError:continue
        raise AssertionError("guard accepted forbidden input")

