"""Locked CREMA-D design and shared resources."""
from pathlib import Path
import sys,os,hashlib,json,time,subprocess
import numpy as np
import torch
from torch import nn
R=Path(__file__).resolve().parent
P=next(p for p in R.parents if (p/"STATUS.md").is_file() and (p/"protocol_lock.json").is_file())
S3=P/"stage3_fixed_mask_assignment";S4=P/"stage4_mask_prior_correction";G=S3/"CREMA-D";H=S4/"CREMA-D"
S2=P/"stage2_train_access";S1=P/"cremad_missing_shift_20261121_r1"
sys.path.insert(0,str(S4))
from design import M,T,C,read,dump,now,hashfile
ARMS=["sentence","equal","record","segment"]
METHODS=[*ARMS,"video","fixed"]
PANELS=["six","keep","unlink","reverse"]
MET=["MacroF1","UAR",*C]
LR=[.0003,.001];EP=[6,12];AUX=[.25,1.]
COMPS=[("segment","equal"),("segment","record"),("equal","sentence"),("record","equal"),*[(a,r) for a in ARMS for r in ["video","fixed"]]]
PROTOCOL=dict(dataset="CREMA-D historical paired set; exploratory, previous outcomes informed design",assignment=M,training=T,classes=C,
    roles="same historical train/validation/test, no actor overlap, shared label-independent fixed-gap validation panel (417301, balanced starts within class)",
    head="shared segment MLP 769->64 ReLU->6, no slot or mask feature. No position embeddings, fine-tuning or augmentation.",
    fusion="mean of five raw segment logits plus frozen, training-seed-matched independent video raw logits; both unit coefficients",
    primary="paired Macro-F1 on historical balanced six-start test panel: segment-equal and segment-record",
    secondary="equal-sentence isolates weak supervision, record-equal descriptive; all arms versus matched independent video and historical stage4 A + fixed correction",
    weights="G2=1; G3=(1/6)/(n[y,m]/n[y]); G4=rvis[j]/(v[y,j]/n[y]). Count each recording once for start, each of its unique visible slots once per position. Empirical, unsmoothed, no clipping. Global mean one separately using ALL observed train segments. Absent support is reported, no fabricated observations or infinite weights used; margins potentially unmatched if support absent.",
    loss="sentence CE unweighted in all arms; auxiliary uses audio-only segment logits against utterance class; ordinary mean of weighted losses over batch times five, no per-utterance or per-batch self-normalization",
    fixed_arch_training="AdamW weight decay .001, batch 256, near-equal minibatches, train-only segment mean/SD floor 1e-5. Same init and orders across arms; normalized whole-pair training moments.",
    dev_grid=dict(mask=M[0],train=T[0],lr=LR,epochs=EP,positive_aux=AUX,select="maximize equal-weight mean of four validation fused Macro-F1s; one common lr/epoch and one positive auxiliary coefficient for G2-4. Ties: fewer epochs, smaller LR then smaller coefficient. G1 evaluated once per lr/epoch. No test selection."),
    inference="6 starts separately then equal mean. Historical 8 draws per keep/unlink/reverse. Worst per repeat and metric across 3 stress conditions, recompute within each bootstrap draw.",
    uncertainty="10000 paired test-speaker bootstrap draws; historical multiplicities, seed 424242; all clips, versions and fits shared, nonlinear metric per start/draw then average, within-repeat difference then nine equal weights. Conditional on fixed training realizations. Nominal 95% percentile CIs without multiple testing adjustment.",
    decision="stable superiority on one comparison requires 9/9 positive and speaker interval lower bound >0. Segment weights require BOTH primary comparisons to satisfy it; otherwise stop.",
    weak_supervision="use equal-sentence with same directional rule; report uncertainty rather than interpreting intervals across zero as equivalence")
def trainpack(m):return G/f"inputs/{m}_A.npz"
def vfiles(t):return S2/f"fits/{t}/shared_0"
def fitdir(m,t):return R/"fits"/f"{m}_{t}"
def mlp():
    return nn.Sequential(nn.Linear(769,64),nn.ReLU(),nn.Linear(64,6))
def vhead(t,v):
    folder=vfiles(t)
    with np.load(folder/"scale.npz") as sc:x=(v-sc["vm"])/sc["vst"]
    net=nn.Sequential(nn.Linear(1536,64),nn.ReLU(),nn.Linear(64,6)).cuda().eval()
    net.load_state_dict(torch.load(folder/"E.pt",map_location="cpu",weights_only=True));net.requires_grad_(False)
    with torch.no_grad():return torch.cat([net(k) for k in torch.as_tensor(x,device="cuda").split(512)])
def guard(inputs,output,probes):
    files={p.resolve() for p in inputs};opened=set();blocked=[]
    runtime=[Path(sys.prefix).resolve(),Path(os.environ["SystemRoot"]).resolve()]
    def hook(evt,args):
        if evt!="open" or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1] or ""
        if path in files and not any(ch in mode for ch in "wax+"):opened.add(str(path));return
        if path.is_relative_to(output) and any(ch in mode for ch in "wx"):return
        if any(path.is_relative_to(folder) for folder in runtime):return
        blocked.append(str(path));raise PermissionError(str(path))
    sys.addaudithook(hook)
    for path in probes:
        try:
            with path.open("rb"):pass
        except PermissionError:continue
        raise AssertionError(f"Forbidden file opened: {path}")
    return opened,blocked
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def filelock():
    z=read(R/"design_lock.json")
    assert hashfile(R/"protocol.json")==z["protocol"] and all(hashfile(R/k)==h for k,h in z["code"].items())
def call(name,*args):
    cmd=[sys.executable,"-B",str(R/name),*map(str,args)];tic=time.perf_counter();utc=now()
    r=subprocess.run(cmd,cwd=R,capture_output=True,text=True,encoding="utf8",errors="replace")
    rec=dict(utc=utc,command=subprocess.list2cmdline(cmd),seconds=time.perf_counter()-tic,returncode=r.returncode,output=r.stdout+r.stderr)
    with (R/"commands.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    if r.returncode:raise RuntimeError(rec["output"])
    print(name,*args,round(rec["seconds"],2),flush=True)

