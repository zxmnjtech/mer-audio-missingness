"""Lock the external test, data roles and restricted stage-2 fitting worker."""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import hashlib
import itertools
import os
import numpy as np

R=Path(__file__).resolve().parent
P=next(x for x in R.parents if (x/"STATUS.md").is_file() and (x/"protocol_lock.json").is_file())
S2=P/"stage2_train_access"
S1=P/"cremad_missing_shift_20261121_r1"
DATA=Path("E:/dataset/EmotionTalk")
CACHE=Path("E:/dataset/av_phase1_features")
H=Path("C:/Users/Administrator/Documents/Codex/2026-10-08/yi/outputs")
MEDIA=H/"av_phase1/emotiontalk"
SEEDS=[20260929,20260930,20261001]
CLASSES=["ANG","DIS","FEA","HAP","NEU","SAD"]
LABEL=["angry","disgusted","fearful","happy","neutral","sad"]
SETS={"train":[2,4,5,6,7,8,9,10,11],"val":[13,14],"test":[1,3,12,15]}
HISTORY=[H/"emotiontalk_actor_components.json",H/"emotiontalk_proposed_strict_split.json",
         H/"av_phase1/development_v2/emotiontalk/baselines_seed17/results.json",
         H/"av_phase10/final_test_v1/evaluation_frozen.json",H/"av_phase10/final_test_v1/emotiontalk/test_results.json"]

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def dump(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def rates(y,condition):
    """Common log-odds intercept; preserve odds ratio 81, half of clips early, positive cells."""
    n=np.bincount(y,minlength=6)
    assert n.size==6 and (n>0).all()
    target=len(y)//2
    s={"keep":1,"reverse":-1,"unlink":0}[condition]
    offsets=s*np.log(9.)*np.array([1,1,1,-1,-1,-1])
    lo,hi=-20.,20.
    for _ in range(70):
        mi=(lo+hi)/2
        if (n@(1/(1+np.exp(-offsets-mi))))<target:lo=mi
        else:hi=mi
    return 1/(1+np.exp(-offsets-(lo+hi)/2))

def starts(y,seed,condition):
    rng=np.random.default_rng(seed)
    order,jitter=rng.random(len(y)),rng.random(len(y))
    target=np.bincount(y,minlength=6)*rates(y,condition)
    count=np.floor(target).astype(int)
    rest=len(y)//2-count.sum()
    assert 0<=rest<=6
    count[np.argsort(-(target-count),kind="stable")[:rest]]+=1
    early=np.zeros(len(y),bool)
    for j in range(6):
        ids=np.flatnonzero(y==j)
        early[ids[np.argsort(order[ids])[:count[j]]]]=True
    st=np.empty(len(y),"int64")
    for flag in [False,True]:
        ids=np.flatnonzero(early==flag)
        ranks=ids[np.argsort(jitter[ids])]
        k=np.arange(len(ids))%3
        st[ranks]=k if flag else 5-k
    assert early.sum()==len(y)//2 and np.array_equal(early,st<3)
    return st

def vdir(split):
    return CACHE/"final_test_v1/emotiontalk" if split=="test" else CACHE/f"development_v2/emotiontalk/{split}"

def lock():
    cfg=read(S2/"ravdess_locked/protocol.json")
    assert cfg["seeds"]==SEEDS and cfg["labels"]==CLASSES
    # Use the historical worker and its allowlist; remove ancillary comparisons C/D and fix the infeasible family projection.
    source=(S2/"train.py").read_text(encoding="utf8")
    old='''        rates={"keep":[.9]*3+[.1]*3,"unlink":[.5]*6,"reverse":[.1]*3+[.9]*3}[c]
        rates=np.array(rates)+(len(y)//2-np.dot(np.bincount(y),rates))/len(y)'''
    assert source.count(old)==1
    source=source.replace(old,"        rates=family_rates(y,c)").replace("import torch\n","import torch\nfrom design import rates as family_rates\n",1)
    start=source.index('        lr=fits["A"]["lr"]')
    end=source.index('    elif mode=="B":',start)
    assert 'run("C"' in source[start:end] and 'run("D"' in source[start:end]
    source=source[:start]+source[end:]
    with (R/"train.py").open("x",encoding="utf8") as f:f.write(source)
    dump(R/"protocol.json",cfg | dict(validation="one fixed incomplete validation view; stage 2 worst-projected F1, positive log-odds-balanced early/late rates",access=[0,100]))
    prior=read(HISTORY[1]);strict=read(HISTORY[0])
    for split,gs in SETS.items():assert set(prior[split+"_groups"])=={f"G{g:05d}" for g in gs}
    used=read(HISTORY[2]);tested=read(HISTORY[4])
    assert used["models"] and tested["runs"]
    # Check for mentions in earlier protocols and fitting/evaluation code of this specific project.
    older=[P/"cremad_missing_shift_20261121_r1",*sorted(P.glob("stage[2-8]_*"))]
    audit_paths=sorted(set(p for root in older for p in root.rglob("*") if p.is_file() and
              (p.suffix==".py" or p.name in {"protocol.json","lock.json","config_lock.json"})))
    mentions=[str(p) for p in audit_paths if "emotiontalk" in p.read_text(encoding="utf8",errors="replace").lower()]
    dump(R/"prior_use.json",dict(historical_validation_models=list(used["models"]),old_test_n=tested["n_original"],
        historical_hyperparameter_or_model_selection=True,historical_test_scored=True,
        other_research="older seven-class AV fusion work used the same speaker split, validation and test. No historical fitted head or test scores used in the new comparisons.",
        earlier_missingness_code_protocol_files=len(audit_paths),matches_in_that_scope=mentions,
        source_hashes={str(p):sha(p) for p in HISTORY},component_groups=strict["connected_components"],
        readme_overlap=read(DATA/"DATA_AUDIT.json")["split_speaker_overlap"]))
    lockfiles=[Path(__file__),R/"construct.py",R/"train.py",R/"protocol.json",P/"STATUS.md",P/"protocol_lock.json",S2/"train.py",
        S2/"ravdess_locked/replication_lock.json",S1/"prepare.py",S1/"experiment_v2.py",*HISTORY,DATA/"DATA_AUDIT.json",DATA/"README.md",
        *[MEDIA/f"{s}_media.jsonl" for s in SETS],CACHE/"development_v2/emotiontalk/config.json",vdir("test")/"config.json"]
    dump(R/"design_lock.json",dict(utc=now(),status="External corpus replication on previously used speakers; no untouched confirmatory claim",
        primary="reverse only, paired B100 minus B0 Macro-F1; all training seeds positive and 95% lower bound >2 pp for material replication per stage 2.",
        secondary=["M0 minus B0: full access with identical per-record, per-epoch deletion count","B100, B0 and M0 versus independent video E"],
        roles="Whole historical connected components of speakers, dyads and conversations. Official multimodal emotion_result; six shared classes, release surprise excluded by design, no tie/confidence filters.",
        split_groups=SETS,seeds=SEEDS,source_mask_seed_train=731035,source_mask_seed_val=731036,
        test_masks="8 reverse draws; seeds 97123..97130; identical across all arms/seeds; sample-mean of per-draw 6-class Macro-F1",
        adjustment="Six-class imbalance makes historical additive intercept infeasible (probability outside [0,1]). Single log-odds intercept for all splits and validation weights, preserves family odds ratio 81 and exact 50:50 early/late margin up to parity and integer quotas.",
        audio="Use native PCM, channel average; split into eight disjoint equal native bins dropping tail; resample each bin independently to 16 kHz using scipy polyphase, truncate to floor length; stage1.prepare.encode local WavLM-base-plus + bin log RMS. No full-context cache.",
        video="Frozen historical 16-frame face-context CLIP, 1536 features; load video_face only plus identity metadata, never the cached audio or previous predictions.",
        information="Only independent materializer accesses original media/full local bins; B0 receives zeroed initial gap; all validation packages physically restricted. Test scorer uses visible views+video+real starts+opaque IDs only.",
        selection="Historical stage2 candidate grids/epochs. B0 budget-zero candidate establishes LR for all AV methods; use only fixed-gap validation. E independently tuned. If zero budget wins, M0 exactly reuses B100.",
        bootstrap="10,000 speaker cluster draws seed 424242 with the same speaker multiplicities for all seeds, clips and 8 masks; mean per-draw F1 then equal weight of 3 seeds; fixed six classes zero_division=0. Report missing-class draw count.",
        source_sha256={str(p):sha(p) for p in lockfiles}))
if __name__=="__main__":lock()
