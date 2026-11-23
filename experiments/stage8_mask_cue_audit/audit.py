"""CREMA-D stage 8. Separate, write-once workers for design, replay, control, weights and scoring."""
import sys
import os
import json
import hashlib
import inspect
import time
from pathlib import Path
from itertools import product
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
PROJECT = next(p for p in OUT.parents if (p/"STATUS.md").is_file() and (p/"protocol_lock.json").is_file())
THREE = PROJECT/"stage3_fixed_mask_assignment"
FOUR = PROJECT/"stage4_mask_prior_correction"
SEVEN = PROJECT/"stage7_segment_visibility_weighting"
S3, S4 = THREE/"CREMA-D", FOUR/"CREMA-D"
BANK = S4/"visible_test"
sys.path[:0] = [str(SEVEN), str(FOUR)]
from design import M, T, C, prob, hashfile, dump, read
from score import predict
from settings import mlp, vhead, vfiles
from train import fused

PAIRS = list(product(M,T))
TRUE = S4/"evaluation_inputs/truth_final_evaluation_only.csv"
SMALL = 1e-12
TRACE = [
    (THREE/"common.py","def gap(", "gap", "N → N×8；由起点得到缺失布尔值"),
    (THREE/"construct.py","slots=np.where","construct", "N×8 掩码筛选局部声音，交付 N×5×769、N×5 原位置及 N×1536 视频"),
    (THREE/"fit.py","def load(p)", "train.load", "检查五个位置各异、余下三个位置构成一个缺口"),
    (THREE/"fit.py","def pack(d)", "train.pack", "可见段标准化后按 slots 放回 N×8×769 的零张量"),
    (THREE/"fit.py","np.column_stack","train.pack", "展平八槽并拼接视频，唯一前向输入 N×7688"),
    (THREE/"fit.py","model=nn.Sequential","train", "Linear(7688,64) → ReLU → Linear(64,6)"),
    (THREE/"eval_pair.py","if pos<6: x[:,pos:pos+3]=0","evaluate", "历史测试用标准化后的三段置零，六个缺失起点之后另有完整面板"),
    (FOUR/"prepare_inputs.py",'np.save(panels/f"start','prepare', "已交付的无标签测试文件，每个真实起点 N×5×769"),
    (FOUR/"score.py","x[:,slots]","run", "从交付的五段重建八槽，再拼接标准化视频"),
    (FOUR/"score.py","raw=np.stack","run", "六个面板各自产生 N×6 的原始 logits；本轮仅核对 A 字段"),
    (SEVEN/"infer.py","z=net(x).mean","score", "N×5×769 → N×5×6 → N×6，加上冻结视频 logits"),
    (SEVEN/"train.py","return scores.mean","fused", "音频头只收 x，融合使用 v；参数中无位置或掩码"),
    (SEVEN/"prepare.py","normalizer=raw.mean","weights","③④均在全部可见段上归一化"),
]
def pairname(m,t):
    return f"{m}_{t}"

def save_table(path,rows):
    pd.DataFrame(rows).to_csv(OUT/path,index=False,encoding="utf-8-sig",mode="x")

def npwrite(path,**values):
    with (OUT/path).open("xb") as stream:
        np.savez_compressed(stream,**values)

def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def lock():
    first=PROJECT/"cremad_missing_shift_20261121_r1"
    files=[PROJECT/"STATUS.md",PROJECT/"protocol_lock.json",THREE/"protocol.json",SEVEN/"protocol.json",
           SEVEN/"split.csv",*{p for p,_,_,_ in TRACE},FOUR/"design.py",SEVEN/"settings.py",
           *sorted((first/"report_zh").glob("*.html")),*sorted((THREE/"report_zh").glob("*.html")),
           *SEVEN.glob("*.html"),first/"prepare.py",first/"official_audio.py",first/"official_mp3/features/SUCCESS.json",
           *BANK.glob("*.npy"),SEVEN/"weights/cell_counts.csv",SEVEN/"weights/summary.csv",SEVEN/"weights/audit.json",
           S3/"analysis/arm_scores.csv",S4/"analysis/cluster_draws.npz",TRUE]
    for m in M:
        files.extend([SEVEN/f"weights/{m}.npz",S4/f"audit/train_{m}.csv.gz"])
    for t in T:
        files.extend([vfiles(t)/"E.pt",vfiles(t)/"scale.npz",SEVEN/f"predictions/video_{t}.npz"])
    for m,t in PAIRS:
        key=pairname(m,t)
        files.extend([S3/f"fits/{key}_A/head.pt",S3/f"fits/{key}_A/scale.npz",S3/f"predictions/{key}/predictions.npz",
                      S4/f"scores/{key}/A.npz",SEVEN/f"fits/{key}/segment.pt",SEVEN/f"fits/{key}/audio_scale.npz",
                      SEVEN/f"predictions/{key}.npz"])
    prev={**read(FOUR/"source_sha256.json"),**read(SEVEN/"inputs_sha256.json")}
    for folder in (SEVEN,FOUR):
        prev.update({str(folder/name):val for name,val in read(folder/"result_sha256.json").items()})
    rows=[]
    for f in sorted(set(files)):
        # The historical hash of the truth file is copied here; its bytes are read in the final scoring worker only.
        h=prev[str(f)] if f==TRUE else hashfile(f)
        old=prev.get(str(f))
        if old is not None: assert h==old, f
        rows.append(dict(path=str(f),sha256=h,matched_historical_hash=old is not None,truth_hash_deferred=f==TRUE))
    save_table("inputs_sha256.csv",rows)
    trace=[]
    for path,marker,fun,shape in TRACE:
        lines=path.read_text(encoding="utf8").splitlines()
        hits=[i+1 for i,line in enumerate(lines) if marker in line]
        assert len(hits)==1,(path,marker,hits)
        trace.append(dict(file=path.relative_to(PROJECT).as_posix(),function=fun,line=hits[0],code=lines[hits[0]-1].strip(),meaning=shape))
    save_table("source_trace.csv",trace)
    protocol=read(THREE/"protocol.json")
    assert [M,T]==[protocol["assignment_seeds"],protocol["training_seeds"]]
    dump(OUT/"protocol.json", dict(utc=datetime.now(timezone.utc).isoformat(),project=str(PROJECT),dataset="CREMA-D",masks=M,seeds=T,
        n=1456,actors=18,classes=C,primary="argmax flip fraction. Equal mean of the five other starts and six true starts within recording; paired speaker percentile CI.",
        secondary="absolute/signed class probability change, total variation, correct-to-incorrect and reverse per all paired trials, and equally averaged start/alternative Macro-F1 difference",
        gate="If position exists only in zero layout or acoustic selection, A intervention undefined; report NA and never repack sounds into alternative slots.",
        replay="no output correction; compare every hard prediction to Stage 3 six gap panels and raw logits / probabilities to Stage 4 A",
        control="Stage 7 arm 4, all nine matched checkpoints. Six true starts, five alternative metadata values per recording, then restore true metadata. Same tensors.",
        bootstrap="10000 paired speaker draws, historical seed 424242, equal weight over nine checkpoints. Conditional on fixed models/panels.",
        code_sha256={p.name:hashfile(p) for p in OUT.glob("*.py")},inputs_hash=hashfile(OUT/"inputs_sha256.csv")))

def guard_blind():
    forbidden=[TRUE,PROJECT/"stage2_train_access/data/test_eval.npz"]
    def hook(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)): return
        p=Path(os.fsdecode(args[0]))
        if not p.is_absolute(): p=(Path.cwd()/p).resolve()
        if p in forbidden or (p.is_relative_to(PROJECT) and ("truth" in p.name or p.name in ("test.csv","test_masks.npz","locked_test_masks.npz","cluster_draws.npz"))):
            raise PermissionError(str(p))
    sys.addaudithook(hook)
    for f in forbidden:
        try: f.open("rb").close()
        except PermissionError: continue
        raise AssertionError(f)

def bank():
    ids=np.load(BANK/"idx.npy")
    video=np.load(BANK/"v.npy")
    heard=[np.load(BANK/f"start{k}.npy",mmap_mode="r") for k in range(6)]
    assert ids.shape==(1456,) and len(set(ids))==len(ids) and video.shape==(len(ids),1536)
    assert all(x.shape==(len(ids),5,769) for x in heard)
    return ids,video,heard

def load_head(net,f):
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net.cuda().eval().requires_grad_(False)

def replay():
    guard_blind()
    ids,video,heard=bank()
    rows=[]; checks=[]
    (OUT/"predictions").mkdir()
    for m,t in PAIRS:
        key=pairname(m,t)
        folder=S3/f"fits/{key}_A"
        net=load_head(nn.Sequential(nn.Linear(7688,64),nn.ReLU(),nn.Linear(64,6)),folder/"head.pt")
        assert [tuple(p.shape) for p in net.parameters()]==[(64,7688),(64,),(6,64),(6,)]
        with np.load(folder/"scale.npz") as s:
            am,ast,vm,vst=[s[k] for k in ["am","ast","vm","vst"]]
        vv=(video-vm)/vst
        scores=[]
        for k,h in enumerate(heard):
            slots=np.array([j for j in range(8) if not k<=j<k+3])
            normalized=(h-am)/ast
            a=np.zeros((len(ids),8,769),np.float32)
            a[:,slots]=normalized
            x=np.column_stack([a.reshape(len(ids),-1),vv])
            # Verify the actual first affine layer's argument and all 7,688 components.
            offset=0
            def capture(module,args,kwargs):
                nonlocal offset
                assert len(args)==1 and not kwargs and args[0].shape[1]==7688
                end=offset+len(args[0])
                live=args[0].detach().cpu().numpy()
                assert np.array_equal(live.view("u4"),x[offset:end].view("u4"))
                b=live[:,:6152].reshape(-1,8,769)
                assert np.array_equal(b[:,slots].view("u4"),normalized[offset:end].view("u4"))
                zeros=np.all(b==0,axis=2)
                assert np.array_equal(zeros,np.broadcast_to((np.arange(8)>=k)&(np.arange(8)<k+3),zeros.shape))
                assert np.all(b[:,k:k+3].view("u4")==0)
                assert np.array_equal(live[:,6152:].view("u4"),vv[offset:end].view("u4"))
                offset=end
            handle=net[0].register_forward_pre_hook(capture,with_kwargs=True)
            scores.append(predict(net,x))
            handle.remove()
            assert offset==len(ids)
            checks.append(dict(mask=m,training=t,start=k,rows=offset,only_input_width=7688,slots=" ".join(map(str,slots)),
                     visible_sha256=checksum(h),normalized_visible_sha256=checksum(normalized),video_sha256=checksum(vv),
                     packed_sha256=checksum(x),zero_slots_per_row=3,extra_cue_dimensions=0))
        logits=np.stack(scores)
        pred=logits.argmax(-1).astype("i1")
        probabilities=prob(logits)
        with np.load(S3/f"predictions/{key}/predictions.npz") as three,np.load(S4/f"scores/{key}/A.npz") as four:
            assert np.array_equal(ids,three["idx"]) and np.array_equal(ids,four["idx"]) and three["A"].shape==(7,len(ids))
            assert np.array_equal(four["class_id"],np.arange(6)) and np.array_equal(four["start"],np.arange(6))
            assert np.array_equal(pred,three["A"][:6]) and np.array_equal(pred,four["pred_A"])
            dz=float(np.max(abs(logits-four["A"])));dp=float(np.max(abs(probabilities-four["prob_A"])))
            assert dz<2e-5 and dp<1e-5
        npwrite(f"predictions/A_{key}.npz",idx=ids,real_start=np.arange(6),classes=np.asarray(C),logits=logits,prob=probabilities,pred=pred)
        rows.append(dict(mask=m,training=t,n_historical_matches=pred.size,logit_max_error=dz,probability_max_error=dp,
                         first_layer_width=net[0].in_features,standalone_cue=False,intervention_status="undefined"))
    save_table("A_replay_by_model.csv",rows)
    save_table("A_forward_input_checks.csv",checks)

@torch.inference_mode()
def control():
    guard_blind()
    ids,video,heard=bank()
    videos={t:vhead(t,video) for t in T}
    rows=[]
    for m,t in PAIRS:
        key=pairname(m,t);folder=SEVEN/f"fits/{key}"
        net=load_head(mlp(),folder/"segment.pt")
        with np.load(folder/"audio_scale.npz") as s:
            mu,sd=s["mean"],s["std"]
        v=videos[t]
        with np.load(SEVEN/f"predictions/video_{t}.npz") as z:
            assert np.array_equal(z["idx"],ids) and np.array_equal(z["logits"],v.cpu().numpy())
        with np.load(SEVEN/f"predictions/{key}.npz") as z:
            assert np.array_equal(ids,z["idx"]) and np.array_equal(z["starts"],np.arange(6)) and np.array_equal(z["classes"],np.arange(6))
            historical,pred=z["segment"],z["pred_segment"]
        by_hint=[];err=0.
        for k,h in enumerate(heard):
            x=torch.as_tensor((h-mu)/sd,device="cuda")
            saved_x=x.clone();saved_v=v.clone()
            case=dict(x=x,video=v,reported_start=k)
            def forward():
                assert 0<=case["reported_start"]<6
                assert case["x"] is x and case["video"] is v
                assert torch.equal(case["x"].view(torch.int32),saved_x.view(torch.int32))
                assert torch.equal(case["video"].view(torch.int32),saved_v.view(torch.int32))
                return fused(net,case["x"],case["video"])[0].cpu().numpy()
            base=forward()
            assert np.array_equal(base.argmax(1),pred[k])
            err=max(err,float(abs(historical[k]-base).max()))
            group=np.empty((6,*base.shape),dtype=base.dtype);group[k]=base
            for alt in range(6):
                if alt==k:continue
                case["reported_start"]=alt
                group[alt]=forward()
                assert np.array_equal(group[alt].view("u4"),base.view("u4"))
            case["reported_start"]=k
            assert np.array_equal(forward().view("u4"),base.view("u4"))
            by_hint.append(group)
        scores=np.stack(by_hint); assert err<2e-5
        npwrite(f"predictions/S7_4_{key}.npz",idx=ids,real_start=np.arange(6),reported_start=np.arange(6),
                classes=np.asarray(C),logits=scores,pred=scores.argmax(-1).astype("i1"))
        rows.append(dict(mask=m,training=t,real_predictions=len(ids)*6,changed_metadata=len(ids)*30,
                         restored=len(ids)*6,max_historical_logit_diff=err,max_metadata_logit_diff=0,bitwise_invariant=True))
    save_table("control_inputs_by_model.csv",rows)
    dump(OUT/"scores_frozen.json",{f.name:hashfile(f) for f in sorted((OUT/"predictions").glob("*.npz"))})

def ess(w):
    z=np.asarray(w,dtype="float64")
    return z.sum()**2/np.square(z).sum()

def weights():
    guard_blind()
    path=SEVEN/"weights"
    cells=pd.read_csv(path/"cell_counts.csv").set_index(["mask","weight_type","y","index"])
    summary=pd.read_csv(path/"summary.csv").set_index(["mask","weight_type"])
    settings=read(path/"audit.json")
    assert settings["no_smoothing"] and settings["no_clipping"]
    split=pd.read_csv(SEVEN/"split.csv")
    train_ids=split.loc[split.split=="train","idx"].to_numpy()
    visible=np.array([[not k<=j<k+3 for j in range(8)] for k in range(6)])
    ref=visible.mean(0)
    assert np.array_equal(ref,np.array([5,4,3,3,3,3,4,5])/6)
    results=[];sizes=[]
    for m in M:
        tr=pd.read_csv(S4/f"audit/train_{m}.csv.gz")
        with np.load(path/f"{m}.npz") as z:
            ids,y,start,slots,w3,w4=[z[k] for k in ["idx","y","start","slots","record","segment"]]
        assert np.array_equal(ids,train_ids) and np.array_equal(ids,tr.idx) and np.array_equal(y,tr.y) and np.array_equal(start,tr.start)
        assert len(set(ids))==4485 and np.array_equal(slots,np.where(visible[start])[1].reshape(-1,5))
        per_seed=[]
        for c in range(6):
            counts=np.bincount(start[y==c],minlength=6)
            n=counts.sum()
            assert (counts>0).all()
            raw3=(1/6)/(counts/n)
            record_rows=cells.loc[(m,"record",c)].sort_index()
            assert np.array_equal(counts,record_rows.n)
            assert np.allclose(raw3,record_rows.raw_weight,rtol=0,atol=1e-12)
            for j in range(8):
                support=counts*visible[:,j]
                nvis=int(support.sum())
                conditional=support/nvis
                raw_mean=float(conditional@raw3)
                raw4=ref[j]/(nvis/n)
                sr=cells.loc[(m,"segment",c,j)]
                assert sr.n==nvis and abs(sr.raw_weight-raw4)<SMALL
                empirical=(y[:,None]==c)&(slots==j)
                actual_mean=w3[empirical].mean()
                val4=w4[empirical]
                assert len(val4)==nvis and np.all(val4==val4[0])
                stored_mean=conditional@record_rows.weight.to_numpy()
                assert abs(stored_mean-actual_mean)<SMALL and abs(sr.weight-val4[0])<SMALL
                sizes3=summary.loc[m,"record"];sizes4=summary.loc[m,"segment"]
                assert sizes3.normalizer==1 and sizes4.normalizer==1
                # No upper/lower winsorization or pseudocounts in stage 7; compare normalization separately.
                raw_to_applied3=stored_mean-raw_mean
                raw_to_applied4=sr.weight-raw4
                assert max(abs(raw_mean-raw4),abs(actual_mean-val4[0]),abs(raw_to_applied3),abs(raw_to_applied4))<SMALL
                per_seed.append(dict(mask=m,emotion=C[c],y=c,slot=j,class_n=n,n_visible=nvis,reference_visibility=ref[j],
                    **{f"n_visible_from_start{k}":v for k,v in enumerate(support)},raw_cond_mean_3=raw_mean,raw_4=raw4,
                    raw_difference=raw_mean-raw4,applied_cond_mean_3=actual_mean,applied_4=val4[0],applied_difference=actual_mean-val4[0],
                    smoothing_effect_3=0.,smoothing_effect_4=0.,clipping_effect_3=0.,clipping_effect_4=0.,
                    normalization_effect_3=raw_mean/sizes3.normalizer-raw_mean,normalization_effect_4=raw4/sizes4.normalizer-raw4,
                    stored_table_vs_recomputed_3=raw_to_applied3,stored_table_vs_recomputed_4=raw_to_applied4))
        results.extend(per_seed)
        for name,w in [("record",w3),("segment",w4)]:
            row=summary.loc[(m,name)]
            seg,rec=ess(w),ess(w.sum(1))
            assert max(abs(seg-row.ess_segments),abs(rec-row.ess_record_totals))<1e-8
            sizes.append(dict(mask=m,weight_type=name,segments=w.size,recordings=len(ids),zero_support=int(row.zero_cells),
                         weight_min=w.min(),weight_max=w.max(),normalizer=row.normalizer,ess_segments=seg,
                         ess_recordings=rec,ess_segments_minus_history=seg-row.ess_segments,ess_recordings_minus_history=rec-row.ess_record_totals))
    assert len(results)==144
    save_table("weight_identity_144.csv",results);save_table("weight_ess.csv",sizes)

def macro(y,p,w=None):
    cm=np.bincount(6*y+p,minlength=36,weights=w).reshape(6,6)
    denom=cm.sum(0)+cm.sum(1)
    return np.divide(2*np.diag(cm),denom,out=np.zeros(6),where=denom>0).mean()

def evaluate():
    frozen=read(OUT/"scores_frozen.json")
    assert len(frozen)==18 and all(hashfile(OUT/"predictions"/name)==h for name,h in frozen.items())
    inputs=pd.read_csv(OUT/"inputs_sha256.csv").set_index("path")
    assert hashfile(TRUE)==inputs.loc[str(TRUE),"sha256"]
    truth=pd.read_csv(TRUE)
    ids,y=truth.idx.to_numpy(),truth.y.to_numpy()
    actors,actor=np.unique(truth.actor,return_inverse=True)
    assert len(actors)==18 and len(ids)==1456 and truth.idx.is_unique
    with np.load(S4/"analysis/cluster_draws.npz") as z:
        assert np.array_equal(z["actors"],actors)
        boot=z["multiplicities"].astype(float)
    assert boot.shape==(10000,18)
    proportions=["flip","mean_abs_probability","total_variation","correct_to_wrong","wrong_to_correct",*["signed_delta_"+s for s in C]]
    records=[];metrics=[];bounds=[];boot_all=[]
    hist=pd.read_csv(S3/"analysis/arm_scores.csv").set_index(["assignment","train_seed","arm","panel"])
    for m,t in PAIRS:
        key=pairname(m,t)
        with np.load(OUT/f"predictions/A_{key}.npz") as z:
            assert np.array_equal(z["idx"],ids)
            a_f=np.mean([macro(y,p) for p in z["pred"]])
        assert abs(a_f-hist.loc[(m,t,"A","six"),"MacroF1"])<SMALL
        with np.load(OUT/f"predictions/S7_4_{key}.npz") as z:
            assert np.array_equal(z["idx"],ids)
            pred=z["pred"];p=prob(z["logits"])
        agg=np.zeros((len(y),len(proportions)));fbase=[];fdiff=[];maxp=0
        for k in range(6):
            base=pred[k,k];base_ok=(base==y)
            f0=macro(y,base);fbase.append(f0)
            for h in range(6):
                if k==h:continue
                after=pred[k,h];after_ok=after==y
                d=p[k,h]-p[k,k];ad=abs(d);maxp=max(maxp,float(ad.max()))
                agg+=np.column_stack((base!=after,ad.mean(-1),ad.sum(-1)/2,base_ok&~after_ok,~base_ok&after_ok,d))/30
                fdiff.append(macro(y,after)-f0)
                # Identical argmax per clip means identical paired confusion matrices for every speaker weight.
                assert np.array_equal(after,base)
        fdelta=float(np.mean(fdiff));assert fdelta==0
        per_clip=pd.DataFrame(agg,columns=proportions)
        records.append(per_clip.assign(mask=m,training=t,idx=ids,actor=truth.actor,comparisons_per_clip=30))
        data=np.stack([agg[actor==i].sum(0) for i in range(len(actors))])
        denom=boot@np.bincount(actor)
        boot_pair=(boot@data)/denom[:,None]
        boot_pair=np.column_stack([boot_pair,np.zeros(len(boot))]);boot_all.append(boot_pair)
        pts=[*agg.mean(0),fdelta]
        summary=dict(mask=m,training=t,A_six_MacroF1=a_f,control_six_MacroF1=np.mean(fbase),control_max_abs_probability=maxp,
                     **dict(zip(proportions+["delta_MacroF1"],pts)))
        metrics.append(summary)
        for j,name in enumerate(proportions+["delta_MacroF1"]):
            lo,hi=np.quantile(boot_pair[:,j],[.025,.975])
            bounds.append(dict(scope=key,method="S7_4_metadata",metric=name,estimate=pts[j],lo=lo,hi=hi))
    joint=np.mean(boot_all,axis=0)
    for j,name in enumerate(proportions+["delta_MacroF1"]):
        lo,hi=np.quantile(joint[:,j],[.025,.975])
        bounds.append(dict(scope="nine_equal",method="S7_4_metadata",metric=name,
                           estimate=np.mean([r[name] for r in metrics]),lo=lo,hi=hi))
    save_table("model_results.csv",metrics);save_table("control_speaker_intervals.csv",bounds)
    pd.concat(records,ignore_index=True).to_csv(OUT/"control_per_recording.csv.gz",index=False,mode="x")
    dump(OUT/"final_scoring.json",dict(n=len(y),actors=actors.tolist(),resamples=len(boot),A_intervention="not identifiable: no standalone model input",
                  predicted_A=sum(6*len(y) for _ in PAIRS),control_alternative_predictions=sum(30*len(y) for _ in PAIRS),
                  labels_read_only_after_freeze=True))
if __name__=="__main__":
    mode=sys.argv[1]
    if mode!="lock":
        protocol=read(OUT/"protocol.json")
        assert all(hashfile(OUT/k)==v for k,v in protocol["code_sha256"].items())
    torch.set_num_threads(2)
    if mode in ("replay","control"):
        torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    tic=time.perf_counter()
    {"lock":lock,"replay":replay,"control":control,"weights":weights,"evaluate":evaluate}[mode]()
    gpu=mode in ("replay","control")
    dump(OUT/f"run_{mode}.json",dict(command=[sys.executable,"-B",str(Path(__file__).resolve()),mode],
         seconds=time.perf_counter()-tic,utc=datetime.now(timezone.utc).isoformat(),python=sys.version,torch=torch.__version__,
         gpu=torch.cuda.get_device_name() if gpu else None,allocated_peak_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
         reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20 if gpu else None))
    print(mode,"complete",flush=True)
