"""Evaluate only after label-free predictions and selections have been frozen."""
import csv
import sys
import json
import time
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from design import R, SEEDS, read, dump, sha, now, LABEL
from pipeline import METHODS, CONTRASTS

def save_rows(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def limits(x):
    return [float(a) for a in np.quantile(x,[.025,.975])]

def run():
    tic=time.perf_counter()
    lock=read(R/"analysis_lock.json");assert sha(R/"score.py")==lock["input_sha256"]["score.py"]
    frozen=read(R/"predictions_frozen.json")
    for name,h in frozen["sha256"].items():assert sha(R/name)==h
    result=R/"results";result.mkdir()
    con=R/"construction";spl=read(con/"split_lock.json")
    f=pd.read_csv(con/"truth_evaluation_only.csv")
    assert sha(con/"truth_evaluation_only.csv")==spl["hashes"]["truth_evaluation_only.csv"]
    assert sha(con/"test_mask.npz")==spl["hashes"]["test_mask.npz"]
    with np.load(con/"test_mask.npz") as z:
        assert np.array_equal(z["idx"],f.idx);st=z["starts"]
    actors,c=np.unique(f.actor,return_inverse=True)
    n=len(actors);y=f.y.to_numpy();assert n==6 and np.array_equal(np.unique(y),np.arange(6))
    cms=np.zeros((len(SEEDS),len(METHODS),8,n,6,6),dtype="int64")
    draws=[];per_actor=[]
    for ti,seed in enumerate(SEEDS):
        with np.load(R/f"predictions/{seed}.npz") as z:
            assert np.array_equal(z["idx"],f.idx) and np.array_equal(z["reverse_starts"],st)
            for mi,method in enumerate(METHODS):
                preds=z["pred_"+method]
                assert np.array_equal(z["logits_"+method].argmax(-1),preds)
                for d,p in enumerate(preds):
                    cells=np.bincount(c*36+y*6+p,minlength=n*36).reshape(n,6,6)
                    assert cells.sum()==len(y)
                    cms[ti,mi,d]=cells
                    sc=f1_score(y,p,labels=np.arange(6),average="macro",zero_division=0)
                    draws.append(dict(seed=seed,method=method,draw=d,mask_seed=97123+d,n_recordings=len(y),Macro_F1=sc))
                    for i,who in enumerate(actors):
                        per_actor.append(dict(seed=seed,method=method,draw=d,speaker=f"{who:02d}",cm_true_by_pred=json.dumps(cells[i].tolist())))
    save_rows(result/"scores_by_draw.csv",draws);save_rows(result/"speaker_confusions.csv",per_actor)
    def score_weights(ws):
        joint=np.tensordot(ws,cms,axes=([1],[3]))
        denom=joint.sum(-1)+joint.sum(-2)
        f1=np.divide(2*np.diagonal(joint,axis1=-2,axis2=-1),denom,out=np.zeros_like(denom,dtype="float64"),where=denom>0)
        return f1.mean(-1)
    obs=score_weights(np.ones((1,n),dtype=int))[0]
    assert np.allclose(obs.ravel(),[r["Macro_F1"] for r in draws],rtol=0,atol=1e-12)
    point=obs.mean(-1)
    rng=np.random.default_rng(424242)
    sampled=rng.integers(0,n,(10000,n))
    ws=(sampled[:,:,None]==np.arange(n)[None,None,:]).sum(1)
    assert (ws.sum(1)==n).all()
    bootstrap=np.concatenate([score_weights(a).mean(-1) for a in np.array_split(ws,100)],axis=0)
    supports=cms[0,0,0].sum(2)
    missing=int(((ws@supports)==0).any(1).sum())
    ix={m:METHODS.index(m) for m in METHODS}
    items=[(k,k,None) for k in METHODS]+[(a+"-"+b,a,b) for a,b in CONTRASTS]
    stats={};perseed=[];summary=[]
    for name,a,b in items:
        values=point[:,ix[a]].copy()
        boots=bootstrap[:,:,ix[a]].copy()
        if b:values-=point[:,ix[b]];boots-=bootstrap[:,:,ix[b]]
        ci=limits(boots.mean(1))
        stats[name]=dict(mean=float(values.mean()),ci=ci,by_seed=values.tolist(),sample_sd=float(values.std(ddof=1)))
        summary.append(dict(comparison=name,role="primary" if name=="B100-B0" else ("secondary" if b else "absolute"),
                            mean_Macro_F1_or_difference=values.mean(),lower95=ci[0],upper95=ci[1],training_seed_sd=values.std(ddof=1)))
        for t,seed in enumerate(SEEDS):
            lower,upper=limits(boots[:,t])
            perseed.append(dict(seed=seed,metric_or_contrast=name,Macro_F1_or_difference=values[t],lower95_speaker=lower,upper95_speaker=upper))
    save_rows(result/"summary.csv",summary);save_rows(result/"by_seed.csv",perseed)
    np.savez_compressed(result/"bootstrap.npz",speaker=actors,weights=ws,macro_f1=bootstrap,method=np.array(METHODS),seeds=np.array(SEEDS))
    train=read(R/"training_frozen.json");feat=read(R/"trusted_features/SUCCESS.json");prior=read(R/"prior_use.json")
    configs=[];cost=[]
    for seed in SEEDS:
        checks=train["checks"][str(seed)]
        for m in METHODS:
            sub,key=checks["heads"][m]
            best=read(R/f"fits/{seed}/{sub}/choices.json")[key]
            configs.append(dict(seed=seed,method=m,checkpoint=f"{sub}/{key}.pt",lr=best["lr"],epoch=best["epoch"],
                                validation_selection_score=best["score"],added_budget=checks["budget"] if m in ["B0","M0"] else 0,
                                deleted_bins_per_audio_per_epoch=3 if m=="B100" else (checks["mean_deleted_bins_B0"] if m!="E" else ""),
                                aliases_B100=(m=="M0" and checks["M0_reuses_B100"])))
        for folder in sorted((R/f"fits/{seed}").iterdir()):
            rr=read(folder/"run.json");cost.append(dict(seed=seed,phase=folder.name,seconds=rr["seconds"],allocated_MiB=rr["peak_MiB"],reserved_MiB=rr["reserved_MiB"]))
    save_rows(result/"selected_models.csv",configs)
    fitsum=sum(k["seconds"] for k in cost);fitpeak=max(k["allocated_MiB"] for k in cost)
    cost.extend([dict(seed="",phase="local_feature_extraction",seconds=feat["seconds"],allocated_MiB=feat["allocated_MiB"],reserved_MiB=feat["reserved_MiB"]),
                 dict(seed="",phase="label_free_inference",seconds=frozen["seconds"],allocated_MiB=frozen["allocated_MiB"],reserved_MiB=frozen["reserved_MiB"])])
    save_rows(result/"resource_use.csv",cost)
    ma=pd.read_csv(con/"mechanism_counts.csv")
    def probs(s):
        d=ma[(ma.split==s)&(ma.draw==0)].sort_values("y")
        return f'{100*d.requested_early.iloc[0]:.2f}% / {100*d.requested_early.iloc[-1]:.2f}%'
    gate=stats["B100-B0"]["ci"][0]>.02 and min(stats["B100-B0"]["by_seed"])>0
    def p(x):return f"{100*x:.2f}"
    def sign(x):return f"{100*x:+.2f}"
    def ci_str(st):return "［"+sign(st["ci"][0])+"，"+sign(st["ci"][1])+"］"
    zh={"B100":"完整访问，随机重遮","B0":"永久缺失","M0":"完整访问，等删除量","E":"独立视频"}
    lines=["# EmotionTalk 外部复核：关联反转时，完整训练录音的访问价值","",
           ("达到历史复核判据。" if gate else "没有达到历史复核判据。")+
           f"反转条件下，完整访问减永久缺失的 Macro-F1 为 **{sign(stats['B100-B0']['mean'])} 个百分点**，按说话人配对的 95% 区间为 **{ci_str(stats['B100-B0'])}**。判据在运行前锁定，要求三个训练种子的差均大于零，且区间下界大于 2 个百分点。","",
           "## 主要结果","",
           "表内绝对值为 Macro-F1 × 100，差值单位为百分点。每个种子先分别计算八次反转掩码下的六类 Macro-F1，再等权平均。总列对三个训练种子等权。","",
           "|训练条件或差值|"+"|".join(map(str,SEEDS))+"|三种子均值|说话人配对 95% 区间|",
           "|---|---:|---:|---:|---:|---:|"]
    for name,a,b in items:
        stat=stats[name];variable=sign if b else p
        title=zh[a]+(" − "+zh[b] if b else "")
        ci_disp=ci_str(stat) if b else "［"+"，".join(map(p,stat["ci"]))+"］"
        lines.append("|"+title+"|"+"|".join(variable(x) for x in stat["by_seed"]+[stat["mean"]])+"|"+ci_disp+"|")
    lines+=["","**等删除量对照。** 完整访问的对照与永久缺失组，在同一种子、同一训练轮次、同一条录音中删除的段数逐项一致，两者在反转条件下相差 "+
            sign(stats["M0-B0"]["mean"])+" 个百分点，区间为 "+ci_str(stats["M0-B0"])+"。这项对照约束了删除量，仍允许两组保留不同的声音，也允许验证集选中不同的停止轮次。",""]
    for m in ["B100","B0","M0"]:
        stt=stats[m+"-E"]
        finding="区间完全在零以上" if stt["ci"][0]>0 else ("区间完全在零以下" if stt["ci"][1]<0 else "区间包含零")
        lines.append(f"- {zh[m]}相对独立视频为 {sign(stt['mean'])} 个百分点，{finding}。")
    lines+=["","## 历史使用、样本与互斥划分","",
           f"此前独立的七类视听研究在 EmotionTalk 开发集比较过 {len(prior['historical_validation_models'])} 个基线条目，使用过验证集选参，并在同一批说话人的 {prior['old_test_n']:,} 条七类测试录音上做过最终评价。原项目第一至八阶段本次检索的 {prior['earlier_missingness_code_protocol_files']} 份代码或协议中，发现 {len(prior['matches_in_that_scope'])} 份包含 EmotionTalk。当前结果应描述为在已使用过的外部语料上的探索性协议复核。新实验训练了自己的分类头，旧测试预测与指标没有进入本轮选参。","",
           "从官方多模态发布包逐条读取 19,250 个标签。沿用原任务的愤怒、厌恶、恐惧、高兴、中性、悲伤六类，排除惊讶。按说话人共现重建录制组连通分量，并核对每个录制组内的对话编号。官方说明中跨验证与测试的 02、13 均只归入测试。保留先前视听研究的互斥划分。","",
           "|划分|说话人|对话|保留录音|排除惊讶|","|---|---|---:|---:|---:|"]
    for split,title in [("train","训练"),("val","验证"),("test","测试")]:
        d=spl["roles"][split]
        lines.append(f'|{title}|'+ "、".join(f"{a:02d}" for a in d["speakers"])+f'|{d["conversations"]}|{d["n"]:,}|{d["dropped_surprise"]:,}|')
    lines+=["","说话人、录制组和具体对话的跨划分交集均为空。测试有 6 位说话人、4 个录制组、2 个说话人连通分量。同一对话双方仍可相关，区间只刻画这批模型与掩码固定时测试说话人抽样的不确定性。区间不能代表重新选取对话群体、训练语料或外部设备带来的波动。","",
            "## 缺失机制与数据权限","",
            f"每条录音按原始采样点切为 8 个不重叠等长段，丢弃末尾不足 8 个采样点的余数。通道取均值，各段独立重采样、标准化并送入冻结 WavLM；768 维特征与该段 log RMS 合并。插入或删除一个段不会通过重采样或编码影响其他段。已做改变中间三段后五个保留段编码逐值相同的检查。视觉沿用相同录音的 16 帧人脸上下文 CLIP 特征与既定回退，共 1,536 维。六类标签来自发布的多模态标注。","",
            f"构造程序使用标签分配人工缺口。历史加法配额直接用于此语料给出的早缺口概率范围为 {ma.old_additive.min():.4f} 至 {ma.old_additive.max():.4f}。运行前改为共同的对数胜算偏移，保留两类组早晚缺口的胜算比 81（反转时为 1/81），所有划分内早晚缺口总数相差至多一条；类内整数配额以最大余数法分配。前三类／后三类的早缺口目标概率，训练为 {probs('train')}，验证为 {probs('val')}，反转测试为 {probs('test')}。精确的类别×起点频数见 construction/mechanism_counts.csv。调整前后的构造概率有所区别，估计对象是本次锁定的反转机制。","",
            "两组使用相同训练样本、说话人、视频、局部编码、分类头与训练顺序。训练标准化统计始终只用初始五个可见段与训练集视频。永久缺失包把初始缺口的特征物理置零，加载器的文件许可仅包括本组训练和验证包以及必要的开发选择记录。完整访问组可从完整局部段重新抽取缺口，每次仍删三段。验证录音只交付一个固定缺口。测试推理仅访问指定起点的五个可见段和视频，逐项检查覆盖，冻结预测并记录哈希后才与标签联结。","",
            "## 选参与计算","",
            "采用历史第二阶段配置，冻结编码器，融合头为 64 单元 ReLU MLP。视频基线单独训练 64 单元 MLP。训练 24 轮、批次 256、AdamW 权重衰减 0.001。基础学习率候选为 0.0003、0.001、0.003。所有融合组使用同一种子的固定缺口开发候选选出的学习率。永久缺失组的追加单段预算仅从 0、0.25、1 中选。验证集使用历史的三种投影中的最差 Macro-F1 选轮次和预算，独立视频用验证 Macro-F1 选参。最终测试只评价反转。","",
            "|训练种子|永久缺失追加概率|每条每轮平均删除段数（永久／等量）|等量对照复用完整访问预测|","|---|---:|---:|---|"]
    for s in SEEDS:
        ck=train["checks"][str(s)]
        lines.append(f'|{s}|{ck["budget"]:g}|{ck["mean_deleted_bins_B0"]:.3f} / {ck["mean_deleted_bins_M0"]:.3f}|'+("是" if ck["M0_reuses_B100"] else "否")+"|")
    lines+=["","固定一次初始训练缺口与一次验证缺口，三个历史训练种子分别为 20260929、20260930、20261001。八次测试缺口采样使用 97123 至 97130，在所有模型间共享。同一句话重复遮挡仍是一条录音。按说话人配对有放回抽样 10,000 次，种子 424242。每次抽样携带该说话人全部录音及八次掩码，再按上述规则求差与百分位区间。固定六类，分母为零的类该次 F1 记零。"+
            f"有 {missing} 次抽样缺少至少一个真实类别。次要差值使用普通探索性区间。","",
            f"本轮 GPU 为 {feat['device']}。重新提取局部音频以及核对视频耗时 {feat['seconds']/60:.1f} 分钟，峰值已分配显存 {feat['allocated_MiB']:.0f} MiB。模型拟合进程合计 {fitsum/60:.1f} 分钟，最大峰值 {fitpeak:.0f} MiB。无标签推理耗时 {frozen['seconds']:.1f} 秒，峰值 {frozen['allocated_MiB']:.0f} MiB。各阶段 CUDA 保留和已分配显存分别存档。","",
            "## 结论与复现材料","",
            ("这项复核支持在本次合成反转条件下访问训练原音可带来有实际幅度的收益。" if gate else
             "本次数据未达到事前规定的实质效应复核门槛。论文应保留三种子的效应量、区间与视频对照，限制跨语料推广的表述。")+
            "等量处理控制每条录音删除的时长，重遮挡仍会改变留下的声音；本实验无法从差值中分离缺口提示、实际语音信息和训练覆盖各自的贡献。真实采集缺失的表现还需独立证据。","",
            "协议与时间戳见 design_lock.json、analysis_lock.json。prior_use.json、split.csv 和 construction/split_lock.json 记录历史证据、逐条划分和哈希。训练清单、逐条初始及反转掩码在 construction，预处理、训练选择、每轮最终掩码和访问日志在 fits。training_frozen.json 记录逐录音等量检查。无标签分数和预测在 predictions，预测冻结记录在 predictions_frozen.json。训练命令在 commands.jsonl，复跑入口见 run.ps1。逐种子与逐次采样指标、配对区间、说话人混淆矩阵及资源记录在 results。"]
    report=R/"EmotionTalk外部复核报告.md"
    with report.open("x",encoding="utf8") as h:h.write("\n".join(lines)+"\n")
    dump(result/"evaluation.json",dict(utc=now(),seconds=time.perf_counter()-tic,python=platform.python_version(),
         seed=424242,draws=10000,missing_class_draws=missing,cols=list(METHODS),seeds=SEEDS,stats=stats,
         decision=gate,sklearn_all_96_draw_scores_verified=True,sha256={p.name:sha(p) for p in [*result.iterdir(),report] if p.is_file()}))
    print("Completed report",report,flush=True)
if __name__=="__main__":run()
