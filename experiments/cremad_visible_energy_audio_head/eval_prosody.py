"""Final paired scoring on historical CREMA-D labels, after label-free inference is sealed."""
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parent
MASK_SEEDS = (731035, 731036, 731037)
TRAIN_SEEDS = (20260929, 20260930, 20261001)
REPEATS = [(mask, seed) for mask in MASK_SEEDS for seed in TRAIN_SEEDS]
METHODS = ("prosody", "sham", "equal", "video")
PANELS = ("reverse", "keep")
CONTRASTS = (("prosody", "equal"), ("prosody", "sham"), ("prosody", "video"),
             ("sham", "equal"), ("equal", "video"))
LABELS = {"prosody":"真实声能配对", "sham":"句内打乱配对", "equal":"历史等权头", "video":"独立视频"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for block in iter(lambda: handle.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def macro(cm):
    denom = cm.sum(-1) + cm.sum(-2)
    return np.divide(2 * np.diagonal(cm, axis1=-2, axis2=-1), denom,
                     where=denom > 0, out=np.zeros(denom.shape, dtype=float)).mean(-1)


def method_label(key):
    return " − ".join(LABELS[k] for k in key.split("-"))


def fmt(x, signed=False):
    return f"{x*100:+.2f}" if signed else f"{x*100:.2f}"


def interval(row, signed=True):
    return f"{fmt(row.estimate,signed)} ［{fmt(row.lo,signed)}，{fmt(row.hi,signed)}］"


def report(root, summary, wide, info):
    table = summary.set_index(["panel","contrast"])
    main = table.loc["reverse","prosody-equal"]
    mech = table.loc["reverse","prosody-sham"]
    keep = table.loc["keep","prosody-equal"]
    if info["primary_stable"] and info["mechanism_stable"]:
        decision = "反转下真实配对同时稳定胜过等权头与打乱配对，值得在未参与构思的语料或说话人上独立复核。"
    elif info["primary_stable"]:
        decision = "反转下相对等权头的收益达到标准；相对打乱配对的差异未达到同一标准。现有结果尚不能把收益归因于声能与相应语音片段的对应关系，建议停止扩展此分支。"
    elif info["mechanism_stable"]:
        decision = "真实配对稳定胜过打乱配对，但未达到相对既有等权头的主收益标准。保留等权头，停止扩展此分支。"
    else:
        decision = "相对等权头的主比较与相对打乱配对的机制对照均未达到稳定收益标准。保留等权头，停止扩展此分支。"
    lines = ["# CREMA-D 可见段相对声能与局部表征的协方差实验","",decision,"",
             f"关联反转时，真实声能配对减历史等权头的 Macro-F1 差值为 **{interval(main)}** 个百分点，"
             f"九个配对中 {int(main.positive)}/9 为正。真实配对减打乱配对为 **{interval(mech)}** 个百分点，"
             f"{int(mech.positive)}/9 为正。","",
             "## 模型改动与信息权限","",
             "五个可见音频片段分别提供冻结 WavLM 表征及各段的 log RMS。保留第七阶段等权音频头及独立视频头。"
             "新增分支汇集段内表征与句内相对声能共同变化的信息，输出六类分数增量。"
             "机制对照使用同容量、同训练预算的分支，并在同一条录音的五个可见段内部固定打乱相对声能与片段的对应关系。"
             "声能只能表征部分幅度变化，也会受到发音内容和噪声等影响。该指标不能辨识真实情绪证据、基频或完整韵律。","",
             "## 主比较、机制对照与保持条件","",
             "绝对分为 Macro-F1 × 100，差值为百分点。括号内为按测试说话人配对的 95% 百分位区间。","",
             "|方法或比较|关联反转|关联保持|","|---|---:|---:|"]
    for key in [*METHODS, *[f"{a}-{b}" for a,b in CONTRASTS]]:
        lines.append("|"+method_label(key)+"|"+"|".join(interval(table.loc[c,key],"-" in key) for c in PANELS)+"|")
    lines += ["",f"以历史等权头减新头定义保持条件下的代价，正数代表损失。点估计为 {fmt(-keep.estimate,True)} 个百分点，"
              f"区间为 ［{fmt(-keep.hi,True)}，{fmt(-keep.lo,True)}］。反转时新头相对独立视频为 "
              f"{interval(table.loc['reverse','prosody-video'])} 个百分点。","",
              "## 九个配对重复","",
              "|掩码种子|训练种子|反转·新头|反转·打乱|反转·等权|反转·视频|反转·新头减等权|反转·新头减打乱|保持·新头减等权|",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (m,t), row in wide.iterrows():
        cells = [str(m),str(t)] + [fmt(row["reverse",a]) for a in METHODS]
        cells += [fmt(row[c,k],True) for c,k in (("reverse","prosody-equal"),("reverse","prosody-sham"),("keep","prosody-equal"))]
        lines.append("|"+"|".join(cells)+"|")
    lines += ["","## 评价范围与结果核查","",
              "沿用 CREMA-D 六类历史主分析集合。训练、验证、测试有 4,485、1,468、1,456 条录音，分别来自 55、18、18 位互斥说话人。"
              "训练使用 A 组类别相关永久缺口，每条录音八段中连续缺三段。测试只采用预先确定的关联反转和保持条件。"
              "两种条件各有八次锁定掩码采样，所有方法共享相同录音和掩码。","",
              "测试预测在读标签前冻结。按每个训练重复、每次测试采样分别计算六类 Macro-F1，然后等权平均八次采样。"
              "在每一配对中求差，再等权平均九项。按 18 位测试说话人配对重采样 10,000 次，种子 424242。"
              "每一次在所有模型、训练重复和测试遮挡中共享同一说话人权重，保留该说话人的全部录音与版本。"
              "区间反映给定已有九组模型和测试掩码时测试说话人抽样的变异，九次训练及重复掩码均不增加独立说话人数。"
              "稳定方向要求九个配对均为正，且配对区间下界大于零。主项以外的区间是未作多重比较校正的探索性区间。","",
              f"历史等权头及视频基线逐条预测已核对。重算历史指标和区间的最大绝对差为 {info['historical_max_error']:.2g}。"
              f"独立用 scikit-learn 从逐条标签和预测计算全部原始采样分数，并抽查说话人重采样，最大绝对差为 {info['sklearn_max_error']:.2g}。","",
              "本轮在已参与研究设计的 CREMA-D 上进行，结论适用于上述永久合成缺失与现有冻结编码器。"
              "逐种子效应、单次掩码分数、说话人配对区间和两类种子的边际均值在 analysis 目录。"]
    path = root / "CREMA-D_可见段相对声能实验报告.md"
    with path.open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    return path


def run(root):
    tic = time.perf_counter()
    project = next(p for p in root.parents if (p/"STATUS.md").is_file() and (p/"protocol_lock.json").is_file())
    s7 = project/"stage7_segment_visibility_weighting"
    s4 = project/"stage4_mask_prior_correction/CREMA-D"
    pred_dir = root/"predictions"
    files = read_json(root/"predictions_frozen.json")["files"]
    assert {f"{m}_{t}.npz" for m,t in REPEATS} <= set(files)
    for name,digest in files.items():
        assert Path(name).name == name and sha(pred_dir/name) == digest
    assert (pred_dir/"receipt.json").is_file()
    out = root/"analysis"
    out.mkdir(exist_ok=False)
    truth_path = s4/"evaluation_inputs/truth_final_evaluation_only.csv"
    mask_path = s4/"evaluation_inputs/locked_test_masks.npz"
    boot_path = s4/"analysis/cluster_draws.npz"
    hist_in = read_json(s7/"inputs_sha256.json")
    hist_out = read_json(s7/"result_sha256.json")
    historical_predictions = read_json(s7/"predictions_frozen.json")["files"]
    for p in (truth_path,mask_path,boot_path):
        assert sha(p) == hist_in[str(p)]
    for name in ("analysis/repeat_metrics.csv","analysis/intervals.csv"):
        assert sha(s7/name) == hist_out[name]
    truth = pd.read_csv(truth_path)
    ids = truth.idx.to_numpy()
    labels = truth.y.to_numpy()
    actors, speaker_index = np.unique(truth.actor, return_inverse=True)
    assert len(actors)==18 and len(np.unique(ids))==len(ids)==1456
    assert np.array_equal(np.unique(labels),np.arange(6))
    with np.load(mask_path, allow_pickle=False) as z:
        assert np.array_equal(ids,z["idx"])
        masks = {c:np.stack([z[f"{c}_{i}"] for i in range(8)]) for c in PANELS}
    with np.load(boot_path, allow_pickle=False) as z:
        assert np.array_equal(actors,z["actors"])
        weights = z["multiplicities"].astype(float)
    draws = np.random.default_rng(424242).integers(len(actors),size=(10000,len(actors)))
    assert np.array_equal(weights,np.stack([np.bincount(row,minlength=len(actors)) for row in draws]))
    prior = pd.read_csv(s7/"analysis/repeat_metrics.csv").set_index(["mask","training","method","panel"])
    prior_ci = pd.read_csv(s7/"analysis/intervals.csv").set_index(["contrast","panel","metric"])
    points, boot, per_draw = {}, {}, []
    idx = np.arange(len(labels))
    historical_error = 0.
    external_error = 0.
    for mask,seed in REPEATS:
        name = f"{mask}_{seed}.npz"
        ref_files = [s7/"predictions"/f"video_{seed}.npz",s7/"predictions"/name]
        for f in ref_files:
            assert sha(f) == historical_predictions[f.name]
        with np.load(ref_files[0],allow_pickle=False) as video,np.load(ref_files[1],allow_pickle=False) as equal:
            assert np.array_equal(video["idx"],ids) and np.array_equal(equal["idx"],ids)
            references = {"equal":equal["pred_equal"],"video":np.broadcast_to(video["pred"],(6,len(ids)))}
        with np.load(pred_dir/name,allow_pickle=False) as z:
            assert np.array_equal(z["idx"],ids) and np.array_equal(z["starts"],np.arange(6)) and np.array_equal(z["classes"],np.arange(6))
            for method in METHODS:
                logits=z[method]
                assert logits.shape==(6,len(ids),6) and np.isfinite(logits).all()
                guesses=logits.argmax(-1)
                if method in references:
                    assert np.array_equal(guesses,references[method])
                for panel,starts in masks.items():
                    pred=guesses[starts,idx]
                    matrices=np.stack([np.bincount(speaker_index*36+labels*6+p,minlength=len(actors)*36).reshape(-1,6,6) for p in pred])
                    assert np.all(matrices.sum((1,2,3))==len(ids))
                    vals=macro(matrices.sum(1))
                    sklearn_vals=np.array([f1_score(labels,p,labels=range(6),average="macro",zero_division=0) for p in pred])
                    external_error=max(external_error,np.max(np.abs(vals-sklearn_vals)))
                    per_draw.extend(dict(mask=mask,training=seed,method=method,panel=panel,draw=i,MacroF1=v) for i,v in enumerate(vals))
                    key=(mask,seed,method,panel)
                    points[key]=vals.mean()
                    if method in references:
                        historical_error=max(historical_error,abs(points[key]-prior.loc[key,"MacroF1"]))
                    totals=matrices.transpose(1,0,2,3).reshape(len(actors),-1).astype(float)
                    boot[key]=np.concatenate([macro((w@totals).reshape(-1,8,6,6)).mean(1) for w in np.array_split(weights,20)])
                    checked=np.mean([f1_score(labels,p,labels=range(6),average="macro",sample_weight=weights[0,speaker_index],zero_division=0) for p in pred])
                    external_error=max(external_error,abs(checked-boot[key][0]))
    assert max(historical_error,external_error)<1e-12
    summary, repeats, distributions=[],[],{}
    for panel in PANELS:
        for a,b in [*[(a,None) for a in METHODS],*CONTRASTS]:
            key=a if b is None else a+"-"+b
            scores=np.array([points[m,t,a,panel] for m,t in REPEATS])
            samples=np.stack([boot[m,t,a,panel] for m,t in REPEATS])
            if b is not None:
                scores-=np.array([points[m,t,b,panel] for m,t in REPEATS])
                samples-=np.stack([boot[m,t,b,panel] for m,t in REPEATS])
            dist=samples.mean(0)
            distributions[f"{panel}_{key}"]=dist
            lo,hi=np.quantile(dist,[.025,.975])
            role={("reverse","prosody-equal"):"primary",("reverse","prosody-sham"):"mechanism"}.get((panel,key),"secondary")
            summary.append(dict(panel=panel,contrast=key,role=role,estimate=scores.mean(),lo=lo,hi=hi,
                                positive=int((scores>0).sum()),sd_across_nine=scores.std(ddof=1)))
            bounds=np.quantile(samples,[.025,.975],axis=1)
            repeats.extend(dict(mask=m,training=t,panel=panel,contrast=key,estimate=scores[j],lo=bounds[0,j],hi=bounds[1,j])
                           for j,(m,t) in enumerate(REPEATS))
            if key in ("equal","video","equal-video"):
                ref=prior_ci.loc[key,panel,"MacroF1"]
                historical_error=max(historical_error,np.max(np.abs([scores.mean()-ref.estimate,lo-ref.lo,hi-ref.hi])))
    assert max(historical_error,external_error)<1e-12
    summary=pd.DataFrame(summary)
    repeats=pd.DataFrame(repeats)
    wide=repeats.pivot(index=["mask","training"],columns=["panel","contrast"],values="estimate")
    flat=wide.copy()
    flat.columns=[panel+"_"+contrast for panel,contrast in flat.columns]
    primary=summary[summary.role=="primary"].iloc[0]
    mechanism=summary[summary.role=="mechanism"].iloc[0]
    info=dict(utc=datetime.now(timezone.utc).isoformat(),recordings=len(ids),actors=actors.tolist(),speakers=len(actors),
              bootstrap=len(weights),conditional_on_existing_models_and_masks=True,historical_max_error=float(historical_error),
              sklearn_max_error=float(external_error),primary_stable=bool(primary.positive==9 and primary.lo>0),
              mechanism_stable=bool(mechanism.positive==9 and mechanism.lo>0),seconds=time.perf_counter()-tic)
    pd.DataFrame(per_draw).to_csv(out/"draw_metrics.csv",index=False)
    summary.to_csv(out/"paired_intervals.csv",index=False)
    repeats.to_csv(out/"all_repeats.csv",index=False)
    flat.to_csv(out/"nine_pairs.csv")
    marg=[]
    paired=repeats[repeats.contrast.str.startswith("prosody-")]
    for axis in ("mask","training"):
        df=paired.groupby([axis,"panel","contrast"],as_index=False).estimate.mean()
        marg.append(df.rename(columns={axis:"seed"}).assign(source=axis))
    pd.concat(marg,ignore_index=True).to_csv(out/"seed_marginals.csv",index=False)
    np.savez_compressed(out/"bootstrap.npz",actors=actors,multiplicities=weights.astype("int8"),**distributions)
    report_path=report(root,summary,wide,info)
    info["sha256"]={p.relative_to(root).as_posix():sha(p) for p in [*sorted(out.iterdir()),report_path] if p.is_file()}
    with (out/"receipt.json").open("x",encoding="utf8") as f:
        json.dump(info,f,ensure_ascii=False,indent=2)
    print(summary[summary.role.isin(["primary","mechanism"])].to_string(index=False),flush=True)
    print(report_path,flush=True)


if __name__=="__main__":
    run(ROOT)

