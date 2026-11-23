"""Render the locked results and preserve small historical evaluation inputs for audit."""
from pathlib import Path
import hashlib
import html
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
HIST = ROOT.parent / "stage4_mask_prior_correction" / "CREMA-D"
NAMES = dict(sentence="① 仅整句", equal="② 等权片段", record="③ 按整条录音加权",
             segment="④ 按可见片段加权", video="独立视频", fixed="历史固定校正")
PANELS = dict(six="六起点均衡", keep="关联保持", unlink="关联解除", reverse="关联反转", worst="最差条件")
MAIN = ["segment-equal", "segment-record", "equal-sentence"]
LABELS = dict(zip(MAIN, ["④−②", "④−③", "②−①"]))
CLASSES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
REPORT = "第七阶段_可见片段加权_实验报告.html"
REPEATS = "第七阶段_九组主比较.csv"
INTERVALS = "第七阶段_配对区间.csv"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def table(headers, rows):
    def cell(tag, value):
        return f"<{tag}>{html.escape(str(value))}</{tag}>"
    head = "".join(cell("th", x) for x in headers)
    body = "".join("<tr>" + "".join(cell("td", x) for x in row) + "</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

def details(title, content):
    return f"<details><summary>{html.escape(title)}</summary>{content}</details>"

def pp(x):
    return f"{x*100:+.2f}".replace("-", "−")

def pct(x):
    return f"{x*100:.2f}"

def copy_checked(src, dst):
    if dst.exists():
        assert sha(src)==sha(dst), dst
    else:
        shutil.copyfile(src, dst)

def save_arrays(path, **arrays):
    if path.exists():
        with np.load(path) as old:
            assert set(old.files)==set(arrays) and all(np.array_equal(old[k],v) for k,v in arrays.items()), path
    else:
        np.savez_compressed(path, **arrays)

def keep_reference(masks, seeds):
    dest = ROOT / "evaluation_inputs"
    dest.mkdir(exist_ok=True)
    for p in [HIST/"evaluation_inputs/locked_test_masks.npz", HIST/"evaluation_inputs/truth_final_evaluation_only.csv",
              HIST/"analysis/cluster_draws.npz"]:
        copy_checked(p, dest/p.name)
    for m in masks:
        src = HIST/f"audit/train_{m}.csv.gz"
        copy_checked(src, dest/src.name)
        for t in seeds:
            with np.load(HIST/f"scores/{m}_{t}/A.npz") as z:
                scores = z["main"]
                save_arrays(dest/f"historical_fixed_{m}_{t}.npz", idx=z["idx"], start=z["start"],
                                    classes=z["class_id"], logits=scores, pred=scores.argmax(axis=2))
    vdir = ROOT.parent/"stage3_fixed_mask_assignment/CREMA-D/inputs/val.npz"
    with np.load(vdir) as z:
        save_arrays(dest/"validation_positions.npz",idx=z["idx"],slots=z["slots"])
    for t in seeds:
        base = ROOT.parent/f"stage2_train_access/fits/{t}/shared_0"
        copy_checked(base/"E.pt",dest/f"frozen_video_{t}.pt")
        with np.load(base/"scale.npz") as z:
            save_arrays(dest/f"video_scale_{t}.npz",vm=z["vm"],vst=z["vst"])

def publish():
    assert not any((ROOT/name).exists() for name in [REPORT,INTERVALS,"result_sha256.json"])
    design = read(ROOT/"design_lock.json")
    cfg = read(ROOT/"config_lock.json")
    protocol = read(ROOT/"protocol.json")
    check = read(ANALYSIS/"verification.json")
    rec = read(ANALYSIS/"receipt.json")
    assert len(list((ROOT/"fits").glob("*/*.pt")))==36 and len(read(ROOT/"predictions_frozen.json")["files"])==12
    assert all(sha(ROOT/k)==h for k,h in cfg["code"].items())
    masks,seeds=protocol["assignment"],protocol["training"]
    keep_reference(masks,seeds)
    intervals=pd.read_csv(ANALYSIS/"intervals.csv").set_index(["contrast","panel","metric"])
    repeats=pd.read_csv(ANALYSIS/"repeat_metrics.csv")
    diffs=pd.read_csv(ANALYSIS/"paired_differences.csv")
    marg=pd.read_csv(ANALYSIS/"seed_marginals.csv").set_index(["axis","seed","panel","contrast"])
    starts=pd.read_csv(ANALYSIS/"start_metrics.csv")
    cells=pd.read_csv(ROOT/"weights/cell_counts.csv")
    weights=pd.read_csv(ROOT/"weights/summary.csv")
    fair=pd.read_csv(ROOT/"training_fairness.csv")
    log=[json.loads(line) for line in (ROOT/"commands.jsonl").read_text(encoding="utf8").splitlines()]
    def ci(name,panel="six",metric="MacroF1"):
        r=intervals.loc[name,panel,metric]
        return f"{pp(r.estimate)} [{pp(r.lo)}, {pp(r.hi)}]"
    def estimate(name,panel,metric):
        return intervals.loc[name,panel,metric].estimate
    def description(name):
        return " 减 ".join(NAMES[k] for k in name.split("-"))
    page=["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>永久缺失训练音频的片段加权实验</title>",
    """<style>body{max-width:1060px;margin:40px auto;padding:0 20px;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#162d38;background:#fff}h1,h2,h3{line-height:1.35}h1{font-size:2em}h2{margin-top:1.7em;border-bottom:1px solid #b9c9ca;padding-bottom:6px}p{max-width:90ch}.scroll{overflow-x:auto}table{border-collapse:collapse;margin:8px 0 20px;font-size:.92rem;font-variant-numeric:tabular-nums}th,td{padding:6px 10px;border-bottom:1px solid #d3dedf;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#e7f0ef}summary{cursor:pointer;color:#07574d;font-weight:600}details{margin:12px 0}.decision{border-left:4px solid #217b68;padding:7px 14px;background:#f0f7f4}code{overflow-wrap:anywhere}small{color:#43575d}@media print{details>*{display:block}.scroll{overflow:visible}body{max-width:none}}</style><body>""",
    "<h1>永久缺失训练音频时，按可见片段加权有额外收益吗？</h1><p>第七阶段 · CREMA-D 探索性配对实验 · 1,456 条历史测试录音，18 位测试说话人，36 个新训练的音频头。</p>",
    "<div class='decision'><strong>结论与停止决定</strong><p>片段弱监督改善了关联反转和最差条件，同时降低了关联保持表现。在六起点均衡面板上，其稳定收益尚未建立。按可见概率加权减少了大权重的集中程度，但相对等权和整条录音加权的平均改善都不足 0.2 个百分点，两项主比较均未达到预设标准。建议结束本轮模型开发。</p></div>",
    "<h2>两项主比较与弱监督对照</h2><p>差值单位为 Macro-F1 百分点。括号内为按说话人聚类的配对 95% 区间，正向次数按九组配对计算。</p>"]
    page.append(table(["比较","六起点均衡差值 [95% 区间]","正向配对","范围（百分点）"],[
        [description(x),ci(x),f"{int(intervals.loc[x,'six','MacroF1'].positive)}/9",
         f"{pp(intervals.loc[x,'six','MacroF1'].min_repeat)} 至 {pp(intervals.loc[x,'six','MacroF1'].max_repeat)}"] for x in MAIN]))
    page.append(f"<p>② 相对 ① 在关联反转和最差条件下分别为 {ci('equal-sentence','reverse')} 和 {ci('equal-sentence','worst')}，在关联保持下为 {ci('equal-sentence','keep')}。④ 相对 ② 在反转下为 {ci('segment-equal','reverse')}，但相对 ③ 仅为 {ci('segment-record','reverse')}。这些条件比较均属探索性。</p>")
    page.append(f"<p>④ 在均衡面板相对独立视频为 {ci('segment-video')}，九组均为正。相对历史固定校正为 {ci('segment-fixed')}。这支持当前模型从剩余音频获得额外识别收益。历史固定校正采用第四阶段的拼接 MLP、α＝λ＝T＝1，两种模型结构不同，比较涵盖整套方法的差异。</p>")
    page.append("<h2>各条件识别表现</h2><p>单元格依次为 Macro-F1 / UAR（%）。先在每个面板版本独立评分，再对版本、九组种子等权平均。最差条件按各指标在保持、解除、反转三者中取最小值。</p>")
    page.append(table(["方法",*PANELS.values()],[[name,*[pct(estimate(k,p,"MacroF1"))+" / "+pct(estimate(k,p,"UAR")) for p in PANELS]] for k,name in NAMES.items()]))
    comp=list(dict.fromkeys(diffs.contrast))
    for metric in ["MacroF1","UAR"]:
        page.append(details(f"全部组间及参照比较 · {metric} 差值与配对区间（百分点）",table(["比较",*PANELS.values()],
                    [[description(c),*[ci(c,p,metric) for p in PANELS]] for c in comp])))
    page.append(details("均衡面板的各类召回率（%）",table(["方法",*CLASSES],
            [[n,*[pct(estimate(k,"six",c)) for c in CLASSES]] for k,n in NAMES.items()])))
    startmeans=starts.groupby(["method","start"])[["MacroF1","UAR"]].mean()
    page.append(details("逐起点的 Macro-F1 / UAR（%）",table(["方法",*list(range(6))],[[n,*[
        " / ".join(map(pct,startmeans.loc[k,j])) for j in range(6)]] for k,n in NAMES.items()])))
    page.append("<h2>九组种子配对</h2><p>前四个结果为均衡面板 Macro-F1（%），后三列为差值（百分点）。保留两位小数，差值由未舍入的指标计算。</p>")
    ab=repeats.query("panel=='six'").set_index(["mask","training","method"])
    delta=diffs.query("panel=='six'").set_index(["mask","training","contrast"])
    headers=["掩码种子","训练种子",*[NAMES[k]+" (%)" for k in list(NAMES)[:4]],*[LABELS[x]+" (百分点)" for x in MAIN]]
    rawrows=[];displayrows=[]
    for m in masks:
        for t in seeds:
            scores=[ab.loc[m,t,k].MacroF1 for k in list(NAMES)[:4]]
            differences=[delta.loc[m,t,k].MacroF1 for k in MAIN]
            rawrows.append([m,t,*[100*x for x in scores+differences]])
            displayrows.append([m,t,*map(pct,scores),*map(pp,differences)])
    repeat_bytes=pd.DataFrame(rawrows,columns=headers).to_csv(index=False).encode("utf-8-sig")
    if (ROOT/REPEATS).exists():
        assert (ROOT/REPEATS).read_bytes().splitlines()==repeat_bytes.splitlines()
    else:
        (ROOT/REPEATS).write_bytes(repeat_bytes)
    page.append(table(headers,displayrows))
    page.append(details("分别按掩码种子与训练种子汇总（均衡面板 Macro-F1 差值，百分点）",table(["固定因素","种子",*LABELS.values()],
        [[{"mask":"掩码分配","training":"初始化与批次顺序"}[axis],s,*[pp(marg.loc[(axis,s,"six",c),"MacroF1"]) for c in MAIN]] for axis,ls in [("mask",masks),("training",seeds)] for s in ls])))
    page.append("<h2>训练数据、模型与访问边界</h2>"
        "<p>沿用历史主分析集合。训练、验证、测试分别有 4,485、1,468、1,456 条录音，对应 55、18、18 位互不重叠的说话人。历史未进入配对缓存的 33 条录音继续排除。数据来源及交付包已通过项目状态记录、来源代码、官方 MP3 特征完成记录、第三阶段构造清单与第四阶段输入哈希核对。</p>"
        "<p>原始定义为八个等长段，每段独立进入冻结 WavLM，局部输出与该段的对数 RMS 组成 769 维向量。每个 A 组交付包对每条录音只保留五段，已逐条验证原位置编号严格递增、取值 0–7，余下三个位置连续，起点 0–5，并与阶段四初始掩码逐条核对。三个掩码种子共享训练录音。验证使用历史固定缺口面板（种子 417301，在类别内平衡起点）。</p>"
        "<p>共享音频头为 769→64→6 的单隐藏层 ReLU MLP，49,670 个可训练参数。每个位置调用同一个头，输入只含局部音频特征。句级分数等于五组音频 logits 的均值加上同训练种子的独立冻结视频 logits。视频头为 1,536→64→6。各组整句交叉熵权重均为 1。②③④另加五段音频 logits 对整句标签的加权交叉熵，批内按实际片段数 5B 取均值。①辅助系数为零。整句标签提供弱监督，片段本身的情绪并未标注。</p>"
        "<p>训练进程从 A 组及验证包解出五段局部特征、视频、录音索引和标签，从权重包只解出录音索引及对齐的两组权重。位置编号只用于权重统计和一致性审计。音频均值与标准差仅由当前分配种子的 22,425 个训练可见段拟合。视频使用历史冻结参数及其视频标准化参数。进程日志保存了对完整训练缓存、测试输入和标签等七类路径的拒读探测。训练始终使用初始交付的五段。</p>")
    page.append("<h2>权重、支持与有效样本量</h2><p>以每类六个起点等概率为参考。③ 对类别 y、起点 m 使用 (1/6)/(n[y,m]/n[y])，同一录音五段同权。④ 对位置 j 使用 r[j]/(v[y,j]/n[y])。v[y,j] 是该类有位置 j 可见的录音数。枚举六个起点得到 r = (5,4,3,3,3,3,4,5)/6。所有分母都由对应掩码种子的训练录音计数一次得到。</p>"
        "<p>两种权重分别在训练集全部可见段上归一到均值 1。三个种子归一化因子均为 1，所有类别×起点及类别×位置都有训练支持，未平滑或截断。② 的片段有效样本量为 22,425。按片段算的 Kish 有效样本量为 (Σw)²/Σw²；按录音算时先将每条的五个权重相加。两者用于描述权重集中程度，推断的抽样单位仍为说话人。</p>")
    page.append(table(["掩码种子","加权单位","原始及归一权重范围","零支持格数","片段 ESS","录音 ESS"],
        [[r.mask,{"segment":"④ 片段","record":"③ 录音"}[r.weight_type],f"{r.raw_min:.3f}–{r.raw_max:.3f}",r.zero_cells,f"{r.ess_segments:,.1f}",f"{r.ess_record_totals:,.1f}"] for r in weights.itertuples()]))
    page.append("<p>在本训练样本上，固定类别和可见位置后，③ 权重的条件均值等于 ④ 权重，最大数值误差小于 3×10⁻¹⁵。④ 因而能有更均匀的权重，但这种性质本身无法保证分类收益，也无法恢复被删声音。</p>")
    for m in masks:
        tables=[]
        for key,desc in [("record","③ 类别 × 起点"),("segment","④ 类别 × 可见位置")]:
            subset=cells[(cells["mask"]==m)&(cells.weight_type==key)]
            counts=subset.pivot(index="emotion",columns="index",values="n")
            totals=subset.groupby("emotion").class_n.first()
            tables.append("<p>"+desc+"</p>"+table(["类别","该类总录音",*counts.columns.tolist()],[[c,int(totals[c]),*counts.loc[c].astype(int)] for c in CLASSES]))
        page.append(details(f"掩码种子 {m} 的全部原始计数","".join(tables)))
    page.append("<h2>锁定、配对与核验</h2><p>先用 731035 × 20260929 在开发数据上跑通四组，再一次性选择全组共同配置。候选学习率 0.0003、0.001，轮数 6、12，正辅助系数 0.25、1。以四组验证 Macro-F1 等权均值最高为准，① 对不同辅助系数复用。选中学习率 0.001、12 轮、辅助系数 0.25，开发均值 62.94%。使用 AdamW、权重衰减 0.001、批量上限 256。学习率和轮数位于网格边缘，结论限于这次有限的开发预算。每个配对内四组共享初始化与每轮批次顺序，逐一核对哈希。开发结果已由第一次正式配对复现。</p>"
        "<p>每条测试录音覆盖六个可能起点，各起点先独立评分再等权平均。历史保持、解除、反转分别对八次掩码采样独立评分后平均。冻结所有输出后才关联测试标签。用种子 424242 对 18 位测试说话人进行 10,000 次配对重采样，各方法保留相同说话人的全部录音与掩码。每次先计算各模型的指标及最差条件，再平均九组差值。所报区间条件于这九组模型及测试掩码，其他条件比较属于探索性，未调整多重比较。区间跨零仍容许小幅改善或损失。</p>"
        "<p>预先规定稳定优势须每个主比较均有 9/9 配对为正，且配对区间下限高于零。此次两个比较都是 7/9 为正。以独立混淆矩阵实现重算两项主区间及弱监督区间，重算结果一致。独立视频 logits 与历史文件逐值一致，视频和历史固定校正的历史指标复算最大误差约 1.1×10⁻¹⁶。在每个模型的六个起点上等间隔抽查测试录音，独立 CPU 双精度前向与保存的融合 logits 最大差异小于 1.4×10⁻⁶。</p>"
        "<p>当前结果只适用于 CREMA-D 的类别相关合成缺口、冻结特征与等权相加的融合方式。历史测试已经参与研究设计；现有证据支持剩余音频的价值，尚不能确定可见片段加权带来了独立于弱监督和整条录音加权的稳定收益。依据停止规则，到此结束模型扩展。</p>")
    dev=read(ROOT/"development/receipt.json")
    pred=read(ROOT/"predictions/receipt.json")
    fits=[read(f) for f in (ROOT/"fits").glob("*/receipt.json")]
    finalwall=sum(l["seconds"] for l in log if l["command"].endswith(" final"))
    page.append(f"<h2>运行与复核材料</h2><p>GPU 为 {html.escape(design['gpu'])}。Python 3.10.20，PyTorch {html.escape(design['torch'])}。开发训练进程核心步骤 {dev['seconds']:.2f} 秒。九组正式训练核心步骤合计 {fair.seconds.sum():.2f} 秒，计入各子进程启动为 {finalwall:.2f} 秒。正式训练最高显存分配 {max(f['peak_allocated_MiB'] for f in fits):.2f} MiB，最高预留 {max(f['peak_reserved_MiB'] for f in fits):.2f} MiB。推理 {pred['seconds']:.2f} 秒，最高分配 {pred['peak_allocated_MiB']:.2f} MiB；评价 {rec['seconds']:.2f} 秒，独立数值复核 {check['seconds']:.2f} 秒。显存为 PyTorch 分配器统计；特征提取来自历史缓存，本轮无重提取耗时。</p>"
        "<p>归档内 protocol.json、design_lock.json 和 config_lock.json 给出锁定方案及代码哈希；split.csv 和 weights/ 给出划分、逐录音起点、五个位置、权重与计数；fits/ 和 predictions/ 给出参数、标准化量、分数、预测和访问日志；evaluation_inputs/ 保存历史参照输出、视频头、测试掩码、说话人重采样权重及仅限评价的真值；analysis/ 保存各起点、条件、类别、配对、种子边际、NLL 和 Brier；commands.jsonl 记录分步命令与时间，inputs_sha256.json 定位原项目的冻结特征输入。</p></body></html>")
    (ROOT/REPORT).write_text("\n".join(page),encoding="utf-8")
    shutil.copyfile(ANALYSIS/"intervals.csv",ROOT/INTERVALS)
    checks=read(ROOT/"predictions_frozen.json")["files"]
    assert all(sha(ROOT/"predictions"/k)==v for k,v in checks.items())
    manifest={f.relative_to(ROOT).as_posix():sha(f) for f in sorted(ROOT.rglob("*"))
              if f.is_file() and "__pycache__" not in f.parts}
    (ROOT/"result_sha256.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf8")
    print("Report and audit manifest written.",len(manifest),"files.")

if __name__=="__main__":
    publish()
