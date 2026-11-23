"""Post-run presentation; consumes committed results, without selecting or changing computations."""
import sys,json,html,shutil,time,zipfile
import pandas as pd
from design import *
NAMES={"A":"A 原始","E":"独立视频","B":"B 参考","main":"A 主校正","half_strength":"λ=0.5","half_alpha":"α=0.5","double_alpha":"α=2"}
PAN={"six":"六起点均衡","keep":"保持","unlink":"解除","reverse":"反转","worst":"最差条件","drop":"保持至反转降幅"}
def h(x): return html.escape(str(x))
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h(col)+'</th>' for col in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+h(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def para(s): return '<p>'+h(s)+'</p>'
def pct(v): return f"{100*v:.2f}"
def num(v): return f"{v:.3f}"
def cell(row,fmt=pct):
    return f"{fmt(row.estimate)} [{fmt(row.lo)}, {fmt(row.hi)}]"
def details(title,s):
    return "<details><summary>"+h(title)+"</summary>"+s+"</details>"
def report():
    css="""body{max-width:1150px;margin:42px auto;padding:0 24px;color:#182a32;font:16px/1.65 'Microsoft YaHei',sans-serif}
h1,h2,h3{line-height:1.35}h2{margin-top:2em;border-bottom:2px solid #438076;padding-bottom:.3em}h3{margin-top:1.65em}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;margin:.5em 0 1em}
th,td{padding:5px 11px;border-bottom:1px solid #d5dfdd;text-align:right} th:first-child,td:first-child{text-align:left}th{background:#e9f3ef}
.scroll{overflow-x:auto}summary{cursor:pointer;font-weight:bold;color:#20574c}details{margin:.8em 0}code{overflow-wrap:anywhere}
@media print{body{max-width:none;font-size:11px}table{font-size:10px}details{display:block}}"""
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>永久音频缺失下的缺失位置先验校正</title><style>'+css+'</style><main>',
           '<h1>永久音频缺失下的缺失位置先验校正</h1>',para('第四阶段探索性合成实验 · CREMA-D 与 RAVDESS · 冻结分类头，输出端校正')]
    conclusions=read(ROOT/"interpretation_zh.json")
    parts+=['<h2>实验结论</h2>',*[para(v) for v in conclusions["summary"]]]
    parts+=['<h2>训练来源与校正目标</h2>',para('原项目的 STATUS.md 和 protocol_lock.json 用于定位。实际输入由第三阶段协议、构造与训练代码、逐条清单、模型、尺度及历史输出共同确定。CREMA-D 沿用官方 MP3，RAVDESS 沿用发布的语音 WAV。冻结 WavLM 对八个不重叠等长段独立编码，每段 768 维加对数 RMS；视觉为历史 1,536 维全局特征。每条训练录音固定删除连续三段，只交付五个局部段。第三阶段头为 64 单元 ReLU 加线性六分类器；A 的尺度由训练可见特征拟合。本阶段新增训练次数为零。'),
    para('审计重放原始 sample_starts 的 keep 分支，三个掩码种子在两个库的每条 A 训练录音上都复现原起点。该函数按类别给早段家族分配名额，前三类名义概率 0.9、后三类 0.1，再按类别构成校正全局配额。在类内用随机顺序落实名额，在早或晚家族内用第二组随机数分到三个起点。给定训练清单及配额，规则只读标签和随机数；全局名额使录音间的分配有关联。源码未使用音视频、说话人或模型表现选择位置。'),
    para('A 按每轮一次、无放回随机顺序遍历训练录音，批内对普通未加权交叉熵取均值。训练分布未经过均衡采样或显式损失重加权。训练种子复用三个第三阶段模型，学习率 0.001，CREMA-D 训练 6 轮、RAVDESS 11 轮。E 来自第二阶段单独训练和选参的视频头。B 的冻结参数、尺度及历史硬预测仅用于评价参考。'),
    para('校正以类别与起点独立、保留源类别先验为参考机制。按每个 A 分配种子分别统计一次 n[y,m]，令 q=(n[y,m]+α)/(n[y]+6α)。对当前输入的真实起点 m，从每个类别 logit 减去 λ log q(m|y)，以 float64 稳定归一化并取 argmax。没有再除以类别频率。T 固定为 1。主版本 α=λ=1；次要版本为 (α,λ)=(1,0.5)、(0.5,1)、(2,1)。所有版本在两库均使用同一规则，没有拟合验证或测试标签。'),
    para('作为后验修正的理想推导，还需要源类别先验与类条件内容分布在目标中稳定，给定类别与位置后的可见内容生成关系可迁移，源模型输出准确估计源后验，并且相关类别×位置有训练支持。平滑能给零频数赋予有限分数，不能补回证据。说话人独立划分只排除了人员重叠。保持或反转关联的测试环境并非独立目标，主校正可能在其中过度或不足。')]
    parts+=['<h2>评价与不确定性</h2>',para('历史第三阶段仅保存硬预测。本轮用同一冻结头从既定五个可见段重新推理。受限打分进程只可读匿名索引、视频、当前输出所需的局部段、自己的模型与尺度，以及 A 的计数；读取测试真值的权限探针被拒绝。先一次性给六个实际起点生成分数，后由单独评价程序按历史掩码取行。来自测试标签的合成条件和真值只在评价端使用。所有 A、B、E 的硬预测及历史可比指标均逐模型核对。类别列依次为 ANG、DIS、FEA、HAP、NEU、SAD。起点 0–5 对应删除 [m,m+2]（分段从 0 起）。模型样本索引与历史清单逐条核对。'),
    para('六起点面板先按每个起点评分，再对六项等权平均。保持、解除、反转各沿用 8 组锁定缺口，先逐组评分再等权平均。最差取三个关联条件中的最差值，逐模型、逐指标、每次重采样重新计算。识别降幅为保持减反转；概率损失降幅为反转减保持，正值均表示恶化。多类 Brier 是六类平方误差之和，NLL 使用自然对数，两者越低越好。'),
    para('每库 10,000 次测试说话人聚类配对 bootstrap，固定种子 424242；同次抽样的所有模型、录音、缺失版本及重复预测共享说话人权重。先算每个掩码×训练种子的差，再等权平均九项，取百分位 95% 区间。区间仅反映以这九组模型为条件的测试说话人抽样不确定性。两种种子波动另列。预设稳定判据为九项均为正且区间下限大于零。主比较为均衡 Macro-F1 的主校正减 A；关键次要比较为主校正减视频。其他普通区间均属探索性，未做多重比较校正。两库历史结果都已参与设计，RAVDESS 为锁定规则后的复核。')]
    for ds in SETS:
        d=ROOT/ds;b=d/"analysis";a=d/"audit"
        ints=pd.read_csv(b/"intervals.csv").set_index(["contrast","panel","metric"])
        means=pd.read_csv(b/"means.csv").set_index(["method","panel"])
        pairs=pd.read_csv(b/"paired_repeats.csv");events=pd.read_csv(b/"error_events.csv.gz");supp=pd.read_csv(b/"support_events.csv")
        counts=pd.read_csv(a/"counts_probabilities.csv");spread=pd.read_csv(a/"offset_spread.csv")
        r=read(a/"receipt.json");spl=r["splits"]
        parts+=['<h2>'+ds+'</h2>',para('训练、验证、测试录音依次为 '+' / '.join(str(spl[k]["n"]) for k in ["train","val","test"])+' 条，说话人依次为 '+' / '.join(str(len(spl[k]["speakers"])) for k in ["train","val","test"])+' 人，三个集合人员互斥。'+('沿用 7,409 条主分析录音，历史配对缓存缺少的 33 条未纳入。' if ds==SETS[0] else '沿用六个共享情绪类别的语音录音。')),
            *[para(t) for t in conclusions[ds]],'<h3>均衡面板</h3>',table(["方法","Macro-F1 % [95% 区间]","UAR %","NLL","Brier"],[
            [NAMES[n],cell(ints.loc[n,"six","MacroF1"]),pct(means.loc[(n,"six"),"UAR"]),num(means.loc[(n,"six"),"NLL"]),num(means.loc[(n,"six"),"Brier"])] for n in ["A","main","E","B",*list(V)[1:]]])]
        contrasts=["main-A","main-E","main-B","A-E","B-E",*[n+"-A" for n in list(V)[1:]]]
        parts+=[table(["配对差异","Macro-F1 百分点 [95% 区间]","九项为正","UAR 百分点 [95% 区间]","NLL 差","Brier 差"],[
          [" − ".join(NAMES[k] for k in contrast.split("-")),cell(ints.loc[contrast,"six","MacroF1"]),str(int(ints.loc[contrast,"six","MacroF1"].positive))+"/9",cell(ints.loc[contrast,"six","UAR"]),cell(ints.loc[contrast,"six","NLL"],num),cell(ints.loc[contrast,"six","Brier"],num)] for contrast in contrasts])]
        parts+=['<h3>机制改变与概率质量</h3>',table(["条件","A F1 %","主校正 F1 %","独立视频 F1 %","B F1 %","主校正−A 百分点 [95% 区间]","A / 主校正 NLL","A / 主校正 Brier"],[
        [PAN[c],*[pct(means.loc[(n,c),"MacroF1"]) for n in ["A","main","E","B"]],cell(ints.loc["main-A",c,"MacroF1"])," / ".join(num(means.loc[(n,c),"NLL"]) for n in ["A","main"])," / ".join(num(means.loc[(n,c),"Brier"]) for n in ["A","main"])] for c in [*PANELS,"worst","drop"]])]
        parts+=[details("所有预设版本在各条件的识别与概率指标",table(["方法","面板","Macro-F1 %","UAR %","NLL","Brier"],[[NAMES[n],PAN[c],*[fmt(means.loc[(n,c),met]) for met,fmt in [("MacroF1",pct),("UAR",pct),("NLL",num),("Brier",num)]]] for n in METHODS for c in [*PANELS,"worst","drop"]]))]
        starts=pd.read_csv(b/"start_metrics.csv").groupby(["method","start"])[METRICS].mean()
        parts+=[details("逐起点表现与逐类召回率（%）",table(["方法","起点","Macro-F1","UAR",*C],[[NAMES[n],k,*[pct(starts.loc[(n,k),j]) for j in METRICS[:8]]] for n in METHODS for k in range(6)])+table(["方法","条件",*C],[[NAMES[n],PAN[c],*[pct(means.loc[(n,c),j]) for j in C]] for n in METHODS for c in PANELS]))]
        balance=pairs[pairs.panel.eq("six")].set_index(["assignment","train_seed","contrast"])
        parts+=['<h3>种子与训练支持</h3>',table(["分配种子","训练种子","主校正−A F1","主校正−视频 F1","主校正−B F1","主校正−A UAR"],[[m,s,*[pct(balance.loc[(m,s,ct),metric]) for ct,metric in [("main-A","MacroF1"),("main-E","MacroF1"),("main-B","MacroF1"),("main-A","UAR")]]] for m in M for s in T])]
        margins=pd.read_csv(b/"seed_marginals.csv").query("contrast=='main-A' and panel=='six'")
        parts+=[para('上表差异单位为百分点。对另一种种子等权平均，按掩码分配种子的 Macro-F1 改变量依次为 '+'、'.join(pct(v) for v in margins.query("axis=='assignment'").MacroF1)+'，按训练种子依次为 '+'、'.join(pct(v) for v in margins.query("axis=='train_seed'").MacroF1)+'。'),
                table(["掩码种子","36 格最小/最大计数","空格","1–9 条组","主校正最大类间 logit 跨度"],[[m,f"{f.n.min()} / {f.n.max()}",int((f.n==0).sum()),int(f.n.between(1,9).sum()),num(spread.loc[(spread.assignment==m)&(spread.variant=="main"),"spread"].max())] for m,f in counts.groupby("assignment")])]
        parts+=[details("每个分配种子的类别×起点计数及主版本平滑概率",table(["种子","类别","n[y]","起点 0","1","2","3","4","5"],[[m,c,int(f.n_class.iloc[0]),*[f"{int(row.n)} / {row.q_main:.4f}" for row in f.sort_values("start").itertuples()]] for (m,c),f in counts.groupby(["assignment","emotion"])]))]
        su=supp.groupby("support")[["n","fixed","broken"]].sum()
        parts+=[table(["真实类别×起点训练支持","预测事件","主校正纠正 A","主校正破坏 A","净改正"],[[label,*[int(su.loc[key,k]) for k in ["n","fixed","broken"]],int(su.loc[key,"fixed"]-su.loc[key,"broken"])] for key,label in [("empty","0"),("one_to_nine","1–9"),("ten_or_more","≥10")]]),para('上述计数累加六个起点和九个模型。同一录音可贡献多次，仅用于描述净变化出现在哪类训练支持条件。真类别分组只在评价端进行。')]
        parts+=['<h3>纠正与破坏</h3>']
        e=events.query("emotion=='ALL'").groupby(["method","reference","panel"])[["fixed","broken"]].mean()
        parts+=[table(["面板","A 对视频","主校正对视频","主校正对原始 A","B 对视频"],[[PAN[c],*[f"{e.loc[(n,r,c),'fixed']:.1f} / {e.loc[(n,r,c),'broken']:.1f}" for n,r in [("A","E"),("main","E"),("main","A"),("B","E")]]] for c in PANELS]),para('每格为每次完整面板评价平均纠正 / 破坏的条数。均衡面板对 6 个起点和 9 个模型取平均，其他面板对 8 组缺口和 9 个模型取平均。逐类、逐次的整数计数在 error_events.csv.gz 中。')]
    log=read(ROOT/"lock.json")
    calls=[json.loads(t) for t in (ROOT/"commands.jsonl").read_text(encoding="utf8").splitlines()]
    costs=[]
    for ds in SETS:
        a=[read(p) for p in (ROOT/ds/"scores").glob("*/*_receipt.json")]
        costs.append([ds,f'{sum(r["seconds"] for r in a):.2f}',f'{sum(r["cpu_score_probability_seconds"] for r in a if not r["reference_only"]):.3f}',
             f'{max(r["peak_inference_allocated_MiB"] for r in a):.2f}',f'{max(r["peak_inference_reserved_MiB"] for r in a):.2f}',f'{read(ROOT/ds/"analysis/complete.json")["seconds"]:.2f}'])
    parts+=['<h2>复现与资源</h2>',para('首个 CREMA-D 配对通过了 λ=0 历史硬预测和全部 4 个面板的指标复现，最大绝对指标误差 5.6×10⁻¹⁷。每类位置概率归一，给所有类别相同的位置分布不改变预测；每份 A 清单均无验证或测试录音。独立复算还用概率域乘法验证四个版本，以说话人混淆矩阵重算两库主比较区间，并抽查 NLL 与 Brier。'),
    para(f'协议锁定于 {log["utc"]}，协议 SHA-256 为 {log["protocol_sha256"]}。Python {sys.version.split()[0]}，PyTorch {log["torch"]}，{log["gpu"]}。校正在 CPU 执行，其显存记为不适用。冻结头推理使用 GPU。锁定、数据交付、校正、参考推理、评价和 bootstrap 子进程记录的耗时合计 {sum(r["seconds"] for r in calls):.1f} 秒，含进程启动，不含人工等待与报告编排。'),
    table(["语料","打分进程内耗时合计 s","A 的 CPU 分数与概率 s","GPU 峰值 allocated MiB","GPU 峰值 reserved MiB","评价与 bootstrap s"],costs),
    para('原项目新目录 stage4_mask_prior_correction 中保留所有运行产物。protocol.json、lock.json、source_sha256.json、commands.jsonl 分别记录锁定设计、代码哈希、来源哈希和命令日志。各语料 audit/ 存分配种子级的 A 训练清单、概率、计数与类间校正量。scores/ 按两种种子保存 idx、起点×录音×类别的原始和四版校正 logits、概率、硬预测。E 的分数按训练种子共享。analysis/ 保存各面板和起点的逐重复指标、逐类结果、差值、区间、说话人抽样权重及错误分解。evaluation_inputs/ 保存最终评价所需的标签、说话人和第三阶段锁定掩码。打包文件不重复收录历史模型或可重建的可见特征，原件路径及哈希见来源清单。'),
    para('在原项目下新的空结果目录中放入五个锁定分析脚本，使用 mer 环境运行 drive.py lock、drive.py smoke、drive.py grid；每步均以 python -B 调用。源码和原项目目录结构与历史缓存须保持对应。附加独立核验使用 verify_report_data.py。'),'</main></html>']
    out=ROOT/"第四阶段_缺失位置先验校正_实验报告.html"
    with out.open("x",encoding="utf8") as f: f.write("\n".join(parts))
if __name__=="__main__": report()

