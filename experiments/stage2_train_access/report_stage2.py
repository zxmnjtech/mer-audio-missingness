"""Render an offline Chinese report from the two audited analyses."""
import html,json
from pathlib import Path
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent
V=R/"ravdess_locked"
out=[]
names={"A":"A 常规固定缺口","B0":"B 随机增强 · 0%","B25":"B 随机增强 · 25%","B100":"B 随机增强 · 100%","C":"C 组均衡加权","D":"D Group DRO","E":"E 独立视频",
       "priorB":"上一轮随机增强","priorAudio":"上一轮独立剩余音频","priorVideo":"上一轮独立视频","priorBmute":"上一轮融合关闭音频","M0":"完整访问，匹配 0% 删除量","M25":"完整访问，匹配 25% 删除量"}
C={"keep":"保持","unlink":"解除","reverse":"反转","six":"六起点均衡"}
CL=["ANG","DIS","FEA","HAP","NEU","SAD"]
CN=["愤怒","厌恶","恐惧","高兴","中性","悲伤"]
base=["A","B0","B25","B100","C","D","E"]
def h(t): out.append("<h2>"+t+"</h2>")
def p(t): out.append("<p>"+t+"</p>")
def detail(t): out.append("<details><summary>"+t+"</summary>")
def end(): out.append("</details>")
def grid(columns,rows):
    esc=lambda x:html.escape(str(x))
    out.append("<div class='scroll'><table><thead><tr>"+"".join("<th>"+esc(c)+"</th>" for c in columns)+"</tr></thead><tbody>"+
        "".join("<tr>"+"".join("<td>"+esc(x)+"</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table></div>")
def pct(x): return f"{x*100:.2f}"
def two(row): return pct(row.MacroF1)+" / "+pct(row.UAR)
def ci(row): return f"{row.delta*100:+.2f} [{row.lo*100:+.2f}, {row.hi*100:+.2f}]"
def scores(r): return pd.read_csv(r/"analysis/scores.csv").set_index(["method","condition"]).sort_index()
def pairs(r): return pd.read_csv(r/"analysis/paired.csv")
def main_table(r):
    s=scores(r)
    rows=[]
    for m in base:
        worst=s.loc[m].loc[["keep","unlink","reverse"]].min()
        rows.append([names[m],*[two(s.loc[m,c]) for c in C],two(worst)])
    grid(["方法","保持","解除","反转","六起点均衡","三压力条件最差"],rows)
def comparison_table(r,types,mods=None):
    f=pairs(r)
    f=f[f.type.isin(types)]
    if mods: f=f[f.model.isin(mods)]
    f=f.drop_duplicates(["model","condition","reference","ref_condition","metric"])
    rows=[]
    for (m,c,ref,rc),g in f.groupby(["model","condition","reference","ref_condition"],sort=False):
        u=g.set_index("metric")
        rows.append([names.get(m,m)+" · "+C[c],names.get(ref,ref)+" · "+C[rc],ci(u.loc["MacroF1"]),ci(u.loc["UAR"])])
    grid(["左侧","减去右侧","Macro-F1 差 [95% CI]","UAR 差 [95% CI]"],rows)
def diagnostics(r,title):
    d=r/"analysis";s=scores(r)
    h(title+"的可复查结果")
    detail("逐类召回率与各训练种子的结果")
    grid(["方法","条件",*CN],[[names[m],C[c],*[pct(s.loc[m,c][k]) for k in CL]] for m in base for c in C])
    f=pd.read_csv(d/"seed_scores.csv");f=f[f.method.isin(base)]
    grid(["种子","方法","保持","解除","反转","六起点均衡"],[[i,names[m],*[two(g.set_index("condition").loc[c]) for c in C]] for (i,m),g in f.groupby(["seed","method"])])
    end()
    detail("机制改变降幅、2 点容忍度与说话人配对区间")
    f=pairs(r);f=f[(f.type=="shift_drop") & f.model.isin(base) & f.ref_condition.isin(["unlink","reverse"])]
    rows=[]
    for (m,c),g in f.groupby(["model","ref_condition"],sort=False):
        u=g.set_index("metric")
        rows.append([names[m],"保持减"+C[c],ci(u.loc["MacroF1"]),ci(u.loc["UAR"]),
                     "达标" if g.delta.max()<=.02 else "未达标","支持" if g.hi.max()<=.02 else "未建立"])
    grid(["方法","降幅","Macro-F1 [95% CI]","UAR [95% CI]","两项点估计 ≤2","两项区间上界 ≤2"],rows);end()
    detail("相对独立视频的配对增益")
    comparison_table(r,["video_gain"],base);end()
    detail("访问差距、逐条删除量匹配对照与常规训练对照")
    comparison_table(r,["access_gap","dose_matched","improvement"]);end()
    detail("最终训练缺口、可听时长与活动语音时长")
    f=pd.read_csv(d/"train_masks_stats.csv")
    f=f[(f.subset=="all")&(f.method=="B")]
    g=f.groupby(["access","seed"]).mean(numeric_only=True)
    grid(["权限","种子","缺失 %","剩余时长（秒）","活动时长（秒）","平均缺口数","位置 1→8 的缺失概率（%）"],[
        [str(a)+"%",s,pct(b.missing_fraction),f"{b.audible_seconds:.3f}",f"{b.active_seconds:.3f}",f"{b.gaps:.3f}",
        " / ".join(f"{b['missing_bin'+str(j)]*100:.0f}" for j in range(8))] for (a,s),b in g.iterrows()])
    p("按验证选择轮次所经历的全部训练输入逐轮统计。活动时长按 16 kHz 原波形在每段内的 20 毫秒帧测量，均方能量达到 −40 dBFS 才计入，末帧按实际长度计。它是能量门限代理，不能量化可辨识的情绪信息。独立构造程序保存这些统计，分类器从未读取。逐轮完整分布见 train_masks_stats.csv 与 final_patterns.csv。")
    end()
    detail("分组支持、权重与有效样本量")
    f=pd.read_csv(d/"group_weights.csv")
    rows=[]
    for (c,g),part in f.groupby(["label","family"]):
        a,b=[part[part.method==m] for m in ["C","D"]]
        rows.append([CN[CL.index(c)],"前" if g=="early" else "后",int(a.iloc[0]["count"]),
            " / ".join(f"{x:.2f}" for x in a.relative_weight)," / ".join(f"{x:.2f}" for x in b.relative_weight)])
    grid(["类别","初始家族","训练数","C 相对样本权重（三种子）","D 所选轮末隐含相对权重（三种子）"],rows)
    for m in ["C","D"]:
        nums=f[f.method==m].groupby("seed").effective_n.first()
        p(names[m]+" 的有效样本量依次为 "+" / ".join(f"{x:.1f}" for x in nums)+"。")
    p("C 的初始权重为 N/(12n组)，验证选上限 2、4 或 8，再按全训练集的平均权重归一至 1。D 用当批存在组的平均交叉熵指数更新组权重，验证选步长 0.01、0.05 或 0.1。有效样本量按 1/Σ(q组²/n组) 计算；D 的值描述所选轮末权重，训练中的权重持续变化。两库各 12 组均有训练样本。")
    end()
    detail("验证选择与计算开销")
    f=pd.read_csv(d/"selections.csv")
    grid(["种子","方法","权限档","学习率","参数值","轮次","验证指标 %"],[[x.seed,x.method,x.pct,x.lr,x.param,x.epoch,pct(x.score)] for x in f.itertuples()])
    costs=pd.read_csv(d/"costs.csv")
    p(f"训练进程内计时合计 {costs.seconds.sum():.2f} 秒，最高 PyTorch allocated / reserved 为 {costs.peak_MiB.max():.1f} / {costs.reserved_MiB.max():.1f} MiB。每次运行及独立评价的耗时和峰值见 fits、evaluation 与 commands.jsonl。")
    end()

def main():
    for r in [R,V]: assert json.loads((r/"analysis/independent_checks.json").read_text())["passed"]
    s=scores(R)
    p("<strong>完整训练录音可重新遮挡时，CREMA-D 上剩余音频有可复现的净收益。原始缺口固定后，随机增强仍有帮助，但收益高度取决于测试时的缺失机制。</strong>在关联反转条件，完整访问比零访问高 14.85 个 Macro-F1 百分点；在预先锁定的 RAVDESS 独立复核中，差距为 19.32 点。两库结果都支持继续辨别访问限制的作用。跨库证据尚未建立融合优于独立视频。")
    h("一　先复核上一轮的剩余音频收益")
    p("读取项目状态、历史协议锁、上一轮中文报告、MP3 分支的特征清单、分类器源码、检查点、预测及测试掩码。缓存和指定历史产物均通过 SHA-256 核验。对三个种子重放所有既有压力条件，Random、Video 和 AudioRandom 的硬预测逐项一致。本表使用上一轮随机增强的已保存预测，独立视频头重新在验证集上搜索三个学习率和 24 个轮次。两个头均只接收各自允许的模态。")
    f=pairs(R); corr=pd.read_csv(R/"analysis/corrections_draw.csv")
    rows=[]
    for c in C:
        u=f[(f.type=="video_gain")&(f.model=="priorB")&(f.condition==c)].set_index("metric")
        g=corr[(corr.method=="priorB")&(corr.condition==c)&(corr.label=="ALL")]
        rows.append([C[c],two(s.loc["priorB",c]),two(s.loc["E",c]),ci(u.loc["MacroF1"]),ci(u.loc["UAR"]),f"{g.fixed.mean():.1f} / {g.broken.mean():.1f}"])
    grid(["条件","随机融合 F1 / UAR","独立视频 F1 / UAR","F1 净增益 [95% CI]","UAR 净增益 [95% CI]","每次纠正 / 破坏"],rows)
    p("每次比较同一批 1,456 条录音。纠正指视频错而融合对，破坏指视频对而融合错。反转条件共计 4,434 次纠正、2,622 次破坏，来自三个种子各八次遮挡；每次平均纠正 184.8 条、破坏 109.3 条。这些是配对预测事件，独立测试人数为 18。修正数减破坏数对应准确率分子，不能直接换算成 Macro-F1。")
    detail("按类别、缺失条件查看纠正 / 破坏次数")
    g=corr[corr.method=="priorB"].groupby(["label","condition"])[["fixed","broken"]].sum()
    grid(["类别",*C.values()],[[CN[j],*[f"{int(g.loc[k,c].fixed)} / {int(g.loc[k,c].broken)}" for c in C]] for j,k in enumerate(CL)])
    p("上表逐类合计。保持、解除、反转各 24 次评价，六起点均衡共 18 次。每种子和抽样的整数计数及第二阶段各方法对应的纠正/破坏见 corrections_draw.csv。")
    end()
    p("反转条件下，上一轮独立剩余音频头 Macro-F1 / UAR 为 "+two(s.loc["priorAudio","reverse"])+"%，原融合头关闭音频为 "+two(s.loc["priorBmute","reverse"])+"%，调参后的独立视频为 "+two(s.loc["E","reverse"])+"%。独立音频具有可识别信号，融合与独立视频的成对差异支持净收益；关闭音频会使融合头看到训练分布以外的输入，故仅作辅助。")
    h("二　访问限制如何改变三种压力条件的表现")
    p("每格为 Macro-F1 / UAR（%）。同一批测试录音、相同冻结编码器、相同视频。三种压力条件沿用历史掩码，各八次；六起点条件让每条录音分别遮挡所有六个起点，先为每个起点计算指标再平均。最差值只在保持、解除、反转中逐指标取最小。")
    main_table(R)
    p("0% 时，B 对 A 的反转 Macro-F1 仍提升 4.59 点 [3.36, 5.94]，三个种子均获益；相对独立视频则低 8.70 点 [−11.23, −6.16]（融合减视频）。25% 时融合在保持、解除和六起点均衡条件优于视频；反转仅高 0.74 点 [−1.75, 3.31]，一个种子为负。100% 时三种压力条件的 F1 与 UAR 均稳定优于视频。")
    p("固定初始缺口上的 C、D 在反转时优于 A，但仍分别落后完整访问 B 11.30 和 13.49 个 F1 点。A/C/D/E 在不同权限比例实际使用完全一样的输入和尺度，每个种子各训练一次；表中同一结果适用于三个比例。独立视频的 CREMA-D 最差 F1 为 61.26%，高于零访问下所有受测融合方法。")
    h("三　区分追加删除量与初始缺口不可恢复")
    p("B 对可访问录音每轮按类别无关的均匀起点生成三段缺口。对受限录音，保留固定初始缺口，仅以验证选择的概率追加删除一个仍可见分段。概率候选为 0、0.25、1。CREMA-D 的 0% 档三种子都选 1，25% 档依次选 0、0.25、0。100% 档每次仍输入五段音频。")
    p("CREMA-D 的 B 在 0%、25%、100% 档的最终平均缺失比例分别为 50.00%、38.28%、37.50%。每条录音剩余时长约为 1.283、1.584、1.604 秒，活动语音代理时长约为 0.290、0.358、0.359 秒。先按种子在所选轮次内求均值，再平均种子。初始缺口均为连续三段，平均剩余 1.604 秒。")
    p("另外训练完整访问的匹配对照 M。它可重新选择三个连续段，并在与受限 B 完全相同的样本和轮次追加一段。两者逐条删除量经整表核验一致；无需追加时复用 B100。反转下 M 减 B0 为 +14.96 点 [13.48, 16.62]，M 减 B25 为 +6.02 点 [5.14, 7.00]。因此，额外删除的采样点数不足以单独解释差距。双方删除的具体声音、重复观察到的位置和验证选中的轮次仍可不同；永久丢失的情绪信息、训练覆盖与利用模式关联仍是共同解释。")
    h("四　独立复核　RAVDESS")
    p("CREMA-D 已用于选择研究方向，所有本阶段 CREMA-D 结果均为探索性。其反转差距满足预定继续条件后，先写入 replication_lock.json，锁定 RAVDESS 的六个共同情绪、原演员划分、配置、代码哈希及主要判据，再进行独立训练。使用语音表演子集，排除平静与惊讶；音源为原生 AO WAV，视觉为相同表演 ID 的 VO 缓存。两项原媒体哈希逐条验证。所有 RAVDESS 检查点通过验证选定后才评估测试预测。")
    main_table(V)
    p("RAVDESS 有 12 / 4 / 8 名训练、验证、测试演员，528 / 176 / 352 条录音，六种意图标签。锁定主要指标是在反转条件下比较 B100 与 B0。三个种子分别高 16.83、23.44、17.69 个 Macro-F1 百分点，平均 +19.32 [13.57, 24.00]，符合三种子同向且下界高于 2 点的复核判据。等删除量 M0 对 B0 为 +19.27 [14.67, 23.31]。25% 相对 100% 的差距存在种子反向，未建立同样的稳定性。")
    p("完整访问融合在 RAVDESS 的反转 F1 为 61.53%，独立视频为 65.55%，融合减视频 −4.02 点 [−13.77, 5.03]。六起点均衡也没有建立正增益。完整访问的保持减反转为 3.14 个 F1 点，区间跨零且上界超过 2。外部库复现的是原始录音访问受限的性能代价；融合的实用增益仍取决于语料。")
    h("五　数据权限、选择与推断")
    p("CREMA-D 沿用 55 / 18 / 18 名演员、4,485 / 1,468 / 1,456 条训练、验证、测试录音。每库的说话人集合两两互斥。类别标签为表演意图。独立构造程序固定一次训练与验证的初始缺口，种子分别为 731035、731036。前部缺口起点为 0–2，后部为 3–5；愤怒、厌恶、恐惧偏前，其余偏后。采用上一轮名义 90%/10% 概率，校正至指定前后边际并做整数取整。")
    p("25% 访问清单以演员×类别分层、最大余数配额和固定随机数产生，各格与理想数之差小于 1 条。CREMA-D 训练可访问 1,121/4,485 条、验证 367/1,468 条；RAVDESS 为 132/528 和 44/176。三档使用相同录音、标签、视频和初始缺口，访问子集嵌套。各演员、类别与缺口的逐条成员关系保存在 permissions.csv。")
    p("受信任的独立构造器是训练数据中唯一需要完整音源或完整音频缓存的步骤。两库都采用冻结 WavLM Base Plus 八段独立编码。每个 769 维分段仅有本段的状态均值及对数 RMS。CREMA-D 复用上一轮官方 MP3 缓存，RAVDESS 从原生音频解码为 16 kHz 后重新独立编码。视频使用冻结 CLIP 16 帧的 1,536 维表示。编码器与分类头之间没有可训练的新模块。")
    p("不同权限档物理保存不同的训练与验证数组，受限录音的原始三段已清零。所有方法的声学标准化均只在训练集共同可见的五段上拟合，视频标准化只读取训练视频。在训练进程安装 Python 文件打开白名单，限定本档训练/验证包和必要的选择元数据；四项负向读取探针均被拒绝。M 的进程使用单独授权的完整训练包。此处记录的是所运行代码的数据访问控制与实际读取，不代表操作系统级隔离。")
    p("为让相同输入的 A/C/D 可以跨访问档复用，验证统一使用每条录音的固定缺口，即使有权限也不恢复。按类别×前后家族调整验证样本权重，保留原类别比例，将家族混合投影到保持、解除、反转的目标比例。选三者中最差验证 Macro-F1 最高的配置。此验证近似依赖每类家族内的有限代表性。反转投影的验证有效样本量在 CREMA-D 约 179/1,468、RAVDESS 约 19/176，给选参带来不确定性。测试使用实际波形分段对应的测试掩码。")
    p("头部均为单个 64 维 ReLU 隐层，四种融合方法各 492,486 个参数，独立视频头 98,758 个。AdamW、权重衰减 0.001、批大小上限 256、最多 24 轮。A 与 E 分别从 0.0003、0.001、0.003 中选择学习率。B/C/D 沿用本种子 A 的学习率，在最多三个追加预算／权重上限／DRO 步长上选择，以控制搜索规模。这不是各方法的全面超参数优化。视频使用全验证集无权 Macro-F1 选参。")
    p("历史项目中未入配对缓存的 33 条 CREMA-D 录音均能找到原 WAV、FLV 和哈希匹配的官方 MP3。重新解码确认 32 条 MP3 全零；另 1 条 1076_MTI_NEU_XX 峰值约 0.00646，缺历史配对缓存，已有媒体记录标为问题样本。主分析完整沿用上一轮样本集合。")
    p("测试标签只用于预设任务/压力条件构造和最终评分、分类别统计；输入不含 ID、路径、标签或说话人。每次按全体测试语句求六类宏 F1 与宏召回，再平均掩码和训练种子。10,000 次按演员整簇有放回抽样，同一抽样权重用于所有方法、种子和掩码，逐次重算指标及差值。区间为固定训练结果下的说话人百分位区间。三次训练的离散性单列；重复掩码未增加独立人数。除锁定的 RAVDESS 主要比较外均作描述性推断，未作多重校正。")
    diagnostics(R,"CREMA-D");diagnostics(V,"RAVDESS")
    h("六　研究决策")
    p("<strong>剩余音频的净收益。</strong>CREMA-D 完整访问时有稳定收益；25% 在反转时证据不足，0% 在反转时明显低于视频。RAVDESS 完整访问也没有建立融合优于视频。分数接近无法推出模型忽略音频。")
    p("<strong>访问受限的不足。</strong>两库在同一主要端点比较上都有稳定、超过 2 点的实质差距。CREMA-D 的 0% 追加遮挡比固定缺口常规训练更好，因此证据支持“缓解不充分”，不支持笼统断言增强失效。")
    p("<strong>替代解释。</strong>等量删除对照削弱了总删除量作为唯一解释。固定缺口永远遮住某些声学内容，同时限制每条录音可见的位置。CREMA-D 每个训练组至少 59 条，RAVDESS 最小组仅 3 条；给少数样本更大权重无法创造新演员或未听过的片段。证据仍兼容选择方差、语料差异、证据损失及训练覆盖不足。固定的一组初始缺口与访问清单也未涵盖所有可能实现。")
    p("<strong>简单方法的边界。</strong>CREMA-D 的 B100 达到本轮 2 点容忍度，B0/B25、固定缺口加权和 Group DRO 未能保住反转性能。独立视频天然不受音频掩码改变影响，在 RAVDESS 的最差条件分数优于本轮所有融合方法。在这些条件下部署新融合方法缺少依据。")
    p("<strong>值得做的最小验证。</strong>保留“限制额外信息损失的缺失模式去关联”作为下一项数据对照问题，暂缓开发模块。只改构造器，在完整源一次性封存之前随机指定“类别相关固定缺口”或“类别无关固定缺口”，两臂都只交付五段、禁止追加，匹配演员、类别、起点边际及分段活动量，并重复初始掩码种子。继续用同一分类头和独立视频基线。先检验消除关联能否在不再删音频的条件下改善最差表现；若仍不能稳定超过视频，应停止方法开发。该提议适用于可控采集或合成验证，现有不可恢复录音本身无法重选缺口。")
    h("产物与复现")
    p("原项目的 stage2_train_access 目录保存可重放的训练包、模型与评价专用数组。分发包提供协议锁、代码、清单、初始/追加/最终掩码、检查点、验证曲线、预测及分析表，省略可由构造器生成的大型特征数组。CREMA-D 预测使用 construction/test_masks.npz 与 evaluation 中按样本和六起点保存的 predictions.npz 连接；历史条件直接预测也已保存。masks.npz 每字节第 i 位表示第 i 段缺失（小端位序），分别记录 base、extra、final。A/C/D 的最终掩码始终等于初始掩码。")
    p("在同一项目下新的空结果目录放入脚本，使用 D:/Anaconda/envs/mer/python.exe，PATH 加入该环境的 Library/bin。依赖上一轮官方 MP3 分支、本地冻结权重和历史 RAVDESS 媒体与视觉缓存。按以下顺序运行，命令记录中的参数和日期均可核查。")
    out.append("<pre>python -B build.py\npython -B train.py 20260929 0 shared\npython -B run.py endpoints\npython -B run.py remaining\npython -B summarize.py\npython -B ravdess.py lock\npython -B ravdess.py construct\npython -B ravdess.py run\npython -B check_outputs.py\npython -B report_stage2.py</pre>")
    cc=json.loads((R/"construction/verified.json").read_text());rc=json.loads((V/"construction/verified.json").read_text())
    p(f"RTX 4060 Ti，16,380 MiB；CREMA-D 构造及核验 {cc['seconds']:.1f} 秒，复用冻结特征；RAVDESS 构造及重新编码 {rc['seconds']:.1f} 秒，峰值分配 {rc['peak_MiB']:.1f} MiB。训练成本见各库展开表。完整运行结论以磁盘中的逐样本预测和独立检查记录为准。")
    css="""body{font:16px/1.75 'Microsoft YaHei',sans-serif;color:#1b3035;max-width:1010px;margin:38px auto;padding:0 22px 54px}h1{font-size:31px;line-height:1.4}h2{font-size:22px;color:#125166;margin:32px 0 8px}.scroll{overflow:auto}table{border-collapse:collapse;min-width:75%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:6px 9px;white-space:nowrap;border-bottom:1px solid #d0ddde;text-align:right}th{background:#e9f2f2;color:#24464d}td:first-child,th:first-child{text-align:left}details{border:1px solid #d1dddd;padding:9px 12px;margin:10px 0}summary{cursor:pointer;color:#174c58}pre{background:#eef4f4;padding:13px;overflow:auto}"""
    page="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>训练录音访问受限下的视听情绪识别</title><style>"+css+"</style></head><body><header>第二阶段诊断实验　·　2026 年 11 月 21 日<h1>训练录音访问受限时，剩余音频还能带来多少收益？</h1></header><main>"+"".join(out)+"</main></body></html>"
    with (R/"第二阶段诊断报告.html").open("x",encoding="utf8") as f:f.write(page)

if __name__=="__main__": main()
