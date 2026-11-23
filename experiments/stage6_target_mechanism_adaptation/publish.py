"""After final prediction freeze: human-readable diagnostics, report and artifact manifest."""
import html,shutil
import pandas as pd
from settings import *
names=dict(raw="原始 A",fixed="历史固定校正",video="独立视频",bbse="非负 BBSE",ridge="正则化估计",oracle="已知机制参照")
panels=dict(keep="保持",unlink="解除",reverse="反转",mean="三条件均值",worst="最差条件",energy_high="偏删高能量（单配对）")
def tbl(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(s))+'</th>' for s in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def p(s):return '<p>'+html.escape(s)+'</p>'
def expand(name,body):return '<details><summary>'+html.escape(name)+'</summary>'+body+'</details>'
def pc(x):return f'{100*x:.2f}'
def ci(row):
    return f'{100*row.estimate:+.2f} [{100*row.lo:+.2f}, {100*row.hi:+.2f}]'
def summary_cells(b):
    private=b/"private";mp=read(private/"map.json");rows=[];crows=[]
    for t in T:
        z=np.load(b/f"estimates/C_{t}.npz")
        for i in range(6):
            for j in range(6):crows.append(dict(training=t,true_class=C[j],video_prediction=C[i],n=z["counts"][i,j],C=z["C"][i,j]))
    pd.DataFrame(crows).to_csv(b/"analysis/confusion_cells.csv",index=False)
    for role in ["a","t"]:
        z=np.load(private/("adapt_truth.npz" if role=="a" else "test_truth.npz"))
        for token,info in mp.items():
            if info["role"]!=role:continue
            f=np.load(b/("batches" if role=="a" else "test")/(token+".npz"));assert np.array_equal(f["idx"],z["idx"])
            tab=np.bincount(6*z["y"]+f["start"],minlength=36).reshape(6,6)
            for j in range(6):
                for k in range(6):rows.append(dict(final_evaluation_only=True,role=role,panel=info["condition"],draw=info["draw"],y=C[j],start=k,n=tab[j,k]))
    pd.DataFrame(rows).to_csv(b/"analysis/target_cell_counts_final_only.csv",index=False)
def deliver():
    tic=time.perf_counter();ds=SETS[0];b=R/ds;d=b/"analysis";summary_cells(b)
    rg=read(R/"rav_gate.json");assert not rg["passed"]
    allci=pd.read_csv(d/"intervals.csv");f=allci.set_index(["contrast","panel","metric"])
    review=read(d/"C_audit.json");g=read(R/"oracle_gate.json");cv=read(R/"tuning/locked_choice.json")
    roles=read(b/"role_audit.json");errs=pd.read_csv(d/"estimation_errors.csv")
    support=pd.read_csv(d/"source_support.csv")
    sol=pd.read_csv(b/"estimates/solver.csv");caps=pd.DataFrame(read(b/"predictions/receipt.json")["clipping"])
    marginal=pd.read_csv(d/"seed_marginals.csv");pairs=pd.read_csv(d/"paired_diffs.csv")
    css="""body{max-width:1120px;margin:40px auto;padding:0 22px;color:#1c3038;font:16px/1.68 'Microsoft YaHei',sans-serif} h1,h2,h3{line-height:1.35}h2{border-bottom:2px solid #477b70;margin-top:2em;padding-bottom:.25em}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:5px 9px;border-bottom:1px solid #dce5e2;text-align:left}th{background:#eaf3ed}.scroll{overflow:auto;margin:.8em 0}details{margin:.8em 0}summary{color:#215c4d;font-weight:600;cursor:pointer}code{overflow-wrap:anywhere}"""
    out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>完整视频辅助的目标缺失机制估计与校正</title><style>'+css+'</style><main><h1>完整视频能否估计目标缺失机制？</h1>',
      p('第六阶段可行性实验 · CREMA-D 九个冻结 A 模型 · 3 个适应批次与 3 个独立测试采样交叉评价'),
      '<h2>结论与运行决定</h2>',p('已知目标机制可以显著缓解固定校正的取舍。九组模型上，保持时理想参照达到 73.16% Macro-F1，接近原始 A 的 73.19%；反转时达到 69.05%，高于固定校正的 60.19%。解除时二者约为 63.99%。这给出了有信息权限差异的诊断参照，不是 Macro-F1 理论上界。'),
      p('完整视频提供了目标变化的部分信息。BBSE 在保持和反转时分别比固定校正高 3.45、7.73 个百分点，解除时却低 6.33 点，并使最差条件下降 2.53 点。加入标准二次正则后，最差条件改善 1.45 点、解除损失缩至 0.31 点，但保持条件仍比原始 A 低 4.05 点。两个方法均未同时达到预设的保留标准；正则法是较保守的可用基线。'),
      p('CREMA-D 的正则解在全部批次有效，三条件均值比固定校正高 0.61 点，但保持条件增益为 0.70 点，低于预设的 1.00 点跨库门槛。因此 RAVDESS 本阶段估计、预测与九组评价均未启动。RAVDESS 此前已参与研究设计；本次历史文件核查不构成独立性能验证。'),
      '<h2>信息权限与历史复现</h2>',p('原项目依据 STATUS.md 与 protocol_lock.json 定位。核查第三阶段缺口生成与训练源码、第四阶段校正代码与分数、第五阶段的能量概率及完整报告。CREMA-D 音源为官方 MP3，单声道 16 kHz。每条录音使用 8 个等长段，每次永久缺失连续三段，共六个起点。WavLM 每一行只编码一个局部分段，段内归一化、池化及对数 RMS 不依赖其他段，视觉特征为历史完整视频特征。本阶段读取合法五段输入已产生的历史冻结 MLP 输出，没有读取 A 组被删除的声音。'),
      p('先在原锁定 8 次压力采样和六起点均衡面板上复现第四阶段原始 A 与固定校正；之后检查首模型的理想空间，再运行真实估计器端到端检查，才执行九组矩阵。九组的历史硬预测零差异，原始与固定版本全部十项指标的最大绝对误差为 '+f'{read(b/"replay_all.json")["max_metric_abs_error"]:.2e}。本轮新压力测试保留全部 1,456 条历史测试录音。'),
      tbl(["角色","说话人","录音数","允许用途"],[[nm,len(roles["speakers"][k]),roles["clips"][k],usage] for k,nm,usage in [
          ("source_train","源训练","对应 A 种子的类别×起点计数，一条录音一次"),
          ("source_cal","源校准","独立视频头输出与已知标签，用于混淆矩阵及源内部开发"),
          ("target_adapt","无标签适应","每条录音仅一个缺口；只交付不含真值的视频输出、起点及匿名 ID"),
          ("final_test","最终测试","硬预测冻结后计算指标；构造器另有标签权限生成合成缺口")]]),
      p('一次固定种子 618301 将 18 位历史验证说话人等分为两组，人员与训练、最终测试均不重叠。旧验证集曾用于第二阶段视频与融合头的超参数选择，第三阶段记录过验证表现。这些新角色在本轮互斥，但此前的模型选择已经使用过其中的录音。历史测试结果也参与过方向选择，故整项属于探索性复核。'),
      tbl(["权限","方法","实际可读取的信息"],[
        ["不适应目标批次","原始 A / 固定校正 / 独立视频","源训练统计、冻结权重与单条测试所允许输入。固定校正还需该条缺口的实际起点。"],
        ["无标签目标适应","BBSE / 正则化估计","源校准标签与完整视频输出、源类别先验、匿名适应批次的视频预测和单一起点。没有目标标签、真实类别比例、生成概率或机制名称输入。"],
        ["仅诊断","已知机制参照","隔离构造程序提供理想测试类别组成与机制期望联合分布。能量条件只提供真实类别内边际联合，仍不能复原内容条件分布。"]]),
      p('保持时，前三类早段家族概率为 0.9、后三类为 0.1；反转时交换；解除时全为 0.5。家族内三个起点等概率。适应与测试使用同一条件核、独立抽样，这与历史生成器的精确总配额不同，所以新分数和历史面板分数分开报告。三个适应种子 310991、310997、311009；三个测试种子 411013、411031、411041。每批每条录音只出现一次，不汇总三批拟合机制，也从未使用均衡六起点面板估计机制。有限失配检查仅在 CREMA-D 首模型使用历史 β=+2 偏删高能量概率。'),
      '<h2>校正公式的适用条件</h2>',p('令 e 为可见音频和完整视频证据、m 为实际起点。如果 Pₜ(e|y,m)=Pₛ(e|y,m)，目标有源支持，且 zₛ 给出正确的源后验 log Pₛ(y|e,m)（允许相差类无关常数），贝叶斯公式给出 Pₜ(y|e,m) ∝ Pₛ(y|e,m)·Pₜ(y|m)/Pₛ(y|m)。于是将 log Pₜ(y|m)−log Pₛ(y|m) 加到每类原始 logit，即得到目标后验分数。'),
      p('进一步分解，该比值与 [Pₜ(m|y)/Pₛ(m|y)]·[Pₜ(y)/Pₛ(y)] 成正比，省略的因子对同一起点的各类相同。仅在类别先验一致或其比值可抵消时，才只剩缺失概率比。A 的训练逐轮无放回遍历所有录音，普通未加权交叉熵、无类别均衡采样，使用训练原始经验类先验有依据。有限模型与说话人变化不保证源后验准确或条件分布稳定。'),
      p('对每个分配种子，采用 qₛ(m|y)=(n[y,m]+1)/(n[y]+6)，乘源经验 Pₛ(y) 并按列归一化得到 Pₛ(y|m)。历史固定校正以保留源类别先验、位置与类别独立为目标，相当于减 log qₛ(m|y)。理想参照使用实际测试类别构成乘以生成器的期望位置概率，没有把一次测试实现的列联频数当成机制真值。'),
      '<h2>估计方法、选参与继续判据</h2>',p('Cᵢᵧ 是源校准中给定真类 y 的视频预测 i 的频率，Bᵢₘ 是目标批次中视频预测 i 与起点 m 的联合频率。若视频输出的类条件分布可跨域迁移，且目标中给定类别后视频预测与起点条件独立，则 B=C U，Uᵧₘ=Pₜ(y,m)。视频预测只是矩条件中的观测，绝不作为真标签。可逆但条件数较高的 C 会放大观测或迁移误差。黑箱标签偏移估计依据见文末文献。'),
      p('非负 BBSE 最小化 ‖CU−B‖²。正则版本另加 λ‖U−πₛpₒᵦₛ(m)ᵀ‖²。在两个问题中，U≥0、各列和严格等于观察到的 pₒᵦₛ(m)，从而总概率为 1。πₛ 仅作收缩中心，不约束目标行和。六类的单纯形问题通过枚举非空支持面并解等式约束最小二乘求解；独立 SLSQP 复算核对目标值。'),
      p('只在源校准 9 个说话人内分三折，轮流拟合 C、构造伪适应批、在另一组有标签的源录音评价类别给定起点的 NLL。每折 8 个内部随机偏移，三个视频头共用同一候选网格。依据留出源标签的预测损失选择 λ，不按真实机制恢复误差调参。源内候选及平均 NLL 如下。'),
      tbl(["λ","源留出类别 NLL"],[[k,f'{v:.4f}'] for k,v in cv["NLL"].items()]),
      p('λ='+str(cv["ridge"])+' 在源损失上最低，位于锁定网格边缘。每列打分前对六类加 0.5 伪计数，log 先验比按 ±log(20) 截断。零观测列回到源类别先验，缺失校准类或无法求解时回到固定校正；无正则版本在 C 秩不足时同样回退。数值常量和回退规则在接触新目标汇总前固定，所有方法共用一套参数，不按条件切换。'),
      p('第一对 CREMA-D 的理想参照减固定校正分别为保持 '+pc(g["delta"]["keep"])+'、解除 '+pc(g["delta"]["unlink"])+'、反转 '+pc(g["delta"]["reverse"])+' 个百分点，满足首门槛（保持至少 +2 点、三条件均值至少 +1 点、解除及反转均不低于 −2 点）。随后才编写并运行两种实际估计器。RAVDESS 继续门槛为正则解有效率超过 50%、CREMA-D 保持比固定至少 +1 点且均值至少 −1 点，实际为 100%、+0.70、+0.61 点。')]
    out+=['<h2>CREMA-D 九组模型结果</h2>',
      tbl(["Macro-F1 %",*[panels[c] for c in [*COND,"mean","worst"]]],[[names[n],*[pc(f.loc[n,c,"MacroF1"].estimate) for c in [*COND,"mean","worst"]]] for n in METHOD]),
      p('下表为 Macro-F1 配对差异（百分点）及 95% 区间。每次先在一个训练模型、一个适应批下平均三个测试采样；最差值从保持、解除、反转中逐模型、逐适应批重取，然后等权平均。各方法的最差条件可以不同。'),
      tbl(["与固定校正比较",*[panels[c] for c in [*COND,"mean","worst"]]],[[names[n],*[ci(f.loc[n+"-fixed",c,"MacroF1"]) for c in [*COND,"mean","worst"]]] for n in ["bbse","ridge","oracle"]]),
      tbl(["与独立视频比较",*[panels[c] for c in [*COND,"mean","worst"]]],[[names[n],*[ci(f.loc[n+"-video",c,"MacroF1"]) for c in [*COND,"mean","worst"]]] for n in ["raw","fixed","bbse","ridge","oracle"]]),
      p('按 2 点实用容忍度，保持以原始 A 作参照，解除、反转、最差表现以固定校正作参照。点估计≥−2 点算点达标，95% 下限≥−2 点才算区间支持；需四项同时满足。'),
      tbl(["方法","保持 − 原始 A","解除 − 固定","反转 − 固定","最差 − 固定","点 / 区间均达标"],
      [[names[n],*[ci(f.loc[n+"-"+r,c,"MacroF1"]) for c,r in [("keep","raw"),("unlink","fixed"),("reverse","fixed"),("worst","fixed")]],
        " / ".join("是" if all(f.loc[n+"-"+r,c,"MacroF1"][k]>=-.02 for c,r in [("keep","raw"),("unlink","fixed"),("reverse","fixed"),("worst","fixed")]) else "否" for k in ["estimate","lo"])] for n in ["bbse","ridge"]]),
      p('正则估计保留了固定校正在反转上的收益，但没有把保持损失缩进 2 点。无正则 BBSE 的保持点估计达到容忍度，区间下限低于 −2 点；解除与最差条件也未达标。完整视频可提供方向信息，尚不足以支持稳定且同时满足三个机制的校正。')]
    def metrics_table(conds):
        return tbl(["条件","方法","F1 %","UAR %",*C,"NLL","Brier"],[[panels[c],names[n],*[pc(f.loc[n,c,k].estimate) for k in MET[:-2]],*[f'{f.loc[n,c,k].estimate:.4f}' for k in MET[-2:]]] for c in conds for n in METHOD])
    out+=[expand("识别、各类召回率与概率质量（召回率为 %）",metrics_table([*COND,"mean","worst"])),
          '<h3>有限的内容依赖检查</h3>',metrics_table([ENERGY]),
          p('仅首个掩码与训练种子，仍有 3×3 独立采样；不计入主最差指标。能量驱动下无正则、正则与理想边际参照相对固定校正的 F1 差依次为 '+'、'.join(ci(f.loc[n+"-fixed",ENERGY,"MacroF1"]) for n in ["bbse","ridge","oracle"])+' 个百分点。这里利用真类边际后的“理想”亦未掌握每条录音可见内容的完整条件似然。不能据此推断真实采集故障。'),
          '<h2>哪些因素限制了估计</h2>',
          tbl(["训练种子","C 的秩","奇异值（从大到小）","条件数","校准 / 适应视频准确率 %","校准 ECE₁₀","‖C适应−C校准‖F"],[[r["training"],r["rank"],' / '.join(f"{k:.3f}" for k in r["singular"]),f'{r["condition"]:.2f}',f'{pc(r["cal_video_acc"])} / {pc(r["adapt_video_acc"])}',f'{r["cal_video_ECE"]:.3f}',f'{r["C_adapt_minus_cal_Fro"]:.3f}'] for r in review]),
          p('校准六类样本数（ANG、DIS、FEA、HAP、NEU、SAD）依次为 '+'、'.join(map(str,review[0]["class_sizes"]))+'。所有 C 满秩，但最小奇异值约 0.096–0.170。校准与适应说话人的视频混淆矩阵并不相同。报告的适应真类统计均在预测冻结后计算，未返给求解器。视频硬预测的可辨识性与其 softmax 概率校准是两个问题；本方法只把硬类用于矩条件。'),
          tbl(["A 分配种子","训练格最小 / 最大","空格","1–9 条格"],[[m,f'{g.n.min()} / {g.n.max()}',int((g.n==0).sum()),int(g.n.between(1,9).sum())] for m,g in support.groupby("mask")]),
          p('三个 A 清单的 36 格都非空，本库数据不支持把全部不足归因于空组。每条训练录音仍只保留一个起点；正计数或平滑都不能补回删除内容。分组原始计数、平滑概率、C 的样本单元格、每个适应和测试版本的实现计数均随归档提供。')]
    cols=["TV_expected_adapt","TV_smoothed_expected","TV_realized_adapt","TV_test_expected","TV_independent_baseline","residual","same_adapt_video_true_C_residual","calibration_C_expected_residual"]
    avg=errs.groupby(["panel","method"])[cols].mean()
    out+=[tbl(["机制","估计","TV 对适应期望","平滑后 TV","TV 对适应实现","TV 对测试期望","独立中心 TV","拟合残差","同批真 C 的结构残差","源 C 在目标的期望残差"],
             [[panels[c],names[n],*[f"{r[k]:.4f}" for k in cols]] for (c,n),r in avg.iterrows()]),
          p('TV 是联合分布总变差距离（绝对差之和的一半），0 为吻合。适应期望取自该批次构成和生成概率，实现取自单次掩码交叉表，二者均仅在最终审计可见。“独立中心”用源类别先验乘实际列频率。拟合残差是 ‖C校准 U估计−B观测‖F；结构残差用相同适应录音的类条件视频输出与生成器期望联合来检查条件独立。类别机制下后者按构造为零，能量条件约 0.0069；此时源 C 的期望残差约 0.0592。两项残差与真实估计误差并不等价。'),
          p('解除时 BBSE 的平均拟合残差仅约 0.016，机制期望 TV 却约 0.316；正则化将其降到约 0.076。在保持和反转条件，无正则 TV 均优于正则中心收缩后的原始解。两种方法的取舍与有限目标批次、混淆矩阵求逆放大误差及跨说话人变化一致。本设计没有分别操纵样本量和识别能力，无法给各解释分配因果份额。'),
          tbl(["方法","求解批次数","失败或整批回退","空位置列","最大列和误差","最大总质量误差","被截断的类×起点评分项"],[[names[n],len(q),int(q.fallback.sum()),int(q.empty_columns.sum()),f'{q.column_error.max():.2e}',f'{q.mass_error.max():.2e}',int(caps.loc[caps.method==n,"capped"].sum())] for n,q in sol.groupby("method")]),
          p('每种方法 27 次主条件求解与 3 次单模型压力检查。同一视频头与适应批次的估计在三个源掩码种子间共享；截断数按实际校正调用累计，不是独立事件。实际输入列样本数从 25 至 235（含能量检查）。所有独立约束复算均通过。'),
          p('融合分数也可能失准：原始 A 在反转条件的 ECE₁₀ 约 0.328，固定校正约 0.199，已知机制参照仍约 0.137。以上按置信度十个等宽区间事后统计，不能单独确定源后验误差造成了多少差距。本轮没有用目标标签调温、换正则强度或识别机制名称。')]
    axes={"mask":"初始分配种子","training":"训练种子","adapt":"适应采样","test":"测试采样"}
    out+=['<h2>不确定性与重复</h2>',p('18 位测试说话人按人配对 bootstrap 10,000 次，随机种子 424242，同次在方法、所有录音、缺失版本、模型和批次间共用说话人重数；每次重算条件指标和最差值。区间条件于已有九组模型、固定源校准说话人及实际生成的适应批次，仅主要反映测试说话人抽样。下面的边际波动分别对其他种子轴平均；它们是描述性变化，不是新增独立受试者或联合区间。多个条件均为未经多重校正的普通区间。'),
      tbl(["正则 − 固定的边际差值（点）","层级","保持","解除","反转"],
          [[axes[a],str(k),*[pc(marginal[(marginal.axis==a)&(marginal.level==k)&(marginal.contrast=="ridge-fixed")&(marginal.panel==c)].MacroF1.iloc[0]) for c in COND]] for a,ks in [("mask",M),("training",T),("adapt",range(3)),("test",range(3))] for k in ks]),
      expand("九个配对，正则减固定（先对适应和测试采样平均）",tbl(["分配种子","训练种子","保持","解除","反转","最差"],
           [[m,t,*[pc(pairs[(pairs["mask"]==m)&(pairs.training==t)&(pairs.contrast=="ridge-fixed")&(pairs.panel==c)].MacroF1.mean()) for c in [*COND,"worst"]]] for m in M for t in T])),
      '<h2>研究决定与复现</h2>',p('结论支持报告两层事实：知道目标机制有明确价值；用当前完整视频反推目标机制有信号，但仍不足以同时消除保持损失并保留其余条件收益。停止增加融合或适应模块，保留两个标准方法作为基线并推进已收缩主张的论文。若有新的独立说话人资源，最小验证是锁定当前估计器、样本预算与规则，单独检验跨说话人视频混淆矩阵能否迁移，以及保持相对原始 A 的 2 点容忍度。先验证这一已定位的统计瓶颈，再判断是否需要方法改动。'),
      p('运行命令及各子进程耗时在 commands.jsonl。全部推理复用冻结融合 logits，校准与适应视频头在 CPU 重放，求解、校正与聚类统计均在 CPU 执行，新增计算的峰值显存记为不适用。历史使用的显卡为 '+read(R/"design_lock.json")["gpu"]+'。')]
    commands=[json.loads(l) for l in (R/"commands.jsonl").read_text(encoding="utf8").splitlines()]
    out+=[p(f'实际锁定、重放、首配对、估计与评价子进程计时合计 {sum(k["seconds"] for k in commands):.1f} 秒（不含人工等待和报告打包）；CREMA-D 全量评价进程内耗时 {read(d/"complete.json")["seconds"]:.2f} 秒。协议 SHA-256 为 '+read(R/"design_lock.json")["protocol"]+'。源代码、输入哈希、源选择与最终分析锁分开保存。'),
      p('各库目录中的 roles.csv、cal/、adapt/、batches/、test/ 和 deploy/ 描述不含目标真值的交付与匿名配对，private/ 只供隔离构造及评价使用。estimates/ 含每个 C、B、U、实际列频率和用于评分的条件概率。predictions/ 和 oracle_predictions/ 保存逐样本硬预测与精确偏移；配合 frozen_scores/ 和实际起点可重算全部 softmax。analysis/ 提供所有配对区间、按类召回、各随机轴的结果、真实估计误差与独立复算记录。目录的权限区分由分进程和文件打开白名单执行；归档供研究复核，包含明确标识的终评真值。'),
      '<p>BBSE 方法来源：<a href="https://proceedings.mlr.press/v80/lipton18a.html">Lipton、Wang 与 Smola，Detecting and Correcting for Label Shift with Black Box Predictors，ICML 2018</a>。本实验使用带列和约束的最小二乘及标准二次正则。</p></main></html>']
    with (R/"第六阶段_完整视频目标机制估计_报告.html").open("x",encoding="utf8") as fp:fp.write("\n".join(out))
    with (R/"第六阶段_方法配对区间.csv").open("x",encoding="utf-8-sig",newline="") as fp:allci.to_csv(fp,index=False)
    cache=b/"frozen_scores";cache.mkdir()
    for m in M:
        shutil.copyfile(S4/ds/f"audit/train_{m}.csv.gz",b/f"source/train_{m}.csv.gz")
        for t in T:
            with np.load(S4/ds/f"scores/{m}_{t}/A.npz") as z:np.savez_compressed(cache/f"{m}_{t}.npz",idx=z["idx"],start=z["start"],class_id=z["class_id"],raw=z["A"],fixed=z["main"])
    for t in T:shutil.copyfile(S4/ds/f"scores/video_{t}.npz",cache/f"video_{t}.npz")
    shutil.copyfile(S4/ds/"analysis/cluster_draws.npz",d/"speaker_multiplicities.npz")
    dump(R/"delivery.json",dict(utc=now(),command=subprocess.list2cmdline([sys.executable,"-B",str(Path(__file__).resolve())]),seconds=time.perf_counter()-tic,
        CREMA_status="completed",RAVDESS_status="not started: preregistered feasibility gate failed",tables=sum(x.count("<table>") for x in out)))
    dump(R/"result_sha256.json",{q.relative_to(R).as_posix():hashfile(q) for q in sorted(R.rglob("*")) if q.is_file() and "__pycache__" not in q.parts})
if __name__=="__main__":deliver()

