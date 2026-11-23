"""Post-analysis report and evidence table. Does not change the locked analysis."""
import html,shutil,subprocess,time,collections
import pandas as pd
from scope import *
names={"A":"A 类别相关","B":"B 类别无关","A_fixed":"校正 A","S":"S 信号驱动","P":"P 起点置换","S_fixed":"校正 S","video_linear":"独立线性视频","video_mlp":"独立 MLP 视频"}
pn={"six":"六起点均衡","keep":"关联保持","unlink":"关联解除","reverse":"关联反转","high":"偏删高能量","uniform":"均匀删除","low":"偏删低能量","worst":"最差条件","drop":"首末降幅"}
def table(cols,rows):
    h=html.escape
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h(str(x))+'</th>' for x in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+h(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def para(s):return '<p>'+html.escape(s)+'</p>'
def detail(title,body):return '<details><summary>'+html.escape(title)+'</summary>'+body+'</details>'
def pct(x):return f'{100*x:.2f}'
def ci(r,f=100):
    return f'{f*r.estimate:+.2f} [{f*r.lo:+.2f}, {f*r.hi:+.2f}]' if f==100 else f'{r.estimate:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]'
def label(ct):return ' − '.join(names[x] for x in ct.split('-'))
def write_table(name,cols,rows):
    with (R/name).open("x",encoding="utf-8-sig",newline="") as f:pd.DataFrame(rows,columns=cols).to_csv(f,index=False)
def sources(ds):
    path=R/ds/"source_records";path.mkdir()
    b=OLD/ds;g=S3/ds
    for file in (b/"audit").iterdir():shutil.copyfile(file,path/file.name)
    for k in ["assignment.csv.gz","counts.csv","test_masks.npz","association.csv","construction.json"]:
        shutil.copyfile(g/"audit"/k,path/("stage3_"+k))
    for f in [b/"evaluation_inputs/truth_final_evaluation_only.csv",b/"evaluation_inputs/cluster_draws.npz",*sorted((b/"evaluation_inputs").glob("video_*.npz"))]:
        shutil.copyfile(f,path/f.name)
    for s in T:
        src=hist(ds)/f"fits/{s}/shared_0";dest=path/f"video_mlp_{s}";dest.mkdir()
        for nm in ["E.pt","scale.npz"]:shutil.copyfile(src/nm,dest/nm)
def report():
    tick=time.perf_counter();allci=[];evidence=[];cost=[];history=R/"historical_code";history.mkdir()
    for file in ["build.py","scope.py","train_scope.py","infer.py","analysis.py","run.py","verify_outputs.py","commands.jsonl","protocol.json","lock.json"]:
        shutil.copyfile(OLD/file,history/file)
    shutil.copyfile(S1/"prepare.py",history/"stage1_local_audio_encoder.py")
    css="""body{max-width:1150px;margin:42px auto;padding:0 22px 64px;color:#1f323c;font:16px/1.7 'Microsoft YaHei',sans-serif}h1,h2,h3{line-height:1.36}h2{margin-top:2em;border-bottom:2px solid #48807d;padding-bottom:.3em}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:6px 10px;border-bottom:1px solid #dbe3e0;text-align:left}th{background:#eaf2f0}summary{cursor:pointer;font-weight:650;color:#265d5b}details{margin:.7em 0}.scroll{overflow:auto;margin:1em 0}.numbers td{white-space:nowrap}"""
    out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>永久音频缺失：第五阶段完整复核</title><style>'+css+'</style><main><h1>永久音频缺失下，分配策略与先验校正的适用范围</h1>',
         para('第五阶段完整复核 · CREMA-D 与 RAVDESS · 主要终点为每条录音覆盖全部六个起点的 Macro-F1。'),
         '<h2>两个主比较</h2>']
    data={}
    for ds in SETS:
        b=R/ds/"analysis";intervals=pd.read_csv(b/"intervals.csv")
        is_primary=(intervals.panel=="six")&(intervals.metric=="MacroF1")&(((intervals.experiment=="linear")&(intervals.contrast=="B-A"))|((intervals.experiment=="signal")&(intervals.contrast=="P-S")))
        intervals["role"]=np.where(is_primary,"primary","secondary_or_exploratory")
        data[ds]=intervals.set_index(["experiment","contrast","panel","metric"])
        allci.append(intervals.assign(dataset=ds))
    out+=[table(["主比较（均衡 Macro-F1）","CREMA-D 差值 [95% CI]","正向配对","RAVDESS 差值 [95% CI]","正向配对"],
        [[title,*[value for ds in SETS for r in [data[ds].loc[exp,contrast,"six","MacroF1"]] for value in [ci(r),f"{r.npositive}/9"]]] for title,exp,contrast in [("线性头：B 减 A","linear","B-A"),("原 MLP：P 减 S","signal","P-S")]]),
        para('差值单位为百分点。人工类别相关缺口下，改用类别无关分配的改善跨两种头、两库成立。在不读取情绪标签的能量机制下，CREMA-D 有较小的正向平均差，7/9 个配对为正；RAVDESS 只有 4/9 个为正，区间包含零。按事先沿用的稳定判据，两库没有复现稳定的置换优势。'),
        para('固定校正的适用范围更窄。在线性 A 上，两库均稳定改善；在 S 上，CREMA-D 均衡 F1 改变 +0.07 个百分点，在训练同分布的偏删高能量条件却下降 0.31 个百分点。RAVDESS 均衡 F1 改善 0.52 个百分点，概率质量也改善，但只有 8/9 个配对方向为正。信号依赖内容时，校正呈条件性的小收益或损失，不能当作精确后验修正。'),
        para('建议进入论文撰写，定位为训练数据访问、永久缺失与简单校正适用边界的系统实证研究。论文主张以人工类别相关分配的可复现效应为中心，把信号机制作为边界证据。冻结现有实验矩阵；现有证据不足以提出通用于信号故障的校正算法。'),
        '<h2>设计、来源和预先锁定的范围</h2>',
        para('通过项目 STATUS.md、protocol_lock.json 和第三、四阶段目录定位原件。第三阶段 A/B 的冻结特征、头、清单及第四阶段原始预测与哈希均已核查。旧第五阶段已经测过两库的 B−A、P−S 和 A 校正，旧锁将线性校正并列为主要比较、将信号均匀和最差条件列作重点，并遗漏 S 校正。本次按用户完整指令，在新增运行前锁定 B−A、P−S 的均衡面板为仅有的两个主要比较；旧测试成绩在此时已知。新增 S 校正于本次锁定后首次生成。两库均属于探索性复核。'),
        para('沿用 CREMA-D 官方 MP3、RAVDESS 发布的语音 WAV 及严格说话人独立划分。每条音频截取 8×floor(N/8) 个单声道 16 kHz 样本，忽略尾部 0–7 个样本。WavLM 每个前向批次行只含一个分段，分别计算段内归一化和池化，并附该段对数 RMS；冻结视频特征为 1,536 维。训练删除连续三段，仅交付另外五个局部特征及位置。每套融合预处理仅在相应训练交付包可见特征上拟合。每个测试输入也只有五段。'),
        para('实验一保留三次 A/B 固定缺口分配，以 7,688→6 线性 softmax 替换历史的 7,688→64→ReLU→6 分类头，并配独立 1,536→6 线性视频头。A/B/视频各用同一学习率 {0.0001, 0.0005} × 轮数 {4,10} 验证网格，依据原始输出的验证 Macro-F1 选优；同分先选较少轮数，再选较小学习率。验证共享第三阶段的固定面板（417301），在类内均衡起点；因此使用了类别无关缺失的验证资源。历史 MLP 的超参数来自此前阶段，绝对成绩差不能识别架构优劣。'),
        para('实验二只使用原 MLP。独立构造程序逐条核验原音源哈希，按历史边界计算六个三段窗口的平均平方能量，取 log(能量+10⁻¹²)，以录音内总体标准差标准化。标准差≤10⁻⁶ 时用均匀分布。起点分布为 0.2/6+0.8 softmax(βs)，β 固定为 +2、0、−2。S 从 +2 抽一次后永久固定。P 在同一训练划分中随机循环置换供体，无自身供体，可以得到相同起点。抽样与置换只接收随机数和能量或起点，不使用标签、说话人或模型损失。类别仅供监督训练及事后审计。'),
        para('S/P 沿用学习率 0.001，CREMA-D 6 轮、RAVDESS 11 轮，β=0 共享验证面板仅记录指标。所有融合头使用普通交叉熵、AdamW、权重衰减 0.001、批大小 256、每轮无放回置乱。分配种子 731035、731036、731037；训练种子 20260929、20260930、20261001。相应训练器只可读自己的五段训练包和验证包；权限日志、配对初始化与样本顺序均核对。视频模型独立训练，按训练种子共享。'),
        para('A 和 S 的校正分别从各自训练包读取 idx、y 和五个可见位置；一条训练录音仅计一次，绝不跨分配种子。对当前输入真实起点 m，q=(n[y,m]+1)/(n[y]+6)，z′[y]=z[y]−log q，温度为 1。类先验不再作其他调整。打分阶段禁止读取测试标签、能量和条件信息；先对六个可见版本冻结所有 logits 与硬预测，并记录哈希，再在独立评价程序中按历史掩码取行。S 的起点直接依赖录音内容，仅用类别条件边际分布不能恢复其内容依赖关系。'),
        para('两项各先用 CREMA-D 首个配对真实重训、推理并开封核对。线性 A/B/独立视频与 S/P 共五个头均逐参数复现。通过后复用其他 73 个已冻结头，对两库全矩阵重新推理与评价。原有独立 MLP 视频引用第四阶段复现分数。复用与重放均不增加独立证据。λ=0、样本对齐、局部编码、说话人隔离、模型读取权限及历史原始硬预测已核查。'),
        para('每次先对六个起点各算指标再等权平均；其他三个条件各用锁定的 8 次采样。信号测试种子 519203，同条录音同一采样编号跨 β 共用随机数。每个配对先计算差，再对九组等权平均。以测试说话人为单位配对 bootstrap 10,000 次，随机种子 424242，同次各方法使用相同说话人重数，保留所有录音和版本。最差值在每次抽样内、逐模型、逐指标从三个补充条件重新取得。区间主要反映给定九个模型的测试说话人不确定性；两种种子波动另列。正向稳定判据为九项均正且区间下限大于零。所有区间为普通百分位 95%，各条件及次要比较未经多重比较校正。')]
    for ds in SETS:
        d=R/ds;b=d/"analysis";a=OLD/ds/"audit";f=data[ds]
        q=pd.read_csv(b/"means.csv").set_index(["experiment","method","panel"]);pairs=pd.read_csv(b/"paired_differences.csv").set_index(["experiment","contrast","panel","assignment","train_seed"])
        priors=pd.read_csv(d/"priors/cells.csv");spl=pd.read_csv(a/"split.csv")
        allfits=[read(p) for p in (d/"fits").glob("*/fit.json")];cost.append([ds,max(z["allocated_MiB"] for z in allfits),read(d/"scores/grid_receipt.json")["peak_gpu_MiB"],read(b/"complete.json")["seconds"]])
        out+=['<h2>'+ds+'</h2>',para('训练 / 验证 / 测试：'+'；'.join(f"{len(t):,} 条、{t.actor.nunique()} 人" for k in ["train","val","test"] for t in [spl[spl.split==k]])+'。'+('沿用 7,409 条主样本，历史未配对 33 条未纳入。' if ds==SETS[0] else '沿用六个共享情绪类别。')),
              '<h3>均衡面板与固定校正</h3>',table(["实验","方法","Macro-F1 %","UAR %","NLL","Brier"],[[exp,names[n],pct(row.MacroF1),pct(row.UAR),f"{row.NLL:.4f}",f"{row.Brier:.4f}"] for (exp,n,c),row in q.iterrows() if c=="six"])]
        for exp,arm in [("linear","A"),("signal","S")]:
            corrected=arm+"_fixed";ct=corrected+"-"+arm;conds=["six",*(["keep","unlink","reverse"] if exp=="linear" else ["high","uniform","low"]),"worst"]
            out+=[table([("线性 A" if exp=="linear" else "信号 S")+" 校正减原始","F1 差 [95% CI]","正向组","UAR 差 [95% CI]","ΔNLL [95% CI]","ΔBrier [95% CI]"],
                 [[pn[c],ci(f.loc[exp,ct,c,"MacroF1"]),f"{f.loc[exp,ct,c,'MacroF1'].npositive}/9",ci(f.loc[exp,ct,c,"UAR"]),ci(f.loc[exp,ct,c,"NLL"],1),ci(f.loc[exp,ct,c,"Brier"],1)] for c in conds])]
        out+=[para('NLL 为自然对数损失，Brier 为六类概率平方误差之和，两者较低为优。识别指标差异以百分点计。')]
        err=pd.read_csv(b/"error_events.csv.gz");es=err[err.emotion=="ALL"].groupby(["experiment","method","reference","panel"])[["fixed","broken"]].agg(["sum","mean"])
        main_err=es.reset_index();main_err.to_csv(d/"error_summary.csv",index=False)
        out+=['<h3>校正改变了哪些预测</h3>',table(["均衡面板：相对参照","纠正事件","破坏事件","平均每次纠正 / 破坏"],
              [[names[method]+" 对 "+names[ref],int(row["fixed","sum"]),int(row["broken","sum"]),f'{row["fixed","mean"]:.1f} / {row["broken","mean"]:.1f}'] for (exp,method,ref,c),row in es.iterrows() if c=="six" and method in ["A_fixed","S_fixed"]]),
              para('纠正为参照预测错误且当前模型正确，破坏为参照正确且当前模型错误。事件是六起点×九组的总数，均值除以 54，不等于新增独立录音数。逐条件、逐类别和逐次采样的整数见 error_events.csv.gz。')]
        out+=['<h3>融合相对独立视频</h3>']
        for exp,vid,arms,conds in [("linear","video_linear",["A","A_fixed","B"],["six","keep","unlink","reverse","worst"]),("signal","video_mlp",["S","S_fixed","P"],["six","high","uniform","low","worst"])]:
            out+=[table([names[vid]+" 作参照",*[names[z]+" − 视频" for z in arms]],[[pn[c],*[ci(f.loc[exp,n+"-"+vid,c,"MacroF1"]) for n in arms]] for c in conds])]
        out+=['<h3>信号分配、位置与内容</h3>']
        tr=pd.read_csv(a/"signal_summary.csv");test=pd.read_csv(b/"test_mask_diagnostics.csv");u=test[test.experiment=="signal"].groupby("panel").mean(numeric_only=True)
        out+=[table(["训练种子（分配）","组","六个起点的录音数 0 → 5","类别×起点 MI (bit)","Cramér V","平均保留声能 %"],[[row.assignment,row.arm," / ".join(str(getattr(row,"start"+str(k))) for k in range(6)),f"{row.MI_bits:.4f}",f"{row.Cramers_V:.4f}",pct(row.clip_mean_retained)] for row in tr[tr.arm.isin(["S","P"])].itertuples()]),
             table(["信号测试机制","起点 0 → 5，8 次平均占比 %","保留声能 %","删除声能 %","S 的 F1 %","P 的 F1 %","P−S [95% CI]"],[[pn[c]," / ".join(f'{100*u.loc[c,"pos"+str(k)]/len(spl[spl.split=="test"]):.1f}' for k in range(6)),pct(u.loc[c,"retained_fraction"]),pct(1-u.loc[c,"retained_fraction"]),pct(q.loc[("signal","S",c),"MacroF1"]),pct(q.loc[("signal","P",c),"MacroF1"]),ci(f.loc["signal","P-S",c,"MacroF1"])] for c in ["high","uniform","low"]]),
             para('S 模型从偏删高能量到偏删低能量的 F1 降幅为 '+ci(f.loc["signal","S","drop","MacroF1"])+' 个百分点。三种测试均删除 3/8 分段，位置分布和保留声音均随 β 改变；此差异包含训练覆盖、声音内容与分配策略的共同影响。保留能量相同也不能推出情绪信息相同。')]
        picks=[("linear","B-A"),("signal","P-S"),("linear","A_fixed-A"),("signal","S_fixed-S")]
        out+=[detail("九个配对差异与两种种子波动（均衡 Macro-F1，百分点）",table(["分配种子","训练种子",*[label(ct) for exp,ct in picks]],[[m,s,*[pct(pairs.loc[(exp,ct,"six",m,s),"MacroF1"]) for exp,ct in picks]] for m in M for s in T])+table(["先对另一种种子等权平均","种子",*[label(ct) for exp,ct in picks]],[[axis,k,*[pct(pairs.reset_index().query("experiment==@exp and contrast==@ct and panel=='six'",local_dict={"exp":e,"ct":t}).loc[lambda ff:ff[axis]==k,"MacroF1"].mean()) for e,t in picks]] for axis,ks in [("assignment",M),("train_seed",T)] for k in ks]))]
        starts=pd.read_csv(b/"start_metrics.csv").groupby(["experiment","method","start"])[DESIGN["metrics"]].mean()
        def detailed(indexed):
            return [[exp,names[n],pn.get(c,c),*[pct(row[k]) for k in ["MacroF1","UAR",*C]],f"{row.NLL:.3f}",f"{row.Brier:.3f}"] for (exp,n,c),row in indexed.iterrows()]
        header=["实验","方法","面板 / 起点","F1 %","UAR %",*C,"NLL","Brier"]
        out+=[detail("逐起点、逐情绪召回率、概率质量与最差条件的完整结果",table(header,detailed(q))+table(header,detailed(starts))),
              detail("按类别、位置、分配种子的原始计数与校正概率",table(["组","分配种子","类别","位置 0 → 5 训练数 / 平滑 q"],[[arm,m,em,"　".join(f"{v.n}/{v.q:.3f}" for v in fr.sort_values("start").itertuples())] for (arm,m,em),fr in priors.groupby(["arm","assignment","emotion"])]))]
        sources(ds)
    evidence=[
      ["完整录音可访问性影响对人工机制反转的鲁棒性","第二阶段，在随机增强的反转条件下，100% 对 0% 访问的 Macro-F1 优势为 CREMA-D 14.85、RAVDESS 19.32 个百分点。","收益随测试条件变化，RAVDESS 没有建立跨条件融合优势。","访问权限、可重新遮挡训练覆盖和具体保留声音相关。","作为研究动机与条件性实证结果。"],
      ["人工类别相关分配的均衡面板劣势跨两种头","第三阶段原 MLP 和第五阶段线性头中，两库 B−A 方向一致。线性主比较为 +9.26、+10.83 点，均 9/9 为正。","信号机制下 P−S 仅 +0.81、+0.42 点，不满足两库稳定标准。","只更换了融合头；B 在封存前改换了删除内容。","支持跨融合实现，不外推至编码器或真实缺失。"],
      ["固定先验校正是人工类别关联的强基线","第四阶段 MLP 两库均衡改善 +5.79、+5.77 点；本阶段线性 A 改善 +6.99、+8.87 点。","保持关联时线性 A 校正分别损失约 8.03、9.86 点；信号 S 的改善小得多。","固定独立位置参考机制、源后验准确性与支持度均限制解释。","保留为基线，避免称为新算法。"],
      ["能量驱动永久缺失可呈现局部泛化不足","CREMA-D 的均衡 P−S 为 +0.81 [0.18, 1.39] 点，S 高到低条件降 3.35 [1.92, 4.79] 点。","RAVDESS 均衡 P−S +0.42 [−1.26, 2.16] 点，S 高到低降幅区间跨零。","P 同时改变了内容对应和保留声能；位置与情绪标签可能存在残余关联。","仅支持部分条件，不能声称跨库普遍退化。"],
      ["内容依赖机制下，固定类别先验校正表现混合","RAVDESS 均衡 +0.52 [0.14, 0.91] 点，8/9 为正，NLL/Brier 均下降。","CREMA-D 均衡 +0.07 [−0.10, 0.25] 点；偏删高能量条件 −0.31 [−0.49, −0.14] 点。","q(m|y) 是对内容的边际化，不能完整描述 q(m|x)；次要检验为普通区间。","将其写为校正边界，既有小收益也有伤害。"],
      ["剩余音频可带来条件性融合收益","CREMA-D 的校正线性 A、线性 B 均衡时优于对应视频；信号 P 在三个 β 条件均优于 MLP 视频。","RAVDESS 仅原始线性 A 在人工关联保持条件稳定高于视频，均衡面板及三个信号条件未建立稳定优势。","测试说话人为 18 / 8 人，区间仅条件于已有模型；独立视频按结构匹配。","报告每库、每个机制与独立视频的配对关系。"]]
    heads=["论文主张","支持实验","反例或边界","限制和替代解释","可采用的表述"]
    write_table("论文证据汇总.csv",heads,evidence);out+=['<h2>论文证据汇总与决定</h2>',table(heads,evidence),
       para('可以开始撰写范围收缩的实证论文。分配策略和输出校正对人工类别关联的改善跨语料、跨两种融合头；信号机制提供了限制这种推广的反例。推荐的主线是训练原音访问如何改变干预空间、永久缺失下策略与校正能恢复多少，以及在哪些内容依赖条件下恢复有限。此轮未使用真实设备故障样本，也没有通过干预分离掩码捷径和被删除情绪证据的因果作用。'),
       '<h2>运行与复现</h2>']
    cfg=read(R/"lock.json");commands=[__import__("json").loads(l) for l in (R/"commands.jsonl").read_text(encoding="utf8").splitlines()]
    out+=[para(f'新协议锁定时间为 {cfg["utc"]}，SHA-256 为 {cfg["protocol"]}。验证历史输入／结果共 {cfg["verified_files"]:,} 项。硬件 {cfg["gpu"]}，Python {sys.version.split()[0]}，PyTorch {cfg["torch"]}。本轮锁定、首配对训练、全矩阵推理、评价与核验的子进程累计 {sum(r["seconds"] for r in commands):.1f} 秒。CPU 先验校正显存不适用。'),
      table(["库","历史与重放训练头的最大 allocated MiB","本轮网格推理 allocated MiB","本轮全量评价 s"],[[ds,f'{tr:.1f}',f'{pred:.1f}',f'{sec:.2f}'] for ds,tr,pred,sec in cost]),
      para('原项目 stage5_scope_validation 下的本次时间戳子目录中保留 protocol.json、lock.json、inputs_sha256.json、commands.jsonl。各库的 priors/ 是训练权限与类别×位置计数；fits/、scores/ 是最终头、尺度、六起点逐条 logits 和预测；source_records/ 含构造统计、原始分配、测试掩码、独立 MLP 视频权重及评价真值；analysis/ 保存逐配对差值、说话人区间、逐类逐起点指标及错误事件。压缩归档引用原目录中已校验的训练特征包；使用原项目及 mer 环境可重放。把锁定脚本复制到 stage5_scope_validation 下的新时间戳目录后，以 python -B 顺序运行 run_full.py lock、smoke、grid；报告生成在统计冻结后执行。'),'</main></html>']
    with (R/"第五阶段完整复核_中文实验报告.html").open("x",encoding="utf8") as file:file.write("\n".join(out))
    with (R/"第五阶段完整复核_配对区间.csv").open("x",encoding="utf-8-sig",newline="") as file:pd.concat(allci).to_csv(file,index=False)
    dump(R/"delivery.json",dict(utc=now(),command=subprocess.list2cmdline([sys.executable,"-B",str(Path(__file__).resolve())]),seconds=time.perf_counter()-tick,html_tables=sum(x.count("<table>") for x in out),claims=len(evidence)))
    dump(R/"result_sha256.json",{p.relative_to(R).as_posix():hashfile(p) for p in sorted(R.rglob("*")) if p.is_file() and "__pycache__" not in p.parts})
if __name__=="__main__":report()

