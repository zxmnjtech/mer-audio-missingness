"""Post-run reader. Generate the Chinese report from the locked fifth-stage outputs."""
import collections,html,shutil,subprocess,time
import pandas as pd
from scope import *

L={"A":"A 类别相关","B":"B 类别无关","A_fixed":"A 固定校正","video_linear":"独立线性视频","S":"S 高能量倾向","P":"P 置换","video_mlp":"独立 MLP 视频"}
METS=DESIGN["metrics"]
PAN={"six":"六起点均衡","keep":"保持","unlink":"解除","reverse":"反转","uniform":"均匀 β=0","high":"偏删高能量 β=+2","low":"偏删低能量 β=−2","drop":"首末条件降幅","worst":"最差条件"}
def esc(v):return html.escape(str(v))
def tab(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def p(t):return '<p>'+esc(t)+'</p>'
def small(t,s):return '<details><summary>'+esc(t)+'</summary>'+s+'</details>'
def percent(v):return f"{100*v:.2f}"
def interval(r):
    return f"{100*r.estimate:+.2f} [{100*r.lo:+.2f}, {100*r.hi:+.2f}]"
def describe(name):return ' − '.join(L[k] for k in name.split('-'))
def report():
    stamp=read(R/"lock.json");merged=[];cost=[]
    css="""body{max-width:1160px;margin:40px auto;padding:0 24px 50px;color:#213138;font:16px/1.65 'Microsoft YaHei',sans-serif} h1,h2,h3{line-height:1.35}h2{border-bottom:2px solid #44746d;padding-bottom:.3em;margin-top:2em}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;margin:.5em 0 1em}th,td{padding:5px 10px;border-bottom:1px solid #d6e2dc;text-align:right}th{background:#edf4ef}td:first-child,th:first-child{text-align:left}.scroll{overflow-x:auto}summary{cursor:pointer;color:#155c50;font-weight:650}details{margin:.8em 0}"""
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第五阶段 · 结论适用范围复核</title><style>'+css+'</style><main><h1>永久音频缺失识别：结论适用范围复核</h1>',
           p('第五阶段 · CREMA-D 与 RAVDESS · 两项预先锁定的探索性实验'),'<h2>阶段结论</h2>',
           p('更换为线性分类头后，在两库的六起点均衡面板上，类别无关训练分配 B 和固定先验校正 A 均稳定优于原始 A。CREMA-D 的校正线性融合还高于匹配的线性视频 4.31 个百分点，95% 配对区间为 1.95 至 6.60。RAVDESS 的九组点估计全部低于视频。原先关于类别相关分配的结论在第二种分类头上得到支持，融合优于视频的结论仍依赖语料和实现。'),
           p('能量驱动机制给出了更窄的适用范围。对 CREMA-D，把训练起点置换给其他录音使最差条件 Macro-F1 提高 1.77 个百分点，区间为 0.73 至 2.64，九组有八组为正；均匀测试下仅提高 0.45 个百分点，区间跨零。RAVDESS 的最差条件差为 −0.01 个百分点，区间为 −1.30 至 1.67。按预设的稳定标准，置换效应未在两库复现。区间跨零不能据以断言等效。'),
           p('建议在类别相关合成分配下保留简单的固定先验校正和独立视频参照，本阶段到此收束。现有结果不足以支持针对一般信号依赖缺失开发通用校正模块。两库历史数据都参与了问题选择。证据只涉及这两个语料、同一组冻结编码器、两种融合头及所定义的合成压力测试；不能据此证明掩码捷径、真实采集故障或跨编码器泛化。'),
           '<h2>原项目与锁定设计</h2>',p(f'依据 STATUS.md 和 protocol_lock.json 定位项目；复核第三、四阶段协议、实现、模型、预测及报告。实验前锁定时间 {stamp["utc"]}，协议 SHA-256 为 {stamp["protocol"]}。输入清单含 {stamp["inputs"]:,} 项，涵盖原音源、局部特征、划分、第三阶段交付包和第四阶段可见测试输入。两项实验的掩码分配种子为 731035、731036、731037，训练种子为 20260929、20260930、20261001。'),
           p('沿用 CREMA-D 官方 MP3 及 RAVDESS 已发布语音 WAV，保留历史主分析样本和互斥说话人划分。音频为冻结 WavLM 独立分段编码的 768 维特征及对数 RMS，视频为冻结的 1,536 维特征。每条录音均分八段，连续永久删除三段，起点为 0–5。融合分类器只收到五个可见段、位置和视频。均值与标准差只用该训练交付包的可见特征拟合；归一化后将可见段放回原来的五个位置，其余位置为零。没有追加遮挡或恢复声音。'),
           '<h3>实验一：更换融合头</h3>',p('历史结构为 7,688 维拼接输入 → 64 单元 ReLU → 6 类输出，共 492,486 个参数。新增标准线性 softmax 头为 7,688 → 6，共 46,134 个参数；独立线性视频头为 1,536 → 6，共 9,222 个参数。A/B 直接读取第三阶段相同训练交付包，两组每个配对共享初始化和各候选的样本顺序。视频头对每个训练种子只训练一次，复用于三个分配种子。'),
           p('AdamW，权重衰减 0.001，批大小 256；每轮按固定种子无放回打乱。所有线性头使用相同四候选验证网格：学习率 0.0001 / 0.0005，检查点 4 / 10 轮。同一学习率两个检查点共用训练轨迹。按原始输出的验证 Macro-F1 选优，同分依次选较少轮数和较小学习率。验证使用第三阶段共享的单一固定缺口面板（种子 417301），其构造使用类别标签来均衡类内起点，这是可获得类别无关缺失验证数据的资源条件。历史 MLP 沿用第二阶段曾选的超参数，本轮线性头逐模型选参，所以两种结构的绝对分数不能用来排名架构。'),
           p('A 校正保持 α=λ=T=1。只在该 A 分配种子的训练集逐录音计数，q(m|y)=(n[y,m]+1)/(n[y]+6)，在实际起点 m 减去各类 log q(m|y)，不除类别频数。计数和第四阶段同种子矩阵逐元素一致。B 仅作参考。'),
           '<h3>实验二：信号驱动固定缺口</h3>',p('独立构造程序按源文件 SHA-256 核对后，以历史 FFmpeg 参数解码为单声道 16 kHz 浮点波形。每段 b=floor(N/8) 个样本，末尾 0–7 个样本沿历史边界舍弃。逐样本计算六个连续三段窗口的平均平方能量，取自然对数 log(energy+10⁻¹²)。在录音内按总体标准差（ddof=0）标准化；若标准差 ≤10⁻⁶，六个窗口等概率。用 q=0.2/6+0.8×softmax(βs)，β 分别为 +2、0、−2。CREMA-D 从波形重算的八段平方和与历史能量缓存逐项一致。'),
           p('S 只按 β=+2 抽一次训练缺口。P 在相同划分内以随机循环置换把 S 起点分给另一条录音，每人次无自身供体，供体可来自同一说话人，起点也可能相同。构造使用能量和预设随机数；分配与置换函数不接收类别、说话人或损失。类别仅用于随后训练和统计残余关联。S/P 每条删除样本数相同，六个位置的全局计数严格配对；每条保留的声音可不同。'),
           p('信号实验沿用历史 MLP、每库固定的学习率 0.001 和 6 / 11 轮；独立 MLP 视频复用第四阶段经逐条复现的原视频分数。信号验证为共享的 β=0 单次固定缺口（417302），仅记录指标。测试每条录音分别进入六个起点；三个 β 条件各用 8 次采样，测试种子 519203 与抽样编号组合，同一录音、同一抽样编号跨 β 共享均匀随机数，所有方法读取同一测试版本。实验二只比较原 MLP 的 S/P 和独立视频；第四阶段的类别先验公式未在此作为精确后验调整，因为起点直接依赖内容。'),
           '<h3>配对与不确定性</h3>',p('六起点逐起点评分后等权平均；其余每个条件逐次采样评分，再对 8 次等权平均。先逐掩码×训练种子求差，再对九组等权平均。10,000 次配对 bootstrap 以测试说话人为单位，种子 424242，同次所有方法、录音、版本和模型共享相同说话人重数。每个重采样和每个模型都重新从三个条件取最差识别分或最大概率损失。正向稳定要求九项差均为正且区间下限大于零。所有 95% 百分位区间仅反映给定九个模型的说话人抽样不确定性，未经多重比较校正。NLL 用自然对数，Brier 为六类平方误差之和。两种种子波动与测试抽样分开列示。')]
    for ds in SETS:
        d=R/ds;b=d/"analysis";a=d/"audit";ints=pd.read_csv(b/"intervals.csv");merged.append(ints.assign(dataset=ds));ci=ints.set_index(["experiment","contrast","panel","metric"])
        means=pd.read_csv(b/"means.csv").set_index(["experiment","method","panel"])
        split=pd.read_csv(a/"split.csv");rr=read(b/"verification.json")
        hist3=pd.read_csv(S3/ds/"analysis/paired_ci.csv");hist4=pd.read_csv(S4/ds/"analysis/intervals.csv")
        histB=hist3[(hist3.comparison=="B-A")&(hist3.panel=="six")&(hist3.metric=="MacroF1")].iloc[0]
        oldcorr=hist4[(hist4.contrast=="main-A")&(hist4.panel=="six")&(hist4.metric=="MacroF1")].iloc[0]
        parts+=['<h2>'+ds+'</h2>',p('训练 / 验证 / 测试分别为 '+' / '.join(f'{len(split[split.split==part]):,} 条、{split[split.split==part].actor.nunique()} 人' for part in ["train","val","test"])+'。'+('沿用 7,409 条主样本，原配对缓存缺少的 33 条未纳入。' if ds==SETS[0] else '使用历史六个共享情绪类别。')),
          '<h3>类别相关分配：线性头</h3>',tab(["六起点均衡","Macro-F1 %","UAR %","NLL","Brier"],[[L[n],*[fmt(means.loc[("linear",n,"six"),k]) for k,fmt in [("MacroF1",percent),("UAR",percent),("NLL",lambda v:f"{v:.3f}"),("Brier",lambda v:f"{v:.3f}")]]] for n in ["A","A_fixed","B","video_linear"]]),
          tab(["线性头配对差异","Macro-F1 百分点 [95% 区间]","九组为正","UAR 百分点 [95% 区间]"],[[describe(ct),interval(ci.loc["linear",ct,"six","MacroF1"]),f'{ci.loc["linear",ct,"six","MacroF1"].npositive:.0f}/9',interval(ci.loc["linear",ct,"six","UAR"])] for ct in DESIGN["targets"]["linear"]]),
          p(f'历史 MLP 的同面板 B−A 为 {100*histB.delta:+.2f} 个百分点，校正 A−A 为 {100*oldcorr.estimate:+.2f} 个百分点。上述方向可与线性头对照，两套调参协议的差异限制了对架构本身的解释。'),
          '<h3>信号驱动分配：原 MLP</h3>',tab(["共同测试面板","S F1 %","P F1 %","独立视频 F1 %","P−S 百分点 [95% 区间]","九组为正","P−视频 百分点 [95% 区间]"],[[PAN[c],*[percent(means.loc[("signal",n,c),"MacroF1"]) for n in ["S","P","video_mlp"]],interval(ci.loc["signal","P-S",c,"MacroF1"]),f'{ci.loc["signal","P-S",c,"MacroF1"].npositive:.0f}/9',interval(ci.loc["signal","P-video_mlp",c,"MacroF1"])] for c in ["six","high","uniform","low","worst"]])]
        power=pd.read_csv(a/"signal_summary.csv")
        pmean=power.groupby("arm")[["clip_mean_retained","MI_bits"]].mean()
        parts+=[p(f'三次分配取平均，S / P 每条录音保留声能占比分别为 {percent(pmean.loc["S","clip_mean_retained"])}% / {percent(pmean.loc["P","clip_mean_retained"])}%；类别与起点的经验互信息分别为 {pmean.loc["S","MI_bits"]:.4f} / {pmean.loc["P","MI_bits"]:.4f} bits。有限样本下置换后仍可有残余关联。声能差异说明两组具体保留内容不同，这些数据不能把结果归因于标签关联、能量或情绪证据中的单一因素。'),
            tab(["分配种子","组","起点 0","1","2","3","4","5","互信息 bits","Cramér V","保留声能 %"],[[r.assignment,r.arm,*[getattr(r,f"start{k}") for k in range(6)],f"{r.MI_bits:.4f}",f"{r.Cramers_V:.4f}",percent(r.clip_mean_retained)] for r in power[power.arm.isin(["S","P"])].itertuples()])]
        tm=pd.read_csv(b/"test_mask_diagnostics.csv");tm=tm[tm.experiment=="signal"].groupby("panel").mean(numeric_only=True)
        parts+=[p('三种测试规则在同一批录音上的平均保留声能分别为 '+ '、'.join(PAN[c]+' '+percent(tm.loc[c,"retained_fraction"])+'%' for c in BETAS)+'。训练与测试缺口位置分布和保留内容都可能影响识别；剩余总能量高并不意味着剩余情绪线索更多。')]
        fits=[read(pth) for pth in (d/"fits").glob("*/fit.json")]
        choose=collections.Counter((r["arm"],r["winner"]["lr"],r["winner"]["epochs"]) for r in fits)
        nedge=sum(r["winner"]["lr"]==.0005 and r["winner"]["epochs"]==10 for r in fits if r["arm"] in ["A","B","video_linear"])
        parts+=[p(f'21 个线性头中有 {nedge} 个选到网格内较大学习率及最长训练轮次。评估对应此预设预算，对网格外最优值保持开放。'),
          small("各头实际入选设置",tab(["方法","学习率","轮数","入选次数"],[[L[n],lr,ep,k] for (n,lr,ep),k in sorted(choose.items())]))]
        by=pd.read_csv(b/"paired_differences.csv").set_index(["experiment","contrast","panel","assignment","train_seed"])
        specs=[("linear","B-A","six"),("linear","A_fixed-A","six"),("linear","A_fixed-video_linear","six"),("signal","P-S","uniform"),("signal","P-S","worst")]
        parts+=[small("九个配对的 Macro-F1 差异（百分点）",tab(["分配种子","训练种子","线性 B−A","线性校正−A","线性校正−视频","信号均匀 P−S","信号最差 P−S"],[[m,s,*[percent(by.loc[(*target,m,s),"MacroF1"]) for target in specs]] for m in M for s in T]))]
        sg=pd.read_csv(b/"seed_marginals.csv").set_index(["experiment","contrast","panel","axis","seed"])
        parts+=[small("掩码种子和训练种子的边际均值（百分点）",tab(["先对另一种种子平均","种子","线性 B−A","线性校正−A","线性校正−视频","信号均匀 P−S","信号最差 P−S"],[[label,k,*[percent(sg.loc[(*t,axis,k),"MacroF1"]) for t in specs]] for axis,label,values in [("assignment","缺口分配",M),("train_seed","训练",T)] for k in values]))]
        starts=pd.read_csv(b/"start_metrics.csv").groupby(["experiment","method","start"])[METS].mean()
        parts+=[small("各面板的宏指标、概率质量与逐类召回率",tab(["实验","方法","条件","F1 %","UAR %","NLL","Brier",*C],[[exp,L[n],PAN[c],percent(row.MacroF1),percent(row.UAR),f"{row.NLL:.3f}",f"{row.Brier:.3f}",*[percent(row[k]) for k in C]] for (exp,n,c),row in means.iterrows()])),
                small("各起点 Macro-F1 / UAR（%）",tab(["实验","方法","起点","F1","UAR"],[[exp,L[n],k,percent(v.MacroF1),percent(v.UAR)] for (exp,n,k),v in starts.iterrows()]))]
        cost.append([ds,f'{read(a/"build.json")["seconds"]:.1f}',f'{sum(z["seconds"] for z in fits):.1f}',f'{read(d/"scores/receipt.json")["seconds"]:.1f}',f'{read(b/"complete.json")["seconds"]:.1f}',f'{max(z["allocated_MiB"] for z in fits):.1f}',f'{read(d/"scores/receipt.json")["peak_gpu_MiB"]:.1f}'])
    inputs=read(R/"input_sha256.json");logs=[json.loads(t) for t in (R/"commands.jsonl").read_text(encoding="utf8").splitlines()]
    parts+=['<h2>核验与复现</h2>',p('共有 42 个验证选出的线性头（含 6 个独立视频头）和 36 个 S/P 融合头。每库各有九个 A/B 配对及九个 S/P 配对，无测试后新增模型、机制或种子。独立复算以原始八段能量重建采样概率，核实 S 的抽样与 P 的供体映射，核对可见段归一化与选参日志，以 CPU 重放各方法的抽样预测，并独立重算两库线性 B−A、校正 A−A 及信号最差 P−S 的说话人区间。'),
    p(f'{stamp["gpu"]}；Python {sys.version.split()[0]}、PyTorch {stamp["torch"]}。命令各自计时合计 {sum(r["seconds"] for r in logs):.1f} 秒，其中两库音频构造并行。下表训练列为各选参/训练循环的累计耗时，不含各个进程启动和预处理；峰值为 PyTorch allocated MiB。固定先验校正在 CPU 上运行，显存不适用。'),
    tab(["语料","原音构造 s","训练循环 s","冻结推理 s","评价与 bootstrap s","训练峰值 MiB","推理峰值 MiB"],cost),
    p('run.py 依次接受 lock、construct、train、test。复现时在原项目新的空结果目录复制六个锁定的 Python 文件，使用 D:/Anaconda/envs/mer/python.exe -B 逐步运行。第三、四阶段目录及其缓存须可读。protocol.json、lock.json、input_sha256.json 和 commands.jsonl 保存方案、代码版本、来源与执行命令。audit/ 保存分配与供体清单、六窗概率、能量、实际掩码及频数；fits/ 保存权重、训练可见尺度、验证候选及权限记录；scores/ 保存逐条逐起点 logits 和硬预测；analysis/ 保存逐配对指标、区间、种子波动和逐类错误纠正/破坏。独立视频 MLP 跨三个分配种子共享。'),
    p('交付归档内附两库测试真值和掩码供离线复算；受限训练交付包保存在原项目 inputs/，压缩包中用哈希及重建程序引用。'),'</main></html>']
    with (R/"第五阶段_结论适用范围复核_实验报告.html").open("x",encoding="utf8") as f:f.write("\n".join(parts))
    pd.concat(merged).to_csv(R/"第五阶段_两库配对区间.csv",index=False)
    for ds in SETS:
        out=R/ds/"evaluation_inputs";out.mkdir()
        for src in [S4/ds/"evaluation_inputs/truth_final_evaluation_only.csv",S3/ds/"audit/test_masks.npz",S4/ds/"analysis/cluster_draws.npz",*[S4/ds/f"scores/video_{s}.npz" for s in T]]:
            shutil.copyfile(src,out/src.name)
    files=[p for p in R.rglob("*") if p.is_file() and "inputs" not in p.relative_to(R).parts and "__pycache__" not in p.parts]
    dump(R/"result_sha256.json",{p.relative_to(R).as_posix():hashfile(p) for p in sorted(files)})
if __name__=="__main__":report()

