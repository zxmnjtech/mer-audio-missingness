"""Build the self-contained Chinese report from the audited, pre-specified analysis."""
import base64,html,sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from common import *

CN={"six":"六起点均衡","keep":"关联保持","unlink":"关联解除","reverse":"关联反转","complete":"完整输入","worst":"最差压力条件","drop":"保持减反转"}
ARM={"A":"A 类别相关","B":"B 类别无关","E":"独立视频"}
EMO=["愤怒","厌恶","恐惧","高兴","中性","悲伤"]
parts=[]
def p(x): parts.append("<p>"+x+"</p>")
def h(x): parts.append("<h2>"+x+"</h2>")
def details(x): parts.append("<details><summary>"+x+"</summary>")
def end(): parts.append("</details>")
def grid(header,rows):
    esc=lambda x:html.escape(str(x))
    parts.append("<div class='scroll'><table><thead><tr>"+"".join("<th>"+esc(k)+"</th>" for k in header)+"</tr></thead><tbody>"+
        "".join("<tr>"+"".join("<td>"+esc(x)+"</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table></div>")
def pct(x): return f"{100*x:.2f}"
def diff(x): return f"{100*x:+.2f}"
def both(row):return pct(row.MacroF1)+" / "+pct(row.UAR)
def interval(row):return f"{diff(row.delta)} [{diff(row.lo)}, {diff(row.hi)}]"
def get(ds,name):return pd.read_csv(R/ds/"analysis"/(name+".csv"))
def ci(ds):return get(ds,"paired_ci").set_index(["comparison","panel","metric"]).sort_index()
def armmean(ds):return get(ds,"all_metrics").groupby(["arm","panel"])[["MacroF1","UAR"]].mean()
def plot(dest):
    plt.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),"axes.unicode_minus":False})
    fig,axs=plt.subplots(1,2,figsize=(9.8,3.2),sharex=True,sharey=True,layout="constrained")
    for i,ds in enumerate(SETS):
        f=ci(ds);ax=axs[i]
        for j,(contrast,panel) in enumerate([("B-A","six"),("B-A","worst"),("B-E","six")]):
            for color,marker,dy,k in [("#155c73","o",.12,"MacroF1"),("#944226","s",-.12,"UAR")]:
                x=f.loc[contrast,panel,k];mu=x.delta*100
                ax.errorbar(mu,2-j+dy,xerr=[[mu-x.lo*100],[x.hi*100-mu]],color=color,marker=marker,capsize=3,
                    linestyle="none",label=k if j==0 else "")
        ax.set_title(ds);ax.axvline(0,linewidth=1,color="#555");ax.grid(axis="x",alpha=.2)
        ax.set(yticks=[2,1,0],yticklabels=["B − A，均衡","B − A，最差","B − 视频，均衡"],ylim=(-.5,2.5),xlabel="配对差异（百分点）")
        ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside upper center",ncol=2,frameon=False)
    fig.savefig(dest,dpi=170,facecolor="white");plt.close(fig)

def corpus_tables(ds):
    c=ci(ds); av=armmean(ds)
    h(ds+" 的条件、起点与随机性")
    p("表中为 Macro-F1 / UAR（%）。各压力条件先平均八次历史掩码。最差条件在每个配对、每组、每项指标内对保持、解除、反转取最小，再平均九个重复。完整输入仅作附加评价。")
    grid(["面板","A 类别相关","B 类别无关","独立视频","B−A F1 [95% CI]","B−A UAR [95% CI]"],[
        [CN[k],*[both(av.loc[a,k]) for a in "ABE"],*[interval(c.loc["B-A",k,metric]) for metric in ["MacroF1","UAR"]]]
        for k in ["six","keep","unlink","reverse","worst","complete","drop"]])
    p("末行表示保持至反转的降幅，B−A 为两组降幅之差；负值表示 B 的降幅更小。不同压力条件保留的具体声音不同。")
    f=get(ds,"pair_differences")
    detail=f[f.comparison=="B-A"].set_index(["assignment","train_seed","panel"]).sort_index()
    grid(["分配种子","训练种子","均衡 ΔF1 / ΔUAR","最差 ΔF1 / ΔUAR"],[
        [m,s,*[" / ".join(diff(v) for v in detail.loc[m,s,k][["MacroF1","UAR"]]) for k in ["six","worst"]]] for m in MASKS for s in SEEDS])
    marg=get(ds,"seed_marginals")
    for axis,name in [("assignment","掩码分配"),("training","训练")]:
        z=marg[(marg.axis==axis)&(marg.comparison=="B-A")&(marg.panel=="six")&(marg.metric=="MacroF1")].sort_values("level")
        p(f"按{name}种子依次分组，先平均另一维，均衡面板 B−A 的 F1 差为 "+"、".join(diff(v) for v in z["mean"])+
          f" 点。三个边际均值的样本标准差为 {pct(z.sd_of_level_means.iloc[0])} 点。")
    details("各起点表现、各类别召回率及两组相对视频的差异")
    starts=get(ds,"start_scores").groupby(["arm","start"])[["MacroF1","UAR"]].mean()
    grid(["缺口起点（0–5）",*ARM.values()],[[k,*[both(starts.loc[a,k]) for a in "ABE"]] for k in range(6)])
    raw=get(ds,"arm_scores").groupby(["arm","panel"])[LABELS].mean()
    grid(["组别","面板",*EMO],[[ARM[a],CN[k],*[pct(x) for x in raw.loc[a,k]]] for k in PANELS for a in "ABE"])
    grid(["比较","面板","ΔF1 [95% CI]","ΔUAR [95% CI]"],[[a+"−视频",CN[k],*[interval(c.loc[a+"-E",k,metric]) for metric in ["MacroF1","UAR"]]]
        for a in "AB" for k in [*PANELS,"worst"]])
    end()
    corr=pd.read_csv(R/ds/"analysis/corrections_draw.csv.gz")
    details("视频错误被纠正、视频正确被破坏的数量")
    p("下表为同一比较中的纠正数 / 破坏数总和。均衡面板含 9×6 次完整测试集预测，压力面板各含 9×8 次，完整输入为 9 次。逐配对、逐次、逐类整数在 corrections_draw.csv.gz 中。")
    csum=corr.groupby(["arm","panel","emotion"])[["fixed","broken"]].sum()
    def count(a,k,l):
        v=csum.loc[a,k,l]
        return f"{int(v.fixed):,} / {int(v.broken):,}"
    grid(["面板","A 纠正 / 破坏","B 纠正 / 破坏"],[[CN[k],count("A",k,"ALL"),count("B",k,"ALL")] for k in PANELS])
    grid(["均衡面板类别","A 纠正 / 破坏","B 纠正 / 破坏"],[[q,count("A","six",l),count("B","six",l)] for q,l in zip(EMO,LABELS)])
    end()
    audit=R/ds/"audit"
    assoc=pd.read_csv(audit/"association.csv")
    details("类别 × 起点的精确计数、全局频数与残余关联")
    grid(["种子","组别","全局起点 0 → 5","互信息（bits）","Cramér’s V","类内概率偏离全局的最大值（百分点）"],[
        [int(z.seed),z.arm," / ".join(str(int(z[f"start{k}"])) for k in range(6)),f"{z.MI_bits:.8f}",f"{z.Cramers_V:.5f}",f"{100*z.max_abs_conditional_minus_global:.4f}"]
        for _,z in assoc.iterrows()])
    counts=pd.read_csv(audit/"counts.csv")
    grid(["分配种子","组","情绪",0,1,2,3,4,5],[[row.seed,row.arm,row.emotion,*[getattr(row,"start"+str(k)) for k in range(6)]] for row in counts.itertuples()])
    p("V 为共享验证面板。A 先按类别设置前后家族名额，再随机指定具体录音及家族内起点；B 根据 A 的六个全局名额，在每类内以相差至多一条的名额随机分配六个起点。整数样本使完全独立有时不可实现。")
    end()
    ct=pd.read_csv(audit/"content_summary.csv")
    agg=ct.groupby(["arm","y"]).mean(numeric_only=True)
    details("保留能量、活动时长与位置覆盖")
    grid(["组别","类别","保留能量比例 %","活动时长（秒）","可听时长（秒）","八段各自可见率 %"],[
        [ARM[a],"全部" if i==-1 else EMO[i],pct(agg.loc[a,i].energy_fraction),f"{agg.loc[a,i].active_seconds:.3f}",
         f"{agg.loc[a,i].audible_seconds:.3f}"," / ".join(f"{100*agg.loc[a,i]['heard'+str(k)]:.1f}" for k in range(8))] for i in range(-1,6) for a in "AB"])
    p("全局删除量逐录音一致；上表为三次分配的均值。能量比例先用每条录音的保留平方和除以八段总平方和，再按录音平均。活动时长为局部 20 毫秒帧达到 −40 dBFS 的真实采样时长之和。两者均为声学代理。全局位置覆盖一致可以和类内覆盖差异同时成立。未按这些统计删样本或选择分配。")
    end()

def decision(ds):
    c=ci(ds)
    def state(key,panel):
        rows=[c.loc[key,panel,k] for k in ["MacroF1","UAR"]]
        if all(z.positive==9 and z.lo>0 for z in rows): return "九个配对的两项指标均为正，两个说话人区间下界均高于零"
        if all(z.positive==0 and z.hi<0 for z in rows): return "九个配对均为负，两个说话人区间上界均低于零"
        return "未达到九个配对同向且两项区间均支持正增益的判据"
    p(f"<strong>{ds}。</strong>均衡面板的分配策略比较{state('B-A','six')}；B 相对视频{state('B-E','six')}。")

def main():
    for ds in SETS: assert read(R/ds/"analysis/success.json")["pairs"]==9 and read(R/ds/"audit/independent_final.json")["scalers_refit"]
    folder=R/"report_zh";folder.mkdir()
    h("均衡测试面板的主要发现")
    for ds in SETS:
        c=ci(ds)
        p(f"<strong>{ds}</strong>　B 减 A 的 Macro-F1 为 {interval(c.loc['B-A','six','MacroF1'])} 个百分点；B 减独立视频为 {interval(c.loc['B-E','six','MacroF1'])} 个百分点。")
    grid(["语料","比较","面板","Δ Macro-F1 [95% CI]","Δ UAR [95% CI]"],[
        [ds,{"B-A":"类别无关减类别相关","A-E":"类别相关减视频","B-E":"类别无关减视频"}[a],CN[k],
         *[interval(ci(ds).loc[a,k,metric]) for metric in ["MacroF1","UAR"]]] for ds in SETS for a,k in [("B-A","six"),("B-A","worst"),("A-E","six"),("B-E","six")]])
    fig=folder/"配对差异.png";plot(fig)
    parts.append("<figure><img alt='两库的分配策略差异和融合相对视频增益，精确值见前表。' src='data:image/png;base64,"+
        base64.b64encode(fig.read_bytes()).decode()+"'><figcaption>点为九个配对差异的等权均值，线为整人配对重采样的 95% 百分位区间。各组点和线使用同一横轴。</figcaption></figure>")
    h("实际比较了什么")
    p("A 为类别相关的固定缺口，B 为类别无关的固定缺口。每个语料各 3 个分配种子 × 3 个训练种子，共 9 对、18 次视听融合训练；两库合计 36 次。独立视频预测复用第二阶段，每个训练种子仅有一个参照。")
    p("源项目的 STATUS.md 与 protocol_lock.json 指向较早的 MECO 任务。另行核对第一阶段的局部编码器实现，以及第二阶段的协议、报告、100% 数据构造包、0% 权限清单、测试掩码、已保存预测和模型选择记录。CREMA-D 沿用官方 MP3 与原 7,409 条配对样本；RAVDESS 沿用原生音频及对应视频的六个共同情绪，共 1,056 条语句。两库分别训练。")
    grid(["数据集","训练：人 / 条","验证：人 / 条","测试：人 / 条","AdamW 学习率","固定训练轮数"],
        [[ds,*[f"{int(g.loc[k,'actor'])} / {int(g.loc[k,'idx'])}" for k in ["train","val","test"]],read(R/"protocol.json")["training"][ds]["lr"],
          read(R/"protocol.json")["training"][ds]["epochs"]] for ds in SETS for g in [pd.read_csv(R/ds/"audit/split.csv").groupby("split").agg({"actor":"nunique","idx":"size"})]])
    p("实际编码器把 16 kHz 单声道波形切为八个等长段，舍弃不足八个采样点的尾数。每段独立归一化、独立经过冻结 WavLM Base Plus，形成 768 维状态均值和一维本段对数 RMS。冻结 CLIP 的全时段视频表示为 1,536 维。初始缺口在六个可能起点中选一个，连续删除三段，每条训练与验证语音永久只剩五段。两组每条的删除时长均为 3 × bin_samples / 16000 秒。")
    p("用第二阶段的前后家族定义生成 A：愤怒、厌恶、恐惧偏前，其余三类偏后，名义条件概率 90%/10%，前后总体名额校正并取整。731035 的 A 逐条再现第二阶段固定掩码。B 以类别作为实现独立配额的分层变量，随机化各类顺序和类内样本，在每类均匀分配起点并精确满足 A 的全局频数。这个分配器只接收类别、全局名额及固定随机流，不接收声音、模型或得分。")
    p("训练档只有五个可见向量及它们的段序、视频、标签和不作输入的样本索引。均值与标准差各自在本组可见训练段上拟合，视频尺度亦只用训练样本；输入拼回八个有序位置，空位填标准化零。分类器为 64 维 ReLU 隐层的普通视听拼接头，492,486 个参数，普通交叉熵。固定权重衰减 0.001、批次上限 256，每个配对使用完全相同的初始参数、批序和总更新数。")
    p("超参数采用每库第二阶段历史首种子 20260929 在固定缺口常规训练中由验证选出的实际配置，对全部九个配对冻结。每库单独生成分配种子 417301 的类别无关固定验证面板，两组共享相同原始可见输入。只在固定末轮核查验证表现，无早停、超参数搜索或掩码筛选。结论对应这一历史超参数及共享固定验证资源设置。独立视频虽有自身的历史验证选参，视觉输入与人员划分相同，音频验证面板的改变不改变其输入。")
    p("两库的协议、分析与执行代码以及来源文件的 SHA-256 在首个第三阶段测试之前写入 lock.json。先用 CREMA-D 的首个配对完成训练、均衡评分、检查点独立重放与权限审计，再执行其余组合。训练进程的文件读取白名单阻止打开完整训练包、测试包、另一组的训练包、能量明细和完整声学缓存。独立审计逐值比对所有可见向量、重算全部训练尺度，并从视频检查点复算全部参照预测。此为实际运行的应用层读取控制。")
    h("统计口径")
    p("Macro-F1 为六类 F1 的宏平均，UAR 为六类召回率均值。均衡面板中，每条测试录音在起点 0–5 各出现一次。先在每个起点上对全部录音算指标，再对六个起点等权平均。补充的保持、解除、反转逐条复用第二阶段的八次掩码，完整输入单列。测试标签只参与预定义的合成条件及最终评价。")
    p("每个配对先算 B−A 或相对视频的差，再等权平均九个差。以测试说话人为簇配对 bootstrap 10,000 次，种子 424242；每次对所有组、两种随机性和所有遮挡版本使用相同的整人抽样权重，重算指标、条件最小值和差异。95% 百分位区间主要反映测试说话人抽样不确定性。分配与训练种子各自的变化单列。视频参照随训练种子与对应融合头配对，重复引用不会增加独立视频训练数。多项结果为描述性区间，未经多重比较校正。")
    for ds in SETS: corpus_tables(ds)
    h("研究决策与解释边界")
    for ds in SETS: decision(ds)
    for paragraph in read(R/"interpretation.json"): p(paragraph)
    p("两组分配会永久删除不同的语音内容，也会改变特定类别在各位置的训练覆盖。这里估计的是缺口分配策略的总体影响，不能单独识别掩码捷径的因果效应。能量或活动时长近似也不能保证保留了同样的韵律、语言或情绪信息。没有据此删除任何样本。两库均为人工缺失实验；第二阶段 RAVDESS 结果参与了设计，本轮 RAVDESS 是预先锁定的后续复核。")
    h("审计与复现")
    for ds in SETS:
        fits=[read(q) for q in (R/ds/"fits").glob("*/fit.json")]
        evals=[read(q) for q in (R/ds/"predictions").glob("*/evaluation.json")]
        p(f"{ds}：构造 {read(R/ds/'audit/construction.json')['seconds']:.2f} 秒；18 次训练进程内合计 {sum(x['seconds'] for x in fits):.2f} 秒，最高 GPU allocated / reserved 为 {max(x['allocated_MiB'] for x in fits):.1f} / {max(x['reserved_MiB'] for x in fits):.1f} MiB；9 次配对评价合计 {sum(x['seconds'] for x in evals):.2f} 秒，最高分配 {max(x['peak_MiB'] for x in evals):.1f} MiB。复用既有编码缓存，以上不含历史编码成本、进程启动和审批等待。")
    p("每库 audit/ 保存逐条分配及允许可见的位图、精确计数、残余关联、活动与能量、来源及校验。fits/ 保存检查点、尺度、验证预测、权限日志和公平性哈希。predictions/ 的每个 NPZ 含 idx、A、B、E；A/B 前六行为六个起点，第七行为完整输入，E 为按 idx 排列的视频硬预测。用 audit/test_masks.npz 的历史起点按列索引即可还原每次压力条件预测。analysis/ 含逐配对、逐类、逐起点、纠正与破坏计数及全部配对区间。")
    p("在原项目下的新空目录中复制本次 Python 脚本，保留原项目和上一阶段数据。使用 D:/Anaconda/envs/mer/python.exe，以 mer/Library/bin 加入 PATH；用 OPENBLAS_NUM_THREADS=2 复现本次 CPU 汇总。实验入口如下。")
    parts.append("<pre>python -B drive.py lock\npython -B drive.py smoke\npython -B verify_inputs.py CREMA-D smoke\npython -B drive.py grid\npython -B verify_inputs.py CREMA-D final\npython -B verify_inputs.py RAVDESS final</pre>")
    css="""body{max-width:1030px;margin:40px auto;padding:0 24px 54px;font:16px/1.76 'Microsoft YaHei',sans-serif;color:#182e35}h1{font-size:32px;line-height:1.35}h2{font-size:23px;margin:34px 0 9px;color:#18516a}header small,figcaption{color:#425d66}.scroll{overflow-x:auto;margin:12px 0}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{white-space:nowrap;text-align:right;padding:7px 8px;border-bottom:1px solid #d0dcdf}th{background:#e9f1f4}td:first-child,th:first-child{text-align:left}details{border:1px solid #d4dfe1;padding:10px 14px;margin:10px 0}summary{cursor:pointer;color:#1b5065}pre{overflow:auto;background:#f0f5f5;padding:14px}figure{margin:19px 0}img{width:100%;height:auto}figcaption{font-size:14px}"""
    page="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>第三阶段固定缺口分配实验</title><style>"+css+"</style></head><body><header><small>视听情绪识别 · 第三阶段 · 2026 年 11 月 21 日</small><h1>永久缺失时，按类别独立分配缺口能否改善识别？</h1></header><main>"+"".join(parts)+"</main></body></html>"
    (folder/"第三阶段固定缺口分配报告.html").write_text(page,encoding="utf8")

if __name__=="__main__": main()
