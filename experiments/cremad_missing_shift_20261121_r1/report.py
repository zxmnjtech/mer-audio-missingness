"""Create a portable Chinese HTML report directly from audited experimental outputs."""
import base64
import html
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent
A=R/"analysis"
ALT=R/"official_mp3"
C={"clean":"完整","keep":"保持","unlink":"解除","reverse":"反转"}
M={"ERM":"常规融合","Random":"随机增强","GroupDRO":"Group DRO","Video":"独立视频分类器","Mask":"掩码分类器","AudioRandom":"独立音频分类器"}
L={"ANG":"愤怒","DIS":"厌恶","FEA":"恐惧","HAP":"高兴","NEU":"中性","SAD":"悲伤"}
BASE=["ERM","Random","GroupDRO"]
SHIFTS=["keep","unlink","reverse"]


def read(name):
    return pd.read_csv(A/(name+".csv"))


def table(cols,rows):
    cell=lambda x:html.escape(str(x))
    header="".join("<th scope='col'>"+cell(c)+"</th>" for c in cols)
    body="".join("<tr>"+"".join("<td>"+cell(x)+"</td>" for x in r)+"</tr>" for r in rows)
    return "<div class='scroll'><table><thead><tr>"+header+"</tr></thead><tbody>"+body+"</tbody></table></div>"


def p(x):
    return f"{100*x:.2f}"


def val(row):
    return p(row.macro_f1)+" / "+p(row.uar)


def ci(r):
    return f"{100*r.delta:+.2f} [{100*r.lo:+.2f}, {100*r.hi:+.2f}]"


def chart(contrasts,path):
    plt.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),"axes.unicode_minus":False})
    fig,axes=plt.subplots(1,2,figsize=(9.6,3),sharey=True,layout="constrained")
    for ax,metric,title in zip(axes,["macro_f1","uar"],["Macro-F1","UAR"]):
        for j,m in enumerate(BASE):
            for c,dy,mark,color in [("unlink",.14,"o","#256587"),("reverse",-.14,"s","#9b451e")]:
                r=contrasts.loc[m+".av.keep-"+c,metric]
                ax.errorbar(100*r.delta,2-j+dy,xerr=[[100*(r.delta-r.lo)],[100*(r.hi-r.delta)]],
                            marker=mark,color=color,capsize=3,linestyle="none",label=C[c] if j==0 else "")
        ax.axvline(0,color="#555",linewidth=1)
        ax.set(yticks=[2,1,0],yticklabels=[M[m] for m in BASE],ylim=(-.55,2.6),xlim=(-3,15),title=title,xlabel="保持减去改变条件（百分点）")
        ax.grid(axis="x",alpha=.18)
        ax.spines[["right","top","left"]].set_visible(False)
    axes[1].legend(frameon=False,loc="lower right")
    fig.savefig(path,dpi=190,facecolor="white")
    plt.close(fig)


def main():
    dest=R/"report_zh"
    dest.mkdir()
    s=read("summary").set_index(["method","view","condition"])
    contrasts=read("paired_ci").set_index(["contrast","metric"]).sort_index()
    alt=pd.read_csv(ALT/"analysis/summary.csv").set_index(["method","view","condition"])
    alt_ci=pd.read_csv(ALT/"analysis/paired_ci.csv").set_index(["contrast","metric"]).sort_index()
    seed=read("seed_metrics").set_index(["method","view","condition","seed"])
    cfg=json.loads((R/"config.json").read_text())
    ids=cfg["train_seeds"]
    fig=dest/"paired_drops.png"
    chart(contrasts,fig)
    embedded=base64.b64encode(fig.read_bytes()).decode()
    blocks=[]
    def heading(x): blocks.append("<h2>"+x+"</h2>")
    def para(x): blocks.append("<p>"+x+"</p>")
    def grid(cols,rows): blocks.append(table(cols,rows))
    para("<strong>在 CREMA-D 的这组合成缺口中，常规融合对训练时的类别关联敏感。</strong>每条测试录音都删除相同时长的一段声音，保持关联时 Macro-F1 为 71.19%，解除后为 65.09%，反转后为 59.18%。三个训练种子的反转降幅分别为 10.58、12.84 和 12.63 个百分点。随机增强获得最高的最差条件分数。现阶段建议保留它作为基线，暂停开发“保留证据约束”模块。")
    heading("三种训练方法的表现")
    para("每格为 Macro-F1 / UAR（%）。每种子先在同一批测试样本上逐次算分并平均八次掩码，再平均三个种子。完整输入为额外对照。最差值在三种压力条件中按三种子均值取最小。")
    grid(["训练方法","完整视听","关联保持","关联解除","关联反转","最差压力条件"],[
        [M[m],*[val(s.loc[m,"av",c]) for c in ["clean",*SHIFTS]],C[min(SHIFTS,key=lambda c:s.loc[m,"av",c].macro_f1)]] for m in BASE])
    para("在保持条件，常规融合比随机增强高 3.45 个 Macro-F1 百分点，反转后却低 9.10 个百分点。随机增强的最差 Macro-F1 为 67.74%，Group DRO 为 66.16%，常规融合为 59.18%。随机增强相对 Group DRO 在反转条件的 Macro-F1 差为 +1.11 个百分点，配对区间为 [−0.03, +2.20]。")
    heading("同一说话人的配对降幅")
    para("正值表示相对关联保持条件下降。括号内为按 18 名测试说话人联合重采样的 95% 百分位区间。每次整人抽取其全部语句，所有条件、方法、种子和掩码使用同一组抽样权重。每次重算混淆矩阵及非线性指标。")
    blocks.append(f"<figure><img alt='常规融合在解除与反转时均下降，两种稳健基线的下降估计接近零或为负。' src='data:image/png;base64,{embedded}'><figcaption>点为三种子均值，线为 10,000 次说话人配对 bootstrap 的 95% 区间。圆点和方点分别表示关联解除和反转。</figcaption></figure>")
    grid(["训练方法","保持减去","Macro-F1 降幅 [95% CI]","UAR 降幅 [95% CI]"],[
        [M[m],C[c],*[ci(contrasts.loc[m+".av.keep-"+c,k]) for k in ["macro_f1","uar"]]] for m in BASE for c in ["unlink","reverse"]])
    para("主要比较预设为常规融合保持减反转的 Macro-F1。它满足三种子下降方向一致且配对区间下界大于零的判据。其余区间为描述性比较，未作多重校正。区间反映固定划分和训练结果下的测试说话人不确定性，未涵盖重新划分、重新训练和所有可能遮挡。")
    para("运行前给定 2 个百分点作为本轮可接受降幅。要求解除与反转两种变化、两项指标的配对区间上界均不超过 2。随机增强和 Group DRO 均达到该判据。这个阈值仅用于本轮研究决策，实际部署容忍度尚未测量。随机增强依赖可用的完整训练录音以重新施加类别无关的遮挡；原始训练音频已不可逆缺失时，这项条件需要重新验证。")
    heading("各类别和各随机种子")
    para("下表为各类别召回率（%）。常规融合在反转后的六类召回率都下降；悲伤从 54.98% 降至 29.61%，高兴从 90.65% 降至 88.54%。单一总体均值掩盖了这种差异。")
    grid(["方法","条件",*L.values()],[[M[m],C[c],*[p(s.loc[m,"av",c][l]) for l in L]] for m in BASE for c in SHIFTS])
    blocks.append("<details><summary>查看三个训练种子的完整视听分数（Macro-F1 / UAR，%）</summary>")
    grid(["种子","方法","完整","保持","解除","反转"],[[i,M[m],*[val(seed.loc[m,"av",c,i]) for c in ["clean",*SHIFTS]]] for i in ids for m in BASE])
    blocks.append("</details>")
    heading("掩码、视频和剩余音频分别能解释什么")
    grid(["诊断输入","完整条件","保持","解除","反转"],[
        ["仅相对缺失掩码及统计量","不适用",*[val(s.loc["Mask","mask",c]) for c in SHIFTS]],
        ["独立视频头",val(s.loc["Video","video_head","clean"]),*["同一视频预测"]*3],
        ["独立音频头（类别无关增强）",*[val(s.loc["AudioRandom","audio_head",c]) for c in ["clean",*SHIFTS]]],
        *[[M[m]+"头，仅输入音频",*[val(s.loc[m,"remaining_audio",c]) for c in ["clean",*SHIFTS]]] for m in BASE],
        *[[M[m]+"头，仅输入视频",val(s.loc[m,"video_only","clean"]),*["同一视频预测"]*3] for m in BASE]])
    para("掩码分类器只接收八个缺失位、缺失比例和归一化起点。保持、解除、反转的 UAR 分别为 29.83%、16.78%、3.39%；六分类的均匀机会 UAR 为 16.67%。这验证了人工注入的关联可解码。融合头接收的是有时间顺序的局部声学表示与视频，缺口表现为连续三个零向量。掩码头的结果本身无法识别融合头作出某次预测的依据，也无法推断真实采集过程中的缺失规律。")
    para("独立音频头从完整输入的 47.75% Macro-F1 降至三种缺失条件下的约 42%。其保持减反转为 +0.69 个百分点，95% CI [−1.26, +2.68]。常规融合头关闭视频后，同一差值扩大为 +19.41 个百分点，但关闭整条模态会引入训练分布以外的输入。对应的独立视频头提供了无需音频的参考。")
    para("相同测试录音、相同分段数、相同掩码边际下，训练方法改变使反转降幅大幅收窄，支持训练关联参与了预测。不同位置也包含不同的语音、韵律和静音，保留能量随条件改变。当前对照无法分解这两条路径各占多少，亦未直接检验因果意义上的捷径。")
    heading("压力条件如何匹配")
    mask=read("mask_balance").groupby(["condition","emotion"])[["n","p_early","mean_retained_energy","mean_gap_s"]].mean()
    para("每条原始 WAV 从头切成八个等长的局部段，统一舍弃末尾 0–7 个采样点。遮挡连续三段，六种起点编号为 0–5；0–2 属于前部缺口，3–5 属于后部缺口。每条测试录音每个条件恰有一个缺口，视频始终完整。按可用段计缺失率为 37.5%，按原始采样点总数计为 37.49665%。")
    para("预设愤怒、厌恶、恐惧偏好前部缺口，其余三类偏好后部；名义前部概率为 90% / 10%，解除为 50% / 50%，反转交换两组。为匹配总量，对各类概率作同一平移，再按最大余数分配整数名额。每轮使用共同随机数分配样本和组内起点，三条件每种起点频数逐项相同，依次为 243、243、242、242、243、243。两个家族各 728 条。解除条件因整数取整而残留微小关联。")
    grid(["类别","测试数","保持：前部 %","解除：前部 %","反转：前部 %","平均缺口（秒）"],[
       [L[l],int(mask.loc["keep",l].n),*[p(mask.loc[c,l].p_early) for c in SHIFTS],f"{mask.loc['keep',l].mean_gap_s:.3f}"] for l in L])
    para("每轮使用全部 1,456 条测试样本。跨条件的样本、类别比例、整条录音时长、缺口数、每条缺口的采样点数和连续长度均精确匹配。平均缺口 0.965 秒，范围 0.500–1.864 秒。每个条件有八次随机重分配，同一组测试掩码在不同模型与训练种子之间复用。")
    grid(["类别","保持：保留能量 %","解除：保留能量 %","反转：保留能量 %"],[
       [L.get(l,"全体"),*[p(mask.loc[c,l].mean_retained_energy) for c in SHIFTS]] for l in ["ALL",*L]])
    para("能量按每条波形保留部分平方和占全部八段平方和计算，再平均。未匹配到等价的语义、发音阶段或情绪证据。能量只是可测的声学差异。")
    heading("音源与异常时长复核")
    para("主分析使用发布版 AudioWAV。历史媒体记录显示部分 WAV 是较短的转换版本，早期视听项目后来改用官方 MP3。为核对这个来源差异，补充分析按原视频特征记录逐条读取官方 MP3，与发布库的 Git LFS SHA-256 核对，用历史 FFmpeg 解码为 16 kHz 单声道浮点波形，并核对解码时长。保持样本、分组、掩码段索引、模型和验证规则相同，重新编码、拟合和评价全部三个种子。此项为数据质量复核。")
    grid(["官方 MP3","保持 F1 / UAR","解除 F1 / UAR","反转 F1 / UAR","反转 F1 降幅 [95% CI]","反转 UAR 降幅 [95% CI]"],[
        [M[m],*[val(alt.loc[m,"av",c]) for c in SHIFTS],*[ci(alt_ci.loc[m+".av.keep-reverse",k]) for k in ["macro_f1","uar"]]] for m in BASE])
    para("主分析测试集有 19 条 WAV 与视频元数据时长相差超过 0.1 秒，最大差 57.657 秒；该值来自元数据，不能单独认定音画真实错位。仅用其余 1,437 条重算已保存预测，常规融合保持为 71.23%、反转为 59.23%，降幅 12.00 个百分点。主表保留全部入选样本。两种音源使用同一批演员，属于资料敏感性分析。")
    heading("数据、模型与评价口径")
    para("以 E:/mer_fusion_project/STATUS.md、protocol_lock.json 及 ENVIRONMENT.md 确认根目录。原锁面向暂停的 MECO 任务，本次 CREMA-D 合成诊断单独登记配置，复用三个训练种子、AdamW 学习率 0.001、权重衰减 0.001、批大小上限 256、最多 12 轮及 bootstrap 种子 424242。")
    para("标签取 CREMA-D 文件名的表演者意图类别。训练、验证、测试分别沿用 development_v2 的 train / val 与 final_test_v1 的历史说话人归属，4,485 / 1,468 / 1,456 条，55 / 18 / 18 人，集合两两互斥。使用有同 ID 视频缓存的 7,409 / 7,442 条；33 条未进入缓存交集，逐条列入 excluded.json。所有入选项都有配对波形和 1,536 维视频表示。文件名、说话人、标签、划分及路径不进入分类器。")
    para("视频采用冻结 CLIP ViT-B/16 的原 16 帧人脸上下文表示，检测失败时沿用历史全画面回退。音频复用冻结 WavLM Base Plus，各段分别按本段均值和方差归一化、独立前向，按有效帧平均 768 维状态并附本段对数 RMS。批处理按本段长度确定补零宽度，不跨段注意。被删除的段在训练集标准化后整体置零。首批原始音频前三段清零后重新提取，保留五段输出最大绝对差为 0。完整输入也使用相同八段编码。")
    para("两路特征的均值及标准差只由完整训练样本拟合。三个融合头均为拼接输入、64 维 ReLU 隐层、六类输出，共 492,486 个可训练参数。常规融合按类别相关机制每轮重采样并最小化平均交叉熵。强随机增强从完整训练录音按类别无关机制每轮重采样，始终遮三段。Group DRO 与常规融合使用逐条相同的训练掩码，以六类乘前后两类缺口构成 12 组，按组内平均交叉熵指数更新权重。")
    para("每种子每个候选在验证集测试预定义的三条件、各三次掩码，选择最差条件平均 Macro-F1 最大的轮次，平局取最早。Group DRO 的组权重步长候选为 0.01、0.1。掩码头按验证保持条件选轮；视频头按固定视频输入验证。每个种子的所有模型完成选择和保存后才构造其测试压力条件。测试标签仅用于人工生成指定关联及最终计分、分层诊断。")
    para("对每次缺失抽样，先合并全部测试语句，算六类逐类 F1 与召回率，其均值分别为 Macro-F1 和 UAR。每位演员在 bootstrap 中作为完整簇。单一历史划分的三次训练无法检验跨语料、跨划分、不同缺失率、真实设备故障或老年人群的泛化。")
    heading("计算记录与可复查材料")
    basecost=read("costs")
    fc=json.loads((R/"features/SUCCESS.json").read_text())
    mc=json.loads((ALT/"features/SUCCESS.json").read_text())
    ac=pd.read_csv(ALT/"analysis/costs.csv")
    grid(["任务","进程内计时（秒）","PyTorch 峰值 allocated / reserved（MiB）"],[
        ["WAV 分段及视觉缓存核验",f"{fc['seconds']:.2f}",f"{fc['peak_allocated_MiB']:.1f} / {fc['peak_reserved_MiB']:.1f}"],
        ["WAV 每种子训练及生成预测"," / ".join(f"{x:.2f}" for x in basecost.seconds),f"{basecost.peak_allocated_MiB.max():.1f} / {basecost.peak_reserved_MiB.max():.1f}"],
        ["官方 MP3 解码核验及分段",f"{mc['seconds']:.2f}",f"{mc['peak_allocated_MiB']:.1f} / {mc['peak_reserved_MiB']:.1f}"],
        ["MP3 每种子训练及生成预测"," / ".join(f"{x:.2f}" for x in ac.seconds),f"{ac.peak_allocated_MiB.max():.1f} / {ac.peak_reserved_MiB.max():.1f}"]])
    para("设备为 RTX 4060 Ti（16,380 MiB），驱动 560.94。解释器 D:/Anaconda/envs/mer/python.exe，Python 3.10.20、PyTorch 2.12.1+cu126、Transformers 5.15.0。计时覆盖表列阶段，不含人工审计、进程启动、写报告或原有视频编码成本。显存为框架观测的峰值；桌面和其他程序另占显存。")
    para("首个尝试在第一次交叉熵处因 Windows 整型宽度失败。修正为显式 int64 后，先完成一个种子全流程与检查点独立重放，再完成另外两个种子，并在独立目录重跑首种子。首种子复跑 295,568 行硬预测逐行一致、验证选择一致，汇总只计一次。主分析三种子共 886,704 行硬预测，含所有视图和对照。每种子另独立抽取 40 条录音，重算各头及视图在指定抽样上的预测。")
    para("原项目结果子目录为 E:/mer_fusion_project/cremad_missing_shift_20261121_r1。features/manifest.csv 给出样本、演员、划分、采样点数和来源哈希。每个 runs_v2/seed_* 子目录保存预处理器、模型、验证曲线、训练/验证/测试掩码、预测和成功审计。掩码边界采用左闭右开采样点；idx 与清单连接。分析目录含每种子、每次掩码、每类、配对区间、质量与能量表。official_mp3 使用相同结构。")
    blocks.append("<details><summary>运行命令与复现顺序</summary><p>在同一项目下新建结果子目录并复制审计包根部脚本；脚本会拒绝已存在的运行目录。以该新目录为当前目录，原数据与冻结权重使用本机记录的绝对路径。</p><pre>"+html.escape(
        "$py = 'D:/Anaconda/envs/mer/python.exe'\n$env:PATH = 'D:/Anaconda/envs/mer/Library/bin;D:/Anaconda/envs/mer;' + $env:PATH\n$env:OPENBLAS_NUM_THREADS = '2'\n& $py -B prepare.py\nforeach ($s in 20260929,20260930,20261001) {\n  & $py -B experiment_v2.py --seed $s\n  if ($LASTEXITCODE) { throw 'fit failed' }\n  & $py -B audit.py $s\n  if ($LASTEXITCODE) { throw 'audit failed' }\n}\n& $py -B analyze.py\n& $py -B repeat_first.py\n& $py -B official_audio.py prepare\nforeach ($s in 20260929,20260930,20261001) {\n  & $py -B official_audio.py seed $s\n  if ($LASTEXITCODE) { throw 'fit or audit failed' }\n}\n& $py -B official_audio.py summarize\n& $py -B report.py")+"</pre></details>")
    heading("研究决策")
    para("在这个固定划分和合成机制内，可以重现常规融合随类别关联改变而退化的现象。类别无关随机增强已经满足压力条件下的降幅容忍度，且保留较高的最差条件性能。Group DRO 同样抑制降幅，在这个设置下没有显示额外的实际优势。")
    para("建议停止把新的“保留证据约束”作为下一轮模型开发目标。若后续具备独立采集机制，或能在同一段可听证据严格相同的条件下独立改变可见缺失标记，再检验随机增强是否仍有稳定残差。现有结果支持把研究资源优先用于辨别机制，尚不足以支持新增模块。")
    style="""body{max-width:920px;margin:42px auto;padding:0 24px 56px;color:#182b34;font:16px/1.72 'Microsoft YaHei',sans-serif}h1{font-size:32px;line-height:1.35}h2{font-size:22px;color:#174e62;margin:38px 0 10px}p{margin:12px 0}.meta,figcaption{font-size:14px;color:#405a65}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:7px 9px;border-bottom:1px solid #ccd7d9;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#eaf1f2;color:#24424c}tr:nth-child(even){background:#f8fafa}.scroll{overflow-x:auto;margin:12px 0}img{width:100%;height:auto}figure{margin:20px 0}details{margin:16px 0;padding:12px;border:1px solid #c8d5d8}summary{cursor:pointer;color:#164c60}pre{overflow:auto;line-height:1.5} @media print{body{margin:0;padding:0;font-size:10.5pt}h2{break-after:avoid}tr,figure{break-inside:avoid}details>*{display:block}}"""
    page="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>缺失机制偏移下的视听情绪识别</title><style>"+style+"</style></head><body><header><p class='meta'>CREMA-D · 首轮诊断实验 · 2026 年 11 月 21 日</p><h1>缺失机制偏移下的视听情绪识别</h1></header><main>"+"".join(blocks)+"</main></body></html>"
    (dest/"首轮诊断报告.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    main()
