"""Produce the Chinese report from the frozen analysis without selecting additional models."""
import pandas as pd
from order_core import *

def main():
    out=R/"analysis"
    meta=read(out/"receipt.json")
    ci=pd.read_csv(out/"paired_intervals.csv").set_index(["panel","contrast"])
    seeds=pd.read_csv(out/"nine_pairs.csv")
    labels={"ordered":"有序头","symmetric":"对称头","equal":"历史等权头","video":"独立视频"}
    def point(x,sign=True):
        return (f"{100*x:+.2f}" if sign else f"{100*x:.2f}")
    def result(panel,name):
        s=ci.loc[panel,name]
        signed="-" in name
        return f"{point(s.estimate,signed)} ［{point(s.lower95,signed)}，{point(s.upper95,signed)}］"
    primary=ci.loc["reverse","ordered-symmetric"]
    keep=meta["keep_cost_sym_minus_ord"]
    stable=meta["primary_stable"]
    msg=("关联反转时有序头稳定优于对称头，达到事前写明的标准。" if stable else
         "关联反转时未达到顺序收益的稳定性标准，按锁定规则停止扩展这一路线。")
    if stable:
        readout="可以在未参与构思的说话人或语料上独立复核这一候选。"
        if ci.loc["reverse","ordered-equal"].lower95<=0 or ci.loc["reverse","ordered-video"].lower95<=0:
            readout+="相对等权头及独立视频的实际价值仍需结合两个参照的区间判断。"
    else:
        readout="这组结果不支持将片段对的先后顺序作为已验证的方法贡献。区间给出了该实现仍允许的收益或代价范围。"
    lines=["# CREMA-D 永久缺失训练下的相邻片段顺序实验","",
           msg+f"有序减对称的 Macro-F1 为 **{point(primary.estimate)} 个百分点**，按测试说话人配对的 95% 区间为 **［{point(primary.lower95)}，{point(primary.upper95)}］**，九个种子配对中 {int(primary.positive)} 个为正。","",
           "## 反转收益和保持代价","",
           "绝对值为 Macro-F1 × 100，差值按百分点表示。每个格子给出九个配对等权平均的点估计及说话人区间。","",
           "|方法或差值|关联反转|关联保持|","|---|---:|---:|"]
    for a in METHODS:
        lines.append("|"+labels[a]+"|"+result("reverse",a)+"|"+result("keep",a)+"|")
    for a,b in CONTRASTS:
        lines.append("|"+labels[a]+" − "+labels[b]+"|"+result("reverse",a+"-"+b)+"|"+result("keep",a+"-"+b)+"|")
    lines+=["",f"把保持条件下对称头减有序头定义为采用顺序的代价，正数表示有序头损失。这项代价为 {point(keep['estimate'])} 个百分点，95% 区间为 ［{point(keep['lower95'])}，{point(keep['upper95'])}］。相对历史等权头的差异同时反映了新增片段对分支和训练的作用。", "",
            "## 九个配对重复","",
            "|掩码种子|训练种子|反转·有序|反转·对称|反转·等权|反转·视频|反转·有序减对称|保持·有序减对称|",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _,r in seeds.iterrows():
        cells=[str(int(r["mask"])),str(int(r["training"]))]
        cells+=[point(r["reverse_"+a],False) for a in METHODS]
        cells += [point(r[c+"_ordered-symmetric"]) for c in PANELS]
        lines.append("|"+"|".join(cells)+"|")
    lines+=["","analysis/nine_pairs.csv 给出两个条件下的全部模型分数，analysis/all_repeats.csv 包含每个种子差值及其区间。analysis/seed_marginals.csv 分列训练种子与掩码分配种子的边际均值。","",
            "## 输入与公平性核验","",
            "使用 CREMA-D 历史主分析集合。训练、验证、测试分别是 4,485、1,468、1,456 条录音，来自互不重叠的 55、18、18 位说话人。沿用官方 MP3 的八段严格局部 WavLM 加段内 log RMS 特征和原视频。A 组的初始三个连续缺段永久保留。训练进程获准读取的音频包中只有五个可见段。归一化参数逐个复算，与对应历史训练集的五段统计逐值相同。","",
            "在五个可见段内枚举两对互不相交、原编号差 1 的片段，一段剩余。六个缺口起点依次有 3、1、2、2、1、3 种合法配法。选择器只读取匿名录音 ID 和位置，以固定盐 15827、ID 和真实起点生成一次均匀选择，同一条录音和起点在两个模型、全部轮次和训练种子间复用。所有配对都通过邻接性与不重叠断言。两对的结果等权平均，第五段和其他四段一样参与原等权音频头。绝对位置、缺口起点以及两对的先后均不作为分类头输入，音频内容仍可能携带位置或语音线索。","",
            "固定对应的第七阶段等权音频头及独立视频头。每对 2 × 769 维声音拼接后经过共享的 1,538 → 64 → 6 ReLU 网络。两组各有 98,886 个可训练参数。有序版使用 g(前, 后)，对称版平均 g(前, 后) 与 g(后, 前)。两者都计算这两个方向。两对的平均分数加到冻结的原融合 logits 上。末层零初始化，初始预测逐值还原等权头。","",
            "两个版本使用完全相同的训练样本、标准化声音、两对索引、冻结基础分数、初始化及批次次序；共享哈希和训练记录保存在 fits。采用历史已定的 AdamW、学习率 0.001、权重衰减 0.001、批量约 256、固定 12 轮。只对新增分支拟合整句交叉熵，历史等权片段弱监督已体现在冻结参数中。共同验证面板仅作基线重放和方向对称性检查。","",
            "## 统计与解释","",
            "每个条件复用历史的八次缺口采样。先独立计算每次采样的六类 Macro-F1，再平均八个分数；每一掩码种子×训练种子先求配对差，最后等权平均九项。用历史 10,000 次配对 bootstrap（种子 424242），每次共同重采样 18 位测试说话人并携带其所有录音、缺失版本和模型预测。95% 百分位区间条件于这九个配对和固定掩码；九组模型及八次掩码均不构成独立受试者。次要比较使用普通探索性区间。","",
            "主比较在训练前锁定为关联反转条件下的有序减对称 Macro-F1。稳定收益要求九项差值全为正且区间下界大于零。此前结果已参与研究构思，本轮属于同一语料内的探索性检验。"+readout+
            "实验只考察当前五段缓存、固定两对配法和冻结基础头上的新增作用，无法分解历史性能下降的成因。",""]
    receipts=[read(fitpath(m,t)/"receipt.json") for m in M for t in T]
    pred=read(R/"predictions/receipt.json")
    runs=read(R/"design_lock.json")
    lines+=[f"18 次分支拟合运行在 {receipts[0]['device']}。九个配对进程内部合计 {sum(z['seconds'] for z in receipts):.1f} 秒，最高已分配显存 {max(z['peak_MiB'] for z in receipts):.0f} MiB。推理用时 {pred['seconds']:.1f} 秒，最高已分配显存 {pred['peak_MiB']:.0f} MiB。测试预测冻结后再读标签，历史等权和视频基线的逐条预测均已复现，历史评价数值的最大绝对复算误差为 {meta['historical_controls_max_error']:.2g}。","",
            "协议、代码与来源哈希见 protocol.json、design_lock.json 和 source_hashes.json。逐条配对在 pairs，模型与访问日志在 fits，逐样本预测在 predictions，逐次评分、配对区间与重采样结果在 analysis。完整执行命令和返回码在 commands.jsonl。"]
    dst=R/"CREMA-D_相邻片段顺序实验报告.md"
    with dst.open("x",encoding="utf8") as f:f.write("\n".join(lines)+"\n")
    write(R/"complete.json",dict(utc=now(),primary_stable=stable,report=str(dst),
        files={p.relative_to(R).as_posix():hashfile(p) for p in [dst,*sorted(out.glob("*"))]}))
    print(dst,flush=True)
if __name__=="__main__":main()

