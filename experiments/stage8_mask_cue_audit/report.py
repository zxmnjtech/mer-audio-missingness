"""Publish the Chinese report from frozen stage 8 artifacts and check the historical source of 12.02 points."""
from pathlib import Path
from html import escape
import json
import hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
PROJECT=next(p for p in OUT.parents if (p/"STATUS.md").is_file())
S7=PROJECT/"stage7_segment_visibility_weighting"
FIRST=PROJECT/"cremad_missing_shift_20261121_r1"
REPORT="第八阶段_缺口位置提示与片段权重核查.html"

def read(name):
    return json.loads((OUT/name).read_text(encoding="utf8"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def frame(name):
    return pd.read_csv(OUT/name)

def table(headers,rows):
    def row(values,tag):
        return "<tr>"+"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return "<div class='scroll'><table><thead>"+row(headers,"th")+"</thead><tbody>"+"".join(row(r,"td") for r in rows)+"</tbody></table></div>"

def make():
    replay=frame("A_replay_by_model.csv")
    control=frame("control_inputs_by_model.csv")
    fs=frame("model_results.csv")
    trace=frame("source_trace.csv")
    weights=frame("weight_identity_144.csv")
    ess=frame("weight_ess.csv")
    ci=frame("control_speaker_intervals.csv")
    checks=frame("A_forward_input_checks.csv")
    params=read("protocol.json")
    assert len(replay)==len(control)==len(fs)==9 and len(checks)==54
    assert all(sha(OUT/"predictions"/k)==h for k,h in read("scores_frozen.json").items())
    assert (replay.logit_max_error==0).all() and (replay.probability_max_error==0).all()
    assert (control.bitwise_invariant).all() and (control.max_historical_logit_diff==0).all()
    assert np.all(ci[["estimate","lo","hi"]].to_numpy()==0)
    # Reproduce the actual float32 conversion used immediately before the stage 7 auxiliary loss.
    src=(S7/"train.py").read_text(encoding="utf8")
    assert 'z[a].astype("f")' in src
    w32=[]
    for m,sub in weights.groupby("mask"):
        with np.load(S7/f"weights/{m}.npz") as z:
            w3=z["record"].astype("f").astype("d")
            w4=z["segment"].astype("f").astype("d")
            y,slots=z["y"],z["slots"]
        for r in sub.itertuples():
            hit=(y[:,None]==r.y)&(slots==r.slot)
            assert hit.sum()==r.n_visible
            a,b=w3[hit].mean(),w4[hit].mean()
            w32.append(dict(mask=m,y=r.y,slot=r.slot,mean_3_after_float32=a,mean_4_after_float32=b,
                            difference_after_float32=a-b))
    allw=weights.merge(pd.DataFrame(w32),on=["mask","y","slot"],validate="one_to_one")
    allw.to_csv(OUT/"第八阶段_逐类别位置权重核查.csv",index=False,encoding="utf-8-sig",mode="x")
    assert len(allw)==144
    raw=allw.raw_difference.abs().max();applied=allw.applied_difference.abs().max()
    fp32=allw.difference_after_float32.abs().max()
    assert fp32<1.e-6
    history=[]
    for group,folder in [("首轮 AudioWAV 主分析",FIRST/"analysis"),("首轮官方 MP3 补充分析",FIRST/"official_mp3/analysis")]:
        path=folder/"paired_ci.csv"
        r=pd.read_csv(path).set_index(["contrast","metric"]).loc["ERM.av.keep-reverse","macro_f1"]
        history.append(dict(source=group,file=str(path),sha256=sha(path),delta=r.delta,lo=r.lo,hi=r.hi))
    assert f"{history[0]['delta']*100:.2f}"=="12.02" and f"{history[1]['delta']*100:.2f}"=="11.45"
    pd.DataFrame(history).to_csv(OUT/"historical_drop_source.csv",index=False,encoding="utf-8-sig",mode="x")
    page=["""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>缺口位置提示与片段权重核查</title>
    <style>body{max-width:1010px;margin:40px auto;padding:0 20px;font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif;color:#172e36}
    h1,h2{line-height:1.3}h2{margin-top:1.7em;border-bottom:1px solid #d2dedb;padding-bottom:6px}p{max-width:91ch}.result{background:#eaf5f2;padding:10px 16px;border-left:4px solid #217560}.scroll{overflow-x:auto}
    table{border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums;margin-bottom:15px}td,th{padding:6px 10px;border-bottom:1px solid #d8e0df;text-align:left}th{background:#edf2f2}code{overflow-wrap:anywhere}summary{color:#174f47;cursor:pointer}</style></head><body>""",
    "<h1>能否只改缺口提示，保持模型听到和看到的内容不变？</h1><p>第八阶段 · CREMA-D · 历史冻结模型诊断</p>",
    "<div class='result'><p><strong>第三阶段 A 模型没有单独的位置提示输入。</strong> 缺口位置由三个全零音频槽和五个有声槽所在的列共同体现。声音特征、放置位置、填充值和视频全部固定时，分类头的输入已被完全确定。九个模型的显式提示干预均记为不可定义，翻转率、概率变化、正误转换、Macro-F1 差异及配对区间均记为不适用。</p></div>",
    "<p>第七阶段④共享片段头提供了可执行的元数据负对照。固定每个真实缺口的五段音频输入、顺序及视频分数，仅改写测试记录上的起点元数据，全部前向输出逐位一致。权重核查则显示，③按可见位置取条件均值，与④的原始比值在全部 144 个单元内数值一致。</p>",
    "<h2>一、缺口在前向路径中的用途</h2><p>根目录的 STATUS.md 和 protocol_lock.json 标识原项目；根协议是上游 MECO 协议。CREMA-D 的样本集合、训练种子、特征来源和冻结模型由第三、四、七阶段的协议、来源哈希、交付缓存及结果记录交叉确认。分析使用历史官方 MP3 的严格局部 WavLM 特征，每段 769 维，视频 1,536 维。</p>",
    "<p>每条录音有八段，真实缺口是连续三段，起点编号 0–5。第三阶段构造程序先选出五个可见段并保留原编号；训练打包函数将标准化后的五段写入原槽，其余槽填零。音频部分共有 8×769＝6,152 列，加上视频正好占满第一层的 7,688 列。前向钩子逐批核对了实际输入只有一个张量、每一列的 float32 位模式、五个可见槽的排列、三个正零槽及视频后缀。在全部 54 个模型×真实起点面板上，只有对应的三个缺失槽是全零向量。</p>",
    "<p>第四阶段输出端校正有单独使用起点的逻辑。本轮跳过该步骤，只从同一历史存档的原始 A 字段核对分数。第三阶段模型确实有机会利用零槽布局或位置相关的音频内容；当前结构无法固定该布局又单独改变一条告知分类头的位置提示。</p>"]
    page.append("<details><summary>沿历史代码查看函数、行号与张量用途</summary>"+table(["文件与行","函数","用途与形状"],
        [[r.file+" · "+str(r.line),r.function,r.meaning] for r in trace.itertuples()])+"</details>")
    page.append("<h2>二、逐条复现与元数据负对照</h2>")
    page.append(f"<p>在 1,456 条录音的六个真实缺口上，九个 A 模型共复现 {replay.n_historical_matches.sum():,} 个原始类别预测，均与第三阶段历史硬标签预测一致。与第四阶段保存的未校正 logits 及六类概率相比，最大绝对误差均为零。按起点独立评分并等权平均，A 组六起点 Macro-F1 为 {fs.A_six_MacroF1.mean()*100:.2f}%。</p>")
    page.append("<p>负对照预先指定第七阶段④的九个冻结头。每条录音在每个真实缺口上逐一替换为其余五个合法元数据值，再恢复真实值。每次检查相同的音频和视频张量、元素位模式与顺序，再调用历史 fused 函数真实前向；音频头只接收五段特征。九组共 393,120 次替换，另有 78,624 次恢复。预测存档中的两个起点轴分别为真实起点和填写的起点，可据此还原每一次对照。</p>")
    page.append(table(["比较对象","预测翻转率","六类概率变化","对→错 / 错→对","Δ Macro-F1"],
        [["第三阶段 A，显式提示干预","不适用","不适用","不适用","不适用"],
         ["第七阶段④，改元数据","0% [0, 0]","各类逐值为 0","0% / 0%，区间均 [0, 0]","0.00 点 [0, 0]"]]))
    page.append("<p>每条录音先对 6×5 次替换等权平均，再按 18 位测试说话人作 10,000 次配对重采样。每次保留同一说话人的全部录音、掩码和模型；九个模型等权。对→错与错→对的分母是全部配对。六类各自的平均概率差、各类概率变化绝对值的均值和总变差距离均为零。由于逐条预测完全相同，每次重采样前后的混淆矩阵也相同，Macro-F1 差值恒为零。这些退化区间只描述该确定性对照。在十八个预测文件写入哈希后，最终评价程序才读取测试真值。</p>")
    by=fs.merge(replay,on=["mask","training"],validate="one_to_one").merge(control,on=["mask","training"],validate="one_to_one")
    page.append(table(["掩码种子","训练种子","A 历史类别匹配","A 原始 F1 (%)","④ 原始 F1 (%)","④ 元数据替换","④ 翻转次数"],
         [[r.mask,r.training,f"{r.n_historical_matches:,} / 8,736",f"{r.A_six_MacroF1*100:.2f}",f"{r.control_six_MacroF1*100:.2f}",f"{r.changed_metadata:,}",int(r.changed_metadata*r.flip)] for r in by.itertuples()]))
    page.append("<h2>三、③的条件均值与④逐项核对</h2><p>每个训练掩码种子使用同一组 4,485 条训练录音、22,425 个可见段。记 n<sub>ym</sub> 为类别 y 在起点 m 的录音数，n<sub>y</sub> 为该类总数。对位置 j，记 V<sub>j</sub> 为能留下 j 的起点集合，v<sub>yj</sub>＝Σ<sub>m∈Vⱼ</sub> n<sub>ym</sub>。在 j 可见的录音中，起点 m 的实际频率为 n<sub>ym</sub>/v<sub>yj</sub>。用该频率对③加权得到</p>"
        "<p><strong>Σ<sub>m∈Vⱼ</sub> (n<sub>ym</sub>/v<sub>yj</sub>) · (n<sub>y</sub>/(6n<sub>ym</sub>)) ＝ (|V<sub>j</sub>|/6)/(v<sub>yj</sub>/n<sub>y</sub>) ＝ ④。</strong></p>"
        "<p>这里同类每个起点都有训练支持。八个位置的参考可见概率为 (5,4,3,3,3,3,4,5)/6。各单元的实际六起点频数、原始比值、训练权重表条件均值、最终归一化与数值精度影响均已逐项保存。</p>")
    ex=allw.iloc[0]
    page.append(f"<p>例如种子 {ex['mask']}、ANG 类、位置 0，共 {ex.class_n} 条该类录音，{ex.n_visible} 条保留位置 0。来自起点 0–5 的可见录音数依次为 {', '.join(str(ex[f'n_visible_from_start{i}']) for i in range(6))}。按这些实际频数求得③均值 {ex.raw_cond_mean_3:.6f}，④ 为 {ex.raw_4:.6f}。</p>")
    page.append(f"<p>在三个种子 × 六类 × 八个位置的 144 项比较中，未平滑、未截断原始比值的最大绝对差为 {raw:.3g}；按落盘的实际样本权重逐条取均值，最大差为 {applied:.3g}。历史实现未作平滑或截断，两个步骤的影响均为零；两种权重的三个全局归一化因子均为 1，归一化影响也为零。额外核对训练器转为 float32 后的结果，最大差为 {fp32:.3g}，属于数值舍入。</p>")
    page.append(table(["掩码种子","权重单位","观测权重范围","片段 ESS / 22,425","录音 ESS / 4,485"],[
        [r.mask,{"record":"③ 整条录音","segment":"④ 可见片段"}[r.weight_type],f"{r.weight_min:.3f}–{r.weight_max:.3f}",f"{r.ess_segments:,.2f}",f"{r.ess_recordings:,.2f}"] for r in ess.itertuples()]))
    page.append("<p>有效样本量按 (Σw)²/Σw² 重算。录音层面的计算先将一条录音的五个权重相加。④ 保留了同类同位置下③的平均权重，同时减少权重离散程度；这项恒等式不能推出两种损失、梯度或训练后分类结果相同。ESS 用于描述权重集中程度，独立说话人数不随之增加。</p>")
    page.append("<h2>四、历史降幅的解释边界</h2><p>首轮常规融合的保持至反转 Macro-F1 降幅见下表。改变真实缺口会同时改变送入模型的声音及缺失布局。第三阶段的九个冻结 A 模型使用永久缺失训练输入，训练协议也与首轮不同。</p>")
    page.append(table(["首轮同一比较","保持减反转（百分点）","历史说话人配对 95% 区间"],[[r["source"],f'{100*r["delta"]:.2f}',f'[{100*r["lo"]:.2f}, {100*r["hi"]:.2f}]'] for r in history]))
    page.append("<p><strong>本轮无法估计历史 12.02 点中有多少由掩码捷径造成。</strong> 第三阶段模型缺少独立提示入口；第七阶段负对照确认了这一路径上的元数据改写不影响输出。两者均未排除第三阶段分类头利用零槽布局。即便其他模型存在独立提示并观察到翻转，该结果也只适用于对应冻结模型接受该人工干预时的行为。</p>")
    runs=[read("run_"+k+".json") for k in ["lock","replay","control","weights","evaluate"]]
    page.append("<h2>复核材料与运行记录</h2><p>使用项目既有 mer 环境和 RTX 4060 Ti，全部权重保持冻结。分步命令见 run_*.json。以下耗时为各工作进程内部计时，峰值显存为 PyTorch 分配器统计。</p>")
    page.append(table(["步骤","秒","峰值分配 / 预留（MiB）"],[[k,f"{r['seconds']:.2f}",("不适用" if r["gpu"] is None else f"{r['allocated_peak_MiB']:.2f} / {r['reserved_peak_MiB']:.2f}")] for k,r in zip(["协议与输入核验","A 组复现","元数据负对照","历史权重核验","最终评分"],runs)]))
    page.append("<p>主脚本 audit.py；锁定协议 protocol.json；来源及行号 source_trace.csv；输入哈希 inputs_sha256.csv；前向输入检查 A_forward_input_checks.csv；逐条输出 predictions/；九组汇总 model_results.csv；录音内汇总 control_per_recording.csv.gz；分模型及总体区间 control_speaker_intervals.csv；完整权重核查见《第八阶段_逐类别位置权重核查.csv》和 weight_ess.csv。所有测试行按历史整数 idx 对齐，类别顺序为 ANG、DIS、FEA、HAP、NEU、SAD。</p></body></html>")
    with (OUT/REPORT).open("x",encoding="utf8") as f:f.write("\n".join(page))
    with (OUT/"result_sha256.json").open("x",encoding="utf8") as f:
        json.dump({p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="result_sha256.json"},f,indent=2,ensure_ascii=False)
    print("Report generated. Raw, stored, float32 maximum conditional differences:",raw,applied,fp32)

if __name__=="__main__":
    make()
