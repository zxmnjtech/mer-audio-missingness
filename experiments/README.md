# Access to Complete Training Audio Shapes Robustness to Synthetic Missingness Shifts in Audiovisual Emotion Recognition

**合成缺失机制偏移下，完整训练录音的可访问性对视听情绪识别鲁棒性的影响**

这个仓库归档了 CREMA-D、RAVDESS 和 EmotionTalk 上的实验源码、协议、统计表和中文报告。研究比较两种训练条件。当音频出现连续缺口时，一种训练流程可以在下一轮访问完整原音并重新施加遮挡，另一种始终只能访问最初保留的声音。两组可以在同一轮删除相同数量的片段，但在多轮训练后接触不同的声音。

## 主要结果

下表比较可重新遮挡的完整访问组减去永久缺失组。训练时每条录音、每个对应轮次的删除段数一致。数值为 Macro-F1 百分点，方括号为按测试说话人聚类的配对 95% 区间，条件于已有模型和测试掩码。三个训练种子分别计算后等权平均。

| 语料 | 类别与缺口位置的关联反转 | 关联保持 |
| --- | ---: | ---: |
| CREMA-D | +14.96 [13.48, 16.62] | −5.67 |
| RAVDESS | +19.27 [14.67, 23.31] | −5.22 |
| EmotionTalk | +12.37 [10.19, 13.52] | 此次只评估反转 |

三库分别训练模型，划分按说话人隔离。EmotionTalk 同时按对话隔离，测试含 6 位说话人和 2 个说话人连通分量，该语料先前已用于其他视听实验。三库的缺失由实验者构造。删除段数相同仍允许两组听到不同内容，因此不能从这些差值推断掩码捷径的因果贡献或真实设备丢帧的影响。[两库逐种子对照](paper_audit/训练原音访问与等删除量对照.csv) · [EmotionTalk 逐种子结果](emotiontalk_external_replication/results/by_seed.csv) · [EmotionTalk 报告](emotiontalk_external_replication/EmotionTalk外部复核报告.md)

## 实验和报告

| 实验 | 目录与入口 | 回答的问题 |
| --- | --- | --- |
| 第一阶段 | [缺失机制偏移](cremad_missing_shift_20261121_r1) | CREMA-D 的正式音频结果在 `official_mp3`。历史目录另保留了初步音源审计和复核过程。 |
| 第二阶段 | [训练原音访问限制](stage2_train_access) | 完整、部分或零访问下的增强、等删除量对照与独立视频。RAVDESS 的结果在 `ravdess_locked`。 |
| 第三阶段 | [固定缺口分配](stage3_fixed_mask_assignment) | 在逐录音删除量相同、全局位置频数相同的情况下，比较类别相关和类别无关的固定分配。 |
| 第四阶段 | [固定先验校正](stage4_mask_prior_correction) | 仅用训练类别和缺口起点计数校正已冻结模型的输出。 |
| 第五阶段 | [完整复核及证据汇总](stage5_scope_validation/20261121_185512) | 更换融合头，并检验能量驱动的合成缺失机制。另保留初轮记录。 |
| 第六阶段 | [目标机制适应](stage6_target_mechanism_adaptation) | 用无标签目标视频估计缺失机制。RAVDESS 的继续判据记录在 `rav_gate.json`。 |
| 第七阶段 | [可见片段加权](stage7_segment_visibility_weighting) | 对比整句训练、片段弱监督和两种权重，使用预先指定的九组配对。 |
| 第八阶段 | [位置提示与权重核查](stage8_mask_cue_audit) | 检查缺口能否作为独立输入干预，复核条件权重和有效样本量。 |
| 外部语料 | [EmotionTalk](emotiontalk_external_replication) | 在互斥说话人、对话和录制组上复核人工反转条件。 |
| 语音结构 | [相邻片段顺序](cremad_adjacent_segment_order) · [相对声能头](cremad_visible_energy_audio_head) · [验证集强度检查](cremad_visible_energy_gain_dev) | 检验相邻顺序和声能分支的额外收益。最后一项仅使用验证资源。 |

## 数据与重放条件

历史运行采用 Python 3.10、NumPy、pandas、scikit-learn、PyTorch、Transformers 和 RTX 4060 Ti 16 GB。精确版本、GPU 驱动及原始命令见[第二阶段环境记录](stage2_train_access/environment.json)及各阶段 `commands.jsonl`、`driver_commands.jsonl` 或入口脚本。分段按八个等长片段处理，连续删除三个，共六个合法起点。WavLM 对局部片段分别编码，提供可见五段的语音信息。完整视频使用冻结的视觉特征。

核对论文数值可直接阅读随仓库保存的逐种子表、配对区间及各阶段报告。重新训练或逐条核对预测时需按数据提供方的条件取得相应语料、预训练模型及同版本的本地特征资源，并配置脚本中的历史绝对路径。CREMA-D 主协议使用官方 MP3。逐录音数据、预测、特征缓存、训练权重和旧项目的参与者清单不在本仓库。部分验证脚本依据原机器的文件哈希、冻结模型或独立特征准备项目运行；离开原环境时，须先补齐这些输入。重放请使用新的输出位置，以保留历史文件。

源文件保留原有相对层级和内容。根目录 `protocol_lock.json` 是早期代码读取的上游训练预算摘录，`STATUS.md` 说明原根文件及其 SHA-256。各阶段目录中的协议、结果和已有哈希按原文件保存。`ARCHIVE_SHA256.txt` 记录本归档收录文件的字节级摘要，核对时应从仓库根目录运行 `sha256sum -c ARCHIVE_SHA256.txt`。
