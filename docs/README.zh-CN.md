# 合成缺失机制偏移下，完整训练录音的可访问性对视听情绪识别鲁棒性的影响

本项目用 CREMA-D、RAVDESS 和 EmotionTalk 检验训练时能否重新访问完整音频对情绪识别的影响。下载后可以直接从测试说话人的混淆计数复算主表。历史训练代码、配置和报告可在[实验索引](EXPERIMENTS.md)中按研究问题查找。

## 从干净检出开始

使用有权访问此仓库的账号克隆。下面的命令在仓库根目录运行，已在 Python 3.10 验证。

```sh
git clone https://github.com/zxmnjtech/mer-audio-missingness.git
cd mer-audio-missingness
python scripts/verify_archive.py
python scripts/reproduce_main.py
```

第一条 Python 命令按 SHA-256 逐项验证 408 份文件及清单本身。第二条直接用聚合计数重新计算每个种子的 Macro-F1 配对差和等权平均，只需 Python 标准库。输出中 `ci_source=historical_table` 表示该行显示的是历史区间。

要在 CPU 上重算区间，在 Python 3.10 或 3.11 环境中执行：

```sh
python -m pip install -r requirements-repro.txt
python scripts/reproduce_main.py --bootstrap --output reproduced/main.csv
```

该命令使用同一批按说话人配对的 10,000 次重采样，输出 5 行 `ci_source=recomputed` 的结果，含 15 个逐种子差值。可以与[随库提供的参考 CSV](../results/main_comparison.csv)对照。差值的单位是 Macro-F1 百分点，方向为逐录音、逐轮匹配删除段数的完整训练原音访问组（M0）减永久缺失组（B0）。

| 语料 | 关联反转，均值 [95% 区间] | 关联保持，均值 [95% 区间] |
| --- | ---: | ---: |
| CREMA-D | +14.96 [13.48, 16.62] | −5.67 [−6.86, −4.57] |
| RAVDESS | +19.27 [14.67, 23.31] | −5.22 [−7.87, −2.68] |
| EmotionTalk | +12.37 [10.19, 13.52] | 该次复核仅评价反转 |

## 类内起点频数固定时，逐轮重分配是否仍然有用

后续四组实验固定每类在六个缺口起点上的录音数，只改变同一类中的哪一条录音在下一轮获得哪个缺口。每条录音训练和测试时均提供五段。六起点面板上，重分配在类别相关计数下获得的收益比在均衡计数下高 4.89 个 Macro-F1 百分点（CREMA-D，配对 95% 区间 4.08 至 5.72）和 6.25 个百分点（RAVDESS，4.33 至 8.89）。反转时，类别相关计数组内重分配的收益分别为 9.50、14.72 个百分点；保持时，两库的组内差值分别为 +0.10、−1.45，区间均跨零。

从仓库根目录运行 `python results/gap_factorial/score.py` 可以在 CPU 上复算四组实验的主表、区间和逐种子结果。[训练与评分说明](../results/gap_factorial/README.md) · [论文、补充材料及对应的复现入口](../paper/README.md)

## 重新计算、重放推理与重新训练

新增的[三库训练覆盖分析](../results/training_coverage/README.md)逐录音列出八个音频位置的可见次数，并区分历史训练记录、按规则重放的掩码和验证集选中检查点的轮数。仅用仓库中的匿名输入即可复算全部表格与图。

- **复算论文主表**使用随库提供的[聚合计数](../results/reproducibility/README.md)，不需要 GPU、原始录音或本地模型。
- **重放逐录音预测**需要恢复对应划分、冻结的分类头和预处理参数、具有权限的局部特征以及锁定的测试掩码。
- **重新训练**还需要按语料使用条件准备音视频、冻结编码器和视觉缓存。涉及历史绝对路径的入口、实际命令和依赖写在[复现指南](REPRODUCING.md)。原始实验及其内部路径保持在 [experiments/](../experiments/)，首次归档保存于 [archive/](../archive/)。

所有缺口均按合成规则生成；同样的删除量仍可能留下不同声音。区间描述既有模型和测试掩码条件下的测试说话人抽样不确定性。
