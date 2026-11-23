# Access to Complete Training Audio Shapes Robustness to Synthetic Missingness Shifts in Audiovisual Emotion Recognition

本仓库保存视听情绪识别研究的投稿前快照。下载 [完整研究快照（ZIP）](mer-audio-missingness-5b6e3d9.zip) 并解压，打开其中的 `README.md` 即可按实验阶段浏览源码、协议、中文报告、逐种子汇总和置信区间。

快照包含 409 个文件，来自 Git 提交 `5b6e3d93c16b5282e6eb3dd925d0d9786310fc9d`。ZIP 的 SHA-256 为 `4cf02409ca87a32d4f803cb999e0b59b43925237c81edbf980fd357da95d16e8`。原始视听语料、特征缓存、模型权重及逐条预测保存在本地。

在人工构造的类别与缺口位置关联反转条件下，逐录音、逐轮匹配删除段数后，完整训练原音可重新遮挡相对永久缺失的 Macro-F1 差为 CREMA-D +14.96、RAVDESS +19.27、EmotionTalk +12.37 个百分点。关联保持时，前两库对应差值为 −5.67 和 −5.22 点。EmotionTalk 只复核了反转条件。
