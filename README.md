# Training audiovisual emotion recognizers with fixed or resampled audio gaps under synthetic missingness shifts

[中文复现说明](docs/README.zh-CN.md)

**中文导读** · 本仓库研究同一条训练录音的缺口永久保留与允许重新遮挡时，视听情绪识别性能如何随测试缺失机制变化。按下面三条 Python 命令，可在 CPU 上核验历史文件、复算三个语料的主结果，并重算按说话人配对的 95% 区间。[实验索引](docs/EXPERIMENTS.md)按问题列出代码、数据表及中文报告。

We compare two training conditions on the same recordings. One can revisit the original audio and redraw the gap. The other permanently loses the initially removed sound. We match the number of deleted segments for each recording and training epoch. Each corpus has its own speaker-independent train, validation and test sets.

## Reproduce the main comparison

Clone with a GitHub account that has access and run these commands from the repository root. The integrity check and point estimates use only the Python standard library. Python 3.10 was used to verify the release.

```shell
git clone https://github.com/zxmnjtech/mer-audio-missingness.git
cd mer-audio-missingness
python scripts/verify_archive.py
python scripts/reproduce_main.py
```

To recompute the intervals, install the analysis dependency into a Python 3.10 or 3.11 environment. This calculation runs on CPU and uses the bundled speaker-level confusion counts.

```shell
python -m pip install -r requirements-repro.txt
python scripts/reproduce_main.py --bootstrap --output reproduced/main.csv
```

The CSV contains a paired difference for each of the three training seeds, their mean and a 95% interval. The default run reads the interval endpoints from the archived tables. The bootstrap run recomputes them using 10,000 paired speaker samples and checks all five intervals against those tables. [Counts and scoring protocol](results/reproducibility/README.md)

## Expected results

Macro-F1 difference in **percentage points**, calculated as full training-audio access with deletion counts matched (M0) minus permanent initial loss (B0). Reversal and preservation describe the synthetic association between emotion class and gap position.

| Corpus | Test speakers / recordings | Association reversed, mean [95% CI] | Association preserved, mean |
| --- | ---: | ---: | ---: |
| CREMA-D | 18 / 1,456 | +14.96 [13.48, 16.62] | −5.67 |
| RAVDESS | 8 / 352 | +19.27 [14.67, 23.31] | −5.22 |
| EmotionTalk | 6 / 3,543 | +12.37 [10.19, 13.52] | Only reversal was evaluated |

The gaps are synthetic. Matching the deletion count still allows the two training conditions to retain different sounds. The intervals are conditional on the fitted models and test masks. EmotionTalk's six test speakers belong to two connected dialogue groups, and the corpus had been used in earlier research.

## Redrawing with class-specific start counts held fixed

A four-policy follow-up on CREMA-D and RAVDESS compared keeping each recording's gap with reassigning its start among recordings of the same emotion each epoch. Each fit retained exactly the same six start counts per emotion across epochs. Both policies saw five of eight segments per recording in each pass. The comparison was repeated with class-related and balanced counts. Nine paired fits per corpus crossed three initial allocations with three training seeds.

| Paired macro-F1 contrast (percentage points) | CREMA-D | RAVDESS |
| --- | ---: | ---: |
| Primary six-start panel: redraw gain with class-related counts minus redraw gain with balanced counts [95% CI] | +4.89 [4.08, 5.72] | +6.25 [4.33, 8.89] |
| Reversal: redrawn minus fixed under class-related counts | +9.50 | +14.72 |
| Preservation: redrawn minus fixed under class-related counts [95% CI] | +0.10 [−0.69, +0.87] | −1.45 [−3.52, +0.34] |

Each six-start score is the mean of six macro-F1 scores, one per start on all test recordings. In the unlinked panel, each emotion receives approximately equal proportions of early and late gaps. On CREMA-D the original three-corpus comparison used four visible segments per training pass and five at test. The follow-up used five in both. Their effects therefore describe different comparisons. Counts of heard positions from the replay describe training exposure; they do not establish which sounds caused a score change.

After installing the NumPy dependency above, run `python results/gap_factorial/score.py` from the repository root to regenerate Table 6 and Supplementary Table S6. [Four-policy package, counts, estimates and training code](results/gap_factorial/) · [Three-corpus estimates, intervals and additional checks](paper/README.md)

## Repository guide

| If you want to… | Start here |
| --- | --- |
| Recompute the main numbers and inspect their inputs | [Scoring script](scripts/reproduce_main.py) · [Reference CSV](results/main_comparison.csv) · [Speaker-level counts and provenance](results/reproducibility/README.md) |
| Count how often each of eight audio positions was available during training | [Three-corpus report, figures and reproduction commands](results/training_coverage/README.md) · [Per-recording counts](results/training_coverage/recording_counts.csv.gz) |
| Find the code, protocols and reports for a particular experiment | [Experiment index / 实验索引](docs/EXPERIMENTS.md) |
| Replay inference or retrain with the original assets | [Data, access restrictions, versions and historical commands](docs/REPRODUCING.md) |
| Inspect the original evidence or download the first snapshot | [Expanded historical files](experiments/) · [Initial ZIP and checksum](archive/README.md) |

The numerical reproduction above starts from aggregate evaluation counts. Replaying the frozen heads or refitting the models additionally requires the licensed media, split manifests, frozen feature caches and other inputs identified in the guide. The study uses eight local audio segments, with three adjacent segments removed and the full video retained.
