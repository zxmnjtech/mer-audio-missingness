# Reproducing the training-access experiment

Start with the [repository guide](../README.md) for the commands that work directly from a clone. This page documents the evidence behind the main comparison and the additional inputs required to replay predictions or refit models.

## Interpreting the main comparison

The training arms share the same recordings, speaker split and complete video within each corpus. In **B0**, the initial audio gap is permanent. Validation can select an additional masking budget, including zero. In **M0**, the trainer has access to the original audio and can redraw the gap while matching the B0 deletion count for each recording in each corresponding training epoch. **B100** redraws a three-segment gap. **E** is an independently trained video classifier. At zero additional budget, the historical evaluation reuses B100 for M0. Read the two arms as a paired comparison. Matching deletion counts still allows the models to hear different sounds over training. [CREMA-D protocol](../experiments/stage2_train_access/protocol.json) · [EmotionTalk protocol and analysis lock](../experiments/emotiontalk_external_replication/analysis_lock.json)

The training seeds are `20260929`, `20260930` and `20261001`. Each test condition has the same eight draws for all methods. Calculate six-class Macro-F1 separately per draw, average the draws for each model, then average the three paired seed differences. Multiply by 100 to report percentage points. The separate balanced panel scores each of the six gap starts and averages the six scores equally. EmotionTalk evaluated reversal only. Speaker-cluster intervals resample test speakers with replacement and use the same multiplicities for both arms, keeping every recording and mask draw of each sampled speaker together. The historical percentile intervals use 10,000 replicates, seed `424242`, and condition on existing fitted models and masks. [CREMA-D scoring](../experiments/stage2_train_access/summarize.py) · [RAVDESS scoring](../experiments/stage2_train_access/summarize_both.py) · [EmotionTalk scoring](../experiments/emotiontalk_external_replication/score.py)

## Evidence available in the repository

| Corpus | Data to inspect | Historical interval table |
| --- | --- | --- |
| CREMA-D | [One score per method, condition and training seed](../experiments/stage2_train_access/analysis/seed_scores.csv) | [Paired contrasts](../experiments/stage2_train_access/analysis/paired.csv) |
| RAVDESS | [One score per method, condition and training seed](../experiments/stage2_train_access/ravdess_locked/analysis/seed_scores.csv) | [Paired contrasts](../experiments/stage2_train_access/ravdess_locked/analysis/paired.csv) |
| EmotionTalk | [Scores for every reversal draw](../experiments/emotiontalk_external_replication/results/scores_by_draw.csv) and [seed summaries](../experiments/emotiontalk_external_replication/results/by_seed.csv) | [Paired contrasts and absolute scores](../experiments/emotiontalk_external_replication/results/summary.csv) |

For example, select `condition=reverse`, pair the `M0` and `B0` rows by seed, subtract their Macro-F1 values and average. The expected M0–B0 reversal differences are **+14.96** points on CREMA-D, **+19.27** on RAVDESS and **+12.37** on EmotionTalk. Individual speakers can have different numbers of recordings. Their confusion counts must be combined before computing Macro-F1 for a bootstrap replicate. Averaging individual speaker F1 scores would estimate a different quantity.

## Inputs for frozen-model replay or refitting

| Corpus | Source material | Additional historical inputs |
| --- | --- | --- |
| CREMA-D | Official `AudioMP3` sound and the accompanying video. The preparation script also reads `AudioWAV` for the initial alignment audit. [Corpus release](https://github.com/CheyneyComputerScience/CREMA-D) | Paired visual caches, clip manifests with split and source paths, LFS pointer text plus the resolved MP3 payloads, eight-bin audio features and the Stage 1 per-seed checkpoints, scalers, predictions and mask banks. The main set retains 1,456 test recordings and keeps the 33 unpaired recordings outside the analysis. [Official-audio preparation](../experiments/cremad_missing_shift_20261121_r1/official_audio.py) · [Construction and hash checks](../experiments/stage2_train_access/build.py) |
| RAVDESS | Published speech-only audio tracks and matching videos. Use the six shared emotions and exclude song, calm and surprise. [Corpus release](https://zenodo.org/records/1188976) | Visual feature files organized in the historical `ravdess_temporal_v1` and `ravdess_test_v1` splits, including their signatures and speaker IDs. The construction script verifies recording IDs and audio/video pairing. [RAVDESS construction and driver](../experiments/stage2_train_access/ravdess.py) |
| EmotionTalk | `Audio.tar` supplies sound and `Multimodal.tar` supplies multimodal annotations and video. [Dataset providers](https://github.com/NKU-HLT/EmotionTalk) | Prior speaker-component and split records, per-split media indexes with tar offsets, visual features and prior-use audit records. The construction code checks disjoint speakers, dialogues and recording groups. Speakers 02 and 13 are both in test. [Historical input paths](../experiments/emotiontalk_external_replication/design.py) · [Manifest and feature construction](../experiments/emotiontalk_external_replication/construct.py) |

The trusted constructor splits each utterance into eight disjoint segments and trims the remainder. WavLM processes each segment independently. Mean pooling and segment log RMS give 769 audio features per segment. A gap removes three consecutive segments, with six possible starts indexed from zero. The historical 1,536-dimensional video representation comes from a separate CLIP feature pipeline. The corpus releases supply the media, while replay of the historical numbers also depends on the exact CLIP caches and splits above. For frozen inference, restore the selected heads, scalers, visible evaluation inputs and locked mask banks for the relevant seed. Refit runs additionally need the appropriate training and validation deliveries. [Local audio encoder and visual-cache checks](../experiments/cremad_missing_shift_20261121_r1/prepare.py) · [Pinned WavLM weights](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b)

## Historical training and evaluation

The Stage 2 run recorded Python 3.10.20, NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2, PyTorch 2.12.1+cu126, Transformers 5.15.0 and an RTX 4060 Ti with 16 GB. The audio decoder path targets FFmpeg 7.1 in the Windows `imageio_ffmpeg` package. EmotionTalk also uses SoundFile and SciPy polyphase resampling within each segment. These are the historical feature and model dependencies. The quick result-check commands in the README specify their own smaller requirements. [Run environment](../experiments/stage2_train_access/environment.json) · [EmotionTalk audio handling](../experiments/emotiontalk_external_replication/construct.py)

The following is the **historical command sequence** for restored inputs. Use a fresh run directory with the original relative layout. Drivers create result directories, write protocol files, and in some cases treat existing receipts as evidence of completed work. Keep the archived analysis and receipts available as a reference outside the fresh output tree. Historical absolute paths such as `E:/dataset/av_phase1_features`, the FFmpeg executable and the WavLM cache must resolve on the replay machine. Some recorded hashes cover absolute-path metadata, original source files or the original root protocol. The archived project protocol at `experiments/protocol_lock.json` is a budget excerpt with the upstream digest. If a check fails, trace the mismatched input against its recorded hash. A run using newly generated features, a changed split or modified code should record its own inputs and outputs.

In the fresh run tree, change into `experiments/stage2_train_access/` after restoring the Stage 1 assets. The first five lines below reproduce the CREMA-D sequence. The final three form the RAVDESS sequence.

```text
python -B build.py
python -B train.py 20260929 0 shared
python -B run.py endpoints
python -B run.py remaining
python -B summarize.py
python -B ravdess.py lock
python -B ravdess.py construct
python -B ravdess.py run
```

For EmotionTalk on Windows, copy the scripts and `run.ps1` from `experiments/emotiontalk_external_replication/` to a fresh sibling run directory. Restore the dependencies listed in `design.py` and invoke the driver from that directory.

```powershell
./run.ps1 -PythonExe 'D:\Anaconda\envs\mer\python.exe'
```

The EmotionTalk driver builds the split manifest, extracts local features, delivers access-restricted packs, trains models, freezes predictions and then scores them. Historical model training and inference require resources outside the Git repository. Check the historical exit codes and input digests when comparing results. Keep complete construction caches separate from restricted training inputs and fit preprocessing only on permitted training data. [Stage 2 commands](../experiments/stage2_train_access/commands.jsonl) · [EmotionTalk driver](../experiments/emotiontalk_external_replication/run.ps1) · [Independent result audit](../experiments/emotiontalk_external_replication/verify_results.py)
