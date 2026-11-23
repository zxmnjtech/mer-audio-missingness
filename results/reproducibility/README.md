# Recomputing the matched-deletion comparison

The release includes pooled counts for each test speaker. They are sufficient to reconstruct Macro-F1 for the original test panels and to repeat paired speaker-cluster resampling. Run either command from the repository root.

```shell
python scripts/reproduce_main.py
python scripts/reproduce_main.py --bootstrap --output reproduced/main.csv
```

The first command uses the Python standard library. It recomputes the fifteen seed differences and five means, and displays the archived confidence limits with `ci_source=historical_table`. The second also recomputes all five intervals using NumPy and marks them `recomputed`. Both commands check the corresponding historical results with an absolute tolerance of 1e-10 on the 0–1 scale. Output values are Macro-F1 percentage points.

## Inputs and scope

[speaker_confusions.json.gz](speaker_confusions.json.gz) contains the integer counts for the full-access, deletion-matched arm (M0) and the permanently missing training arm (B0). Each matrix has true classes in rows and predicted classes in columns. The file records the label order and training seeds. Within each method and condition its axes are speaker cluster, training seed, mask draw, true class and predicted class. Speaker positions are consistent within each corpus and retain the historical bootstrap ordering. The published arrays omit original speaker IDs and recording IDs. Each observation unit for resampling is a speaker.

| Corpus | Test speakers | Test recordings | Conditions | Historical aggregate used for export |
| --- | ---: | ---: | --- | --- |
| CREMA-D | 18 | 1,456 | reverse, keep | `stage2_train_access/analysis/actor_confusions.npz` |
| RAVDESS | 8 | 352 | reverse, keep | `stage2_train_access/ravdess_locked/analysis/actor_confusions.npz` |
| EmotionTalk | 6 | 3,543 | reverse | `emotiontalk_external_replication/results/speaker_confusions.csv` |

The `sources` field records the paths and SHA-256 hashes of these three original aggregate files. To regenerate the shared data from a separately available original project, run the following command with a new output filename.

The SHA-256 of the bundled gzip is `25b164a179dd50c9b8229569a17fb890400e8f921658e964e295f13890d658b1`.

```shell
python scripts/export_speaker_counts.py --source /path/to/original/project --output rebuilt/speaker_confusions.json.gz
```

## Scoring

For each training seed and mask draw, sum the chosen speaker matrices. Compute F1 for each of the six classes and average them with equal weight, assigning zero to a class with a zero denominator. For each arm, average the eight draw scores within each training seed. Subtract B0 from M0 within each seed, then average the three seed differences.

For the 95% percentile interval, use NumPy PCG64 with seed 424242. Draw the original number of speakers with replacement, repeat 10,000 times, and apply the same speaker multiplicities to both arms and all mask draws and training seeds in each replicate. Take the 2.5th and 97.5th percentiles of the paired differences. These intervals describe test-speaker sampling for the fixed trained models and test masks. For EmotionTalk, conversation partners may remain correlated across speakers.

The script verifies the point estimates and bounds against the two historical Stage 2 `analysis/paired.csv` tables and the EmotionTalk `results/by_seed.csv` and `results/summary.csv`. These checks reproduce scoring from aggregate counts. Independent verification of model inference and training requires the original data and models described in the main project guide.
