# Reproducing the class-related redrawn arm

**To reproduce the published scores**, extract the package, open a terminal in its top-level directory and run `python score.py` with Python and NumPy. This scores all four arms using anonymous counts and checks the published intervals. It runs on CPU without the corpus recordings, feature archives or model checkpoints.

**To repeat training and inference**, the scripts below require the authorized project archives described here. They fit the class-related redrawn arm (RC) for three gap allocations and three training seeds on each of CREMA-D and RAVDESS. The original study reused the historical class-related fixed (FC), balanced fixed (FB) and balanced redrawn (RB) arms. Each model received complete video and the available independently encoded acoustic segments.

## Code and inputs

The directory `reviewer_gap_factorial_20261130/` contains the original RC experiment driver, input audit, fit and blind prediction program, four-arm analysis, independent primary check, design and protocol lock. The lock records the five design and implementation hashes frozen before fitting. `reviewer_gap_persistence_20261124/` contains both historical helpers used by this workflow. `train_bridge.py` supplies visibility, class-count, standardization and file-access checks. `evaluate_bridge.py` supplies the historical scoring functions. The packaged Python sources are byte-identical to the archived versions. The checksums in `SHA256SUMS.txt` cover this training supplement, with paths relative to the **top-level** package directory.

The training run used Windows, Python 3.10.20, PyTorch 2.12.1+cu126, CUDA 12.6, NumPy 1.26.4, pandas 2.3.3, scikit-learn 1.7.2, threadpoolctl and an NVIDIA GeForce RTX 4060 Ti. Run with assertions enabled. The historical file-access checks use Windows system paths.

Supply the authorized project tree as `--project`. The scripts read the following paths relative to that root.

| Directory | Inputs |
|---|---|
| Project root and first CREMA-D study | Project identification and protocol files, official-audio construction records and code. |
| `stage2_train_access/` | Archived construction records and eight strictly local audio segments represented by frozen features per training utterance for redraw, including the RAVDESS archive under `ravdess_locked/`. |
| `stage3_fixed_mask_assignment/` | Speaker partitions, permanent-gap inputs, fixed checkpoints, paired transforms, frozen predictions, masks and comparison results. |
| `stage4_mask_prior_correction/` | Five-visible-segment test views and corresponding video, integrity receipts, masks and the separate final scoring key. |
| `reviewer_gap_persistence_20261124/` | Prior RB schedules, fits, prediction receipts, analysis and protocol files, and both helper scripts at their historical relative paths. |

`required_archive_files.tsv` gives the project-relative path, byte count and SHA-256 for each of the 302 files in the historical pre-fit audit and the two previously generated bootstrap input files used in analysis. The table contains file fingerprints. An exact replay requires these derived archives as well as the two code directories. The original media are distributed under the terms of the corpus providers. Contact the corresponding author about access to the derived archives. If either bridge helper is absent from an authorized copy, use its packaged counterpart at the relative path shown above. The input audit verifies the version against historical locks.

## Replay on Windows

Start PowerShell in this package's top-level directory and activate the CUDA Python environment. Set `MER_PROJECT` to the root of the authorized archive. The output directory must be fresh. Explicit `--project` arguments override the historical drive-letter default in the source.

~~~powershell
$project = (Resolve-Path -LiteralPath $env:MER_PROJECT -ErrorAction Stop).Path
$src = (Resolve-Path '.\training\reviewer_gap_factorial_20261130').Path
$out = (New-Item -ItemType Directory -ErrorAction Stop -Path (Join-Path $PWD ('rc_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')))).FullName
foreach ($step in @('lock', 'smoke', 'matrix', 'score')) {
    python -B "$src\run_factorial.py" $step --project "$project" --out "$out"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed at $step. See $out\commands.jsonl." }
}
python -B "$src\verify_primary.py" --project "$project" --out "$out" --save "$out\independent_primary_check.json"
~~~

The lock step audits the inputs and records the new run's hashes. The smoke step fits one CREMA-D RC head and verifies first-pass visibility, class-by-start counts, seed alignment and frozen FC predictions. From epoch two, RC takes the same within-emotion donor permutation as RB and applies it to FC's original starts. Every recording supplies five of eight segments per pass. Blind inference uses the six preconstructed views. The driver requires frozen predictions for all 18 RC models before scoring against the evaluation labels. The final independent check recomputes the six-start interaction and the 10,000 speaker resamples. Results are written under each corpus in the fresh output directory.
