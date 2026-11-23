"""Build the public aggregate from the original evaluation outputs. Requires NumPy."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS = (20260929, 20260930, 20261001)
METHODS = ("M0", "B0")
CLASSES = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
STAGE2 = Path("stage2_train_access")
EMOTIONTALK = Path("emotiontalk_external_replication/results/speaker_confusions.csv")


def stage2_counts(path):
    # Each historical array already has axes cluster, seed, draw, true, predicted.
    with np.load(path, allow_pickle=False) as data:
        return {
            condition: {m: data[f"{m}_{condition}"].tolist() for m in METHODS}
            for condition in ("reverse", "keep")
        }


def emotiontalk_counts(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["method"] in METHODS]
    # Historical bootstrap draws positions in the sorted unique speaker array.
    speakers = sorted({row["speaker"] for row in rows}, key=int)
    shape = (len(speakers), len(SEEDS), 8, len(CLASSES), len(CLASSES))
    arrays = {m: np.full(shape, -1, dtype=int) for m in METHODS}
    for row in rows:
        draw = int(row["draw"])
        if draw not in range(8):
            raise ValueError(f"Unexpected mask draw {draw}")
        target = arrays[row["method"]][
            speakers.index(row["speaker"]), SEEDS.index(int(row["seed"])), draw
        ]
        values = np.asarray(json.loads(row["cm_true_by_pred"]))
        if (target != -1).any() or values.shape != (6, 6) or values.dtype.kind not in "ui" or (values < 0).any():
            raise ValueError("Duplicate or invalid per-speaker confusion matrix")
        target[:] = values
    if any((counts < 0).any() for counts in arrays.values()):
        raise ValueError("Missing per-speaker confusion matrix")
    return {"reverse": {m: counts.tolist() for m, counts in arrays.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original experiment root")
    parser.add_argument("--output", type=Path, required=True, help="New .json.gz file")
    args = parser.parse_args()
    paths = {
        "CREMA-D": STAGE2 / "analysis/actor_confusions.npz",
        "RAVDESS": STAGE2 / "ravdess_locked/analysis/actor_confusions.npz",
        "EmotionTalk": EMOTIONTALK,
    }
    release = {
        "classes": CLASSES, "seeds": SEEDS,
        "matrix_axes": ["cluster", "training_seed", "mask_draw", "true_class", "predicted_class"],
        "sources": {}, "counts": {},
    }
    for corpus, relative in paths.items():
        path = args.source / relative
        release["sources"][corpus] = {
            "path": relative.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        }
        release["counts"][corpus] = emotiontalk_counts(path) if corpus == "EmotionTalk" else stage2_counts(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        zipped.write(json.dumps(release, separators=(",", ":")).encode("utf-8"))


if __name__ == "__main__":
    main()
