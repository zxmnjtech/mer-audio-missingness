"""Resolve the public recording aliases against the author's private training manifests."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from export_training_coverage import metadata_digest


REPO = Path(__file__).resolve().parents[2]
MANIFESTS = {
    "CREMA-D": "cremad_missing_shift_20261121_r1/official_mp3/features/manifest.csv",
    "RAVDESS": "stage2_train_access/ravdess_locked/construction/manifest.csv",
    "EmotionTalk": "emotiontalk_external_replication/construction/manifest.csv",
}


def map_training_rows(project, corpus, evidence):
    member = "data/0/train.npz"
    with np.load(project / evidence["project_subdirectory"] / member, allow_pickle=False) as bank:
        idx = bank["idx"]
    if metadata_digest(idx) != evidence["training_metadata_digest"][member]["idx"]:
        raise ValueError(f"{corpus}: training row order differs from the published input")
    with (project / MANIFESTS[corpus]).open(encoding="utf-8-sig", newline="") as stream:
        clips = {}
        for row in csv.DictReader(stream):
            if row["split"] == "train":
                key = int(row["idx"])
                if key in clips or not row["clip"]:
                    raise ValueError(f"{corpus}: duplicate training key or missing clip")
                clips[key] = row["clip"]
    if (len(idx) != evidence["n"] or set(idx.tolist()) != clips.keys()
            or len(set(clips.values())) != len(idx)):
        raise ValueError(f"{corpus}: training manifest and index do not agree one to one")
    return [(corpus, f"T{row:05d}", int(key), clips[int(key)]) for row, key in enumerate(idx, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path, help="Original private mer_fusion_project")
    parser.add_argument("--output", type=Path, default=REPO / "reproduced/training_coverage/private_mapping.csv",
                        help="New local CSV in reproduced/ or outside this repository")
    args = parser.parse_args()
    target = args.output.resolve()
    if target.is_relative_to(REPO) and not target.is_relative_to(REPO / "reproduced"):
        parser.error("A private map inside this repository must be under reproduced/.")
    if target.exists():
        parser.error("Output already exists. Supply a new filename.")
    evidence_path = REPO / "results/training_coverage/inputs/evidence.json"
    corpora = json.loads(evidence_path.read_text(encoding="utf-8"))["corpora"]
    mappings = {name: map_training_rows(args.project, name, corpora[name]) for name in MANIFESTS}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("corpus", "recording", "original_idx", "clip"))
        for rows in mappings.values():
            writer.writerows(rows)
    print(", ".join(f"{name}: {len(rows)}" for name, rows in mappings.items()))
    print(f"Wrote {sum(map(len, mappings.values()))} local training aliases.")


if __name__ == "__main__":
    main()
