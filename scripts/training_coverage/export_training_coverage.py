"""Export only anonymous training-mask metadata from the original three experiment archives."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


CORPORA = {
    "CREMA-D": ("stage2_train_access", 4485),
    "RAVDESS": ("stage2_train_access/ravdess_locked", 528),
    "EmotionTalk": ("emotiontalk_external_replication", 11342),
}
SEEDS = [20260929, 20260930, 20261001]
TRAIN_DIGEST = {
    "CREMA-D": "868b203e3d754fc9fde5719f1be5617132ceb74ee319d7266765c68e618cec94",
    "RAVDESS": "868b203e3d754fc9fde5719f1be5617132ceb74ee319d7266765c68e618cec94",
    "EmotionTalk": "5a4e86c96590d6dc0573d30ced08a58b75c37c254f72bd68a51eeeb7739eabbd",
}
BITCOUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def check(condition, description):
    if not condition:
        raise ValueError(description)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata_digest(values):
    return {
        "sha256": hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest(),
        "shape": list(values.shape),
        "dtype": values.dtype.str,
    }


def export_corpus(name, project, output):
    relative, n = CORPORA[name]
    root = project / relative
    files = {}
    member_digests = {}

    def record_file(path):
        key = path.relative_to(root).as_posix()
        if key not in files:
            files[key] = sha256(path)
        return files[key]

    def read_json(path):
        record_file(path)
        return json.loads(path.read_text(encoding="utf-8"))

    if name == "CREMA-D":
        lock = read_json(root / "lock.json")
    elif name == "RAVDESS":
        locked = read_json(root / "replication_lock.json")["hashes"]
        lock = {k.replace("\\", "/").split("/")[-1]: v for k, v in locked.items()}
    else:
        lock = read_json(root / "analysis_lock.json")["input_sha256"]
    for filename in ["train.py", "protocol.json"]:
        check(record_file(root / filename) == lock[filename], f"{name}: changed locked {filename}")
    check(lock["train.py"] == TRAIN_DIGEST[name], f"{name}: trainer version was not audited")
    protocol = read_json(root / "protocol.json")
    epochs = protocol["epochs"]
    check(epochs == 24 and protocol["seeds"] == SEEDS, f"{name}: unexpected schedule")

    # Training deliveries contain features as separate ZIP members. Never read, decompress
    # or hash those members. Verify row order and constraints with metadata members only.
    records = {}
    for pct in (0, 100):
        path = root / "data" / str(pct) / "train.npz"
        with np.load(path, allow_pickle=False) as bank:
            idx, starts, access = (bank[k] for k in ("idx", "start", "access"))
        check(idx.shape == starts.shape == access.shape == (n,), f"{name}: training shapes")
        check(idx.dtype.kind in "iu" and len(np.unique(idx)) == n, f"{name}: recording keys")
        check(starts.dtype.kind in "iu" and np.all((starts >= 0) & (starts < 6)), f"{name}: starts")
        check(np.all(access == (pct == 100)), f"{name}: access flags")
        member_digests[path.relative_to(root).as_posix()] = {
            k: metadata_digest(v) for k, v in zip(("idx", "start", "access"), (idx, starts, access))
        }
        records[pct] = idx, starts
    idx, starts = records[0]
    check(all(np.array_equal(x, y) for x, y in zip(records[0], records[100])), f"{name}: alignment")

    frozen = None
    if name == "EmotionTalk":
        split_path = root / "construction" / "split_lock.json"
        check(record_file(split_path) == lock["construction\\split_lock.json"], f"{name}: split lock")
        initial_path = root / "construction" / "train_mask.npz"
        expected = read_json(split_path)["hashes"]["train_mask.npz"]
        check(record_file(initial_path) == expected, f"{name}: initial mask")
        with np.load(initial_path, allow_pickle=False) as bank:
            check(np.array_equal(bank["idx"], idx) and np.array_equal(bank["starts"][0], starts),
                  f"{name}: construction mask alignment")
        frozen = read_json(root / "training_frozen.json")
    else:
        path = root / "construction" / "permissions.csv"
        record_file(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = {pct: {} for pct in (0, 100)}
            for row in csv.DictReader(stream):
                pct = int(row["pct"])
                if row["split"] != "train" or pct not in rows:
                    continue
                key = int(row["idx"])
                check(key not in rows[pct], f"{name}: duplicate original training permission")
                rows[pct][key] = int(row["start"])
        for pct, entries in rows.items():
            check(len(entries) == n and [entries[int(k)] for k in idx] == starts.tolist(),
                  f"{name}: construction manifest mismatch at {pct}%")

    def verify_fit(directory, method, seed):
        choice = read_json(directory / "choices.json")[method]
        run = read_json(directory / "run.json")
        check(run["seed"] == seed and sum(run["groups"]) == n, f"{name}: incomplete fit")
        allowed = [p.replace("\\", "/") for k, p in run["reads"] if k == "permit"]
        access = 100 if directory.name in ("B_100", "matched_0") else 0
        check(any(p.endswith(f"/data/{access}/train.npz") for p in allowed), f"{name}: training grant")
        check(not any(p.endswith(f"/data/{100-access}/train.npz") for p in allowed), f"{name}: grant leak")
        history = read_json(directory / "validation.json")[method]
        curve = [row for row in history if row.get("lr") == choice["lr"] and row.get("param") == choice["param"]]
        check([r["epoch"] for r in curve] == list(range(1, epochs + 1)), f"{name}: incomplete epoch record")
        scores = [min(row["validation"]) for row in curve]
        best_epoch = int(np.argmax(scores)) + 1
        check(best_epoch == choice["epoch"] and max(scores) == choice["score"], f"{name}: checkpoint selection")
        check((directory / (method + ".pt")).is_file(), f"{name}: selected checkpoint missing")
        return choice

    def get_masks(directory, arm, initial):
        path = directory / "masks.npz"
        record_file(path)
        with np.load(path, allow_pickle=False) as bank:
            check(np.array_equal(bank["idx"], idx), f"{name}: archive row mismatch")
            base, extra, final = (bank[k] for k in ("base", "extra", "final"))
        check(all(a.dtype == np.uint8 and a.shape == (epochs, n) for a in (base, extra, final)),
              f"{name}: mask archive format")
        legal = np.array([7 << s for s in range(6)], dtype=np.uint8)
        check(np.isin(base, legal).all(), f"{name}: noncontiguous base")
        if arm == "B0":
            check(np.all(base == legal[initial]), f"{name}: moved permanent gap")
        check(np.all((base & extra) == 0) and np.array_equal(base | extra, final), f"{name}: final mask")
        check(np.all(BITCOUNT[extra] <= 1), f"{name}: multiple extra deletions")
        return final

    seeds = []
    buffers = {"B0": [], "M0": []}
    for seed in SEEDS:
        directory = root / "fits" / str(seed)
        decision = read_json(directory / "B_0" / "choices.json")["B"]
        budget = decision["param"]
        check(budget in protocol["budget"], f"{name}: budget outside historical grid")
        b_source = ("shared_0", "A") if decision.get("ref") == "shared_0/A" else ("B_0", "B")
        m_source = ("B_100", "B") if budget == 0 else ("matched_0", "M")
        if frozen:
            for arm, source in (("B0", b_source), ("M0", m_source)):
                check(frozen["checks"][str(seed)]["heads"][arm] == list(source), f"{name}: fit alias")
        best_epochs = {}
        lrs = {}
        sources = {}
        mask_paths = {}
        for arm, (folder, method) in (("B0", b_source), ("M0", m_source)):
            choice = verify_fit(directory / folder, method, seed)
            check(choice["param"] == budget, f"{name}: selected access arms have different budgets")
            if arm == "B0":
                check(all(choice[k] == decision[k] for k in ("lr", "param", "epoch", "score")), f"{name}: B0 choice")
            best_epochs[arm] = choice["epoch"]
            lrs[arm] = choice["lr"]
            sources[arm] = f"{folder}/{method}"
            mask_dir = directory / ("B_0" if arm == "B0" else folder)
            mask_paths[arm] = (mask_dir / "masks.npz").relative_to(root).as_posix()
            buffers[arm].append(get_masks(mask_dir, arm, starts))
        check(np.array_equal(BITCOUNT[buffers["B0"][-1]], BITCOUNT[buffers["M0"][-1]]),
              f"{name}: mismatch in paired per-epoch deletion count")
        seeds.append(dict(seed=seed, budget=budget, epochs=epochs, selected_epochs=best_epochs,
                          fit_sources=sources, mask_sources=mask_paths, learning_rates=lrs))

    if frozen:
        for path, digest in files.items():
            if path.startswith("fits/"):
                check(digest == frozen["sha256"][path], f"{name}: changed frozen artifact {path}")
    npz_path = output / (name + ".npz")
    np.savez_compressed(npz_path, initial_start=starts.astype(np.uint8),
                        B0_final=np.stack(buffers["B0"]), M0_final=np.stack(buffers["M0"]))
    return dict(n=n, seeds=seeds, project_subdirectory=relative, epochs=epochs,
                batch=protocol["batch"], source_file_sha256=dict(sorted(files.items())),
                training_metadata_digest=member_digests, output_sha256=sha256(npz_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path, help="Original mer_fusion_project")
    parser.add_argument("--output", required=True, type=Path, help="New or empty output directory")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output must be a new or empty directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        target = Path(staging)
        evidence = {
            "corpora": {name: export_corpus(name, args.project.resolve(), target) for name in CORPORA},
            "mask_encoding": "Bit j equals 1 when zero-based training position j is hidden.",
            "archive_provenance": "The trainer saved masks by deterministic regeneration after fitting the selected candidate. Batch-level input telemetry was not collected.",
            "training_records": "Choices, epoch-by-epoch validation summaries, access receipts and model file existence checked for the actual fit, including reused heads.",
            "unit": "One row is one training recording, same order across the three seeds and both arms within one corpus. No cross-corpus alignment.",
        }
        (target / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
        output.mkdir(exist_ok=True)
        for path in target.iterdir():
            path.rename(output / path.name)
    for name, corpus in evidence["corpora"].items():
        print(name, corpus["n"], [(s["seed"], s["budget"], s["selected_epochs"]) for s in corpus["seeds"]])


if __name__ == "__main__":
    main()
