"""Verify the three existing factorial arms and source archives before fitting RC.

Only training labels are materialized. Evaluation keys and previously scored
tables are hashed as opaque files. No new-model predictions are accessed.
"""
import argparse
import csv
import hashlib
import itertools
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path, PureWindowsPath

import numpy as np
import torch

ASSIGNMENTS = [731035, 731036, 731037]
SEEDS = [20260929, 20260930, 20261001]
DATASETS = {"CREMA-D": (4485, 1456, 18, 6), "RAVDESS": (528, 352, 8, 11)}


def check(test, message):
    if not test:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(project, out):
    tic = time.perf_counter()
    root = project.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "input_audit.json"
    if dest.exists():
        raise FileExistsError(dest)
    s2 = root / "stage2_train_access"
    s3 = root / "stage3_fixed_mask_assignment"
    s4 = root / "stage4_mask_prior_correction"
    bridge = root / "reviewer_gap_persistence_20261124"
    hist = read_json(bridge / "protocol_lock.json")
    stage3 = read_json(s3 / "protocol.json")
    stage4_manifest = read_json(s4 / "source_sha256.json")
    locked_models = read_json(bridge / "training_frozen.json")["model_sha256"]
    locked_receipts = read_json(bridge / "all_predictions_frozen.json")["receipts"]
    # Historic locks contain Windows paths. Re-identify files relative to the
    # recorded root so a fresh copy of this project can pass the same checks.
    old_root = PureWindowsPath("E:/mer_fusion_project")
    expected = {str(PureWindowsPath(k).relative_to(old_root).as_posix()): v
                for k, v in stage4_manifest.items() if PureWindowsPath(k).is_relative_to(old_root)}
    expected.update(hist["historical_sha256"])
    manifest = {}

    def record(path, previous=None):
        key = path.relative_to(root).as_posix()
        if key not in manifest:
            h = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(2**20), b""):
                    h.update(block)
            manifest[key] = dict(sha256=h.hexdigest(), bytes=path.stat().st_size)
        for ident in (previous, expected.get(key)):
            if ident is not None:
                check(manifest[key]["sha256"] == ident, f"Archived hash changed: {key}")
                manifest[key]["prior_hash_verified"] = True
        return manifest[key]["sha256"]

    for path in (root/"STATUS.md", root/"protocol_lock.json", bridge/"protocol_lock.json",
                 bridge/"training_code_lock.json", bridge/"evaluation_code_lock.json",
                 bridge/"training_frozen.json", bridge/"all_predictions_frozen.json",
                 s3/"protocol.json", s3/"construct.py", s3/"fit.py", s3/"common.py", s3/"eval_pair.py",
                 s3/"analyze.py", s4/"source_audit.json", s4/"lock.json", s4/"source_sha256.json",
                 s2/"build.py", s2/"protocol.json", s2/"ravdess.py",
                 s2/"ravdess_locked/replication_lock.json", s2/"ravdess_locked/construction/verified.json",
                 root/"cremad_missing_shift_20261121_r1/prepare.py",
                 root/"cremad_missing_shift_20261121_r1/official_audio.py",
                 root/"cremad_missing_shift_20261121_r1/official_mp3/features/SUCCESS.json"):
        record(path)
    tlock = read_json(bridge/"training_code_lock.json")
    elock = read_json(bridge/"evaluation_code_lock.json")
    record(bridge/"train_bridge.py", tlock["trainer"])
    record(bridge/"evaluate_bridge.py", elock["script"])
    record(bridge/"protocol_lock.json", tlock["protocol"])
    record(s4/"source_sha256.json", read_json(s4/"lock.json")["source_list_sha256"])
    check(ASSIGNMENTS == stage3["assignment_seeds"] == hist["training"]["mask_seeds"], "Assignment seeds")
    check(SEEDS == stage3["training_seeds"] == hist["training"]["fit_seeds"], "Training seeds")
    check(stage3["batch"] == 256 and stage3["wd"] == 0.001, "Batch or weight decay drift")
    sources = read_json(s4/"source_audit.json")
    corpora = {}
    for dataset, (ntrain, ntest, nspeakers, epochs) in DATASETS.items():
        ds = s3/dataset
        rb = bridge/dataset
        delivery = s4/dataset/"visible_test"
        full = (s2 if dataset == "CREMA-D" else s2/"ravdess_locked")/"data/100/train.npz"
        record(full)
        rowlock = read_json(ds/"audit/construction.json")["pack_sha256"]
        deliverylock = read_json(s4/dataset/"audit/receipt.json")
        prev_eval = read_json(rb/"analysis/receipt.json")
        record(ds/"audit/split.csv")
        with (ds/"audit/split.csv").open(encoding="utf-8",newline="") as fh:
            rows = list(csv.DictReader(fh))
        check(len({r["idx"] for r in rows}) == len(rows) == len({r["clip"] for r in rows}), "Split IDs overlap")
        by_role = {role: [r for r in rows if r["split"] == role] for role in ("train","val","test")}
        check(sum(map(len, by_role.values()))==len(rows), "Unexpected split row")
        ids = {k: np.array([int(r["idx"]) for r in v]) for k,v in by_role.items()}
        speakers = {k: sorted({int(r["actor"]) for r in v}) for k,v in by_role.items()}
        check(all(set(speakers[a]).isdisjoint(speakers[b]) for a,b in itertools.combinations(speakers,2)),
              "Speaker leakage between partitions")
        roles = {k: dict(n=len(v),speakers=speakers[k]) for k,v in by_role.items()}
        check(roles == deliverylock["splits"], "Independent split record differs")
        check((len(ids["train"]),len(ids["test"]),len(speakers["test"])) == (ntrain,ntest,nspeakers), "Cohort drift")
        check(stage3["training"][dataset]==dict(lr=.001,epochs=epochs), "Historical hyperparameters")
        for path in (ds/"audit/construction.json", ds/"audit/assignment.csv.gz", ds/"audit/counts.csv",
                     ds/"audit/independent_final.json", ds/"analysis/arm_scores.csv", ds/"analysis/paired_ci.csv",
                     rb/"analysis/paired_fits.csv", rb/"analysis/paired_ci.csv", rb/"analysis/receipt.json",
                     s4/dataset/"audit/receipt.json", ds/"audit/test_masks.npz"):
            record(path)
        for path, digest in prev_eval["evaluation_source_hashes"].items():
            record(root/PureWindowsPath(path).relative_to(old_root).as_posix(), digest)
        record(s4/dataset/"evaluation_inputs/locked_test_masks.npz", record(ds/"audit/test_masks.npz"))
        for file,digest in deliverylock["deliveries"].items():
            record(delivery/file,digest)
        check(np.array_equal(np.load(delivery/"idx.npy"),ids["test"]), "Test delivery order")
        record(ds/"inputs/val.npz", rowlock["val.npz"])
        with np.load(ds/"inputs/val.npz",allow_pickle=False) as val:
            check(np.array_equal(val["idx"],ids["val"]), "Validation delivery order")
        with np.load(full,allow_pickle=False) as z:
            check(np.array_equal(z["idx"], ids["train"]) and z["access"].all(), "Redraw archive train access")
            train_y = z["y"]
        counts = {}
        for m in ASSIGNMENTS:
            pair_counts = {}
            for arm in ("A","B"):
                pack = ds/"inputs"/f"{m}_{arm}.npz"
                record(pack,rowlock[pack.name])
                with np.load(pack,allow_pickle=False) as z:
                    check(set(z.files)=={"idx","y","slots","visible","v"}, "Restricted pack members")
                    check(np.array_equal(z["idx"],ids["train"]) and np.array_equal(z["y"],train_y), "Train identities")
                    slots = z["slots"]
                check(slots.shape==(ntrain,5) and np.all((slots>=0)&(slots<8))
                      and np.all(np.diff(slots)>0), "Visible slots")
                missing = np.ones((ntrain,8),dtype=bool)
                missing[np.arange(ntrain)[:,None],slots] = False
                starts = missing.argmax(1)
                pos = np.arange(8)
                check(np.array_equal(missing,(pos>=starts[:,None])&(pos<starts[:,None]+3)), "Initial gap shape")
                pair_counts[arm] = np.bincount(6*train_y+starts,minlength=36).reshape(6,6)
            check(np.array_equal(pair_counts["A"].sum(0),pair_counts["B"].sum(0)), "A/B global start counts")
            check(np.ptp(pair_counts["B"],axis=1).max()<=1, "B not balanced within emotion")
            counts[m] = {k:v.tolist() for k,v in pair_counts.items()}
            for seed in SEEDS:
                pair = rb/str(m)/str(seed)
                r = read_json(pair/"train.json")
                freeze = read_json(pair/"predictions_frozen.json")
                record(pair/"train.json")
                record(pair/"schedule.npz",r["schedule_file_sha256"])
                record(pair/"redrawn.pt",locked_models[f"{dataset}/{m}/{seed}/redrawn.pt"])
                receipt_key = str(PureWindowsPath(dataset,str(m),str(seed),"predictions_frozen.json"))
                record(pair/"predictions_frozen.json",locked_receipts[receipt_key])
                record(pair/"predictions.npz",freeze["prediction_sha256"])
                check(freeze["test_label_read_denied"] and freeze["stage3_B_hard_predictions_exact"]==6*ntest,
                      "Historical RB/FB blind score check")
                for file,digest in freeze["pair_sources"].items():
                    record(root/PureWindowsPath(file).relative_to(old_root).as_posix(),digest)
                check(r["arm"]=="redrawn" and r["epochs"]==epochs and r["positions_per_record_per_epoch"]==5,
                      "Historical redraw training contract")
                for arm in ("A","B"):
                    fit = ds/"fits"/f"{m}_{seed}_{arm}"
                    meta = read_json(fit/"fit.json")
                    for name in ("fit.json","scale.npz","head.pt"):
                        record(fit/name)
                    check((meta["dataset"],meta["assignment"],meta["training_seed"],meta["arm"])==
                          (dataset,m,seed,arm),"Fit metadata")
                    check(meta["train_input"]==rowlock[f"{m}_{arm}.npz"] and meta["epochs"]==epochs
                          and meta["init_sha256"]==r["init_sha256"] and meta["order_sha256"]==r["order_sha256"],
                          "Historical fixed/RB training alignment")
        corpora[dataset] = dict(roles=roles, initial_train_counts=counts,
                                archived_feature_source=sources["features"][dataset],
                                optimization=stage3["training"][dataset], historical_pairs=9)
    audit = dict(utc=datetime.now(timezone.utc).isoformat(), project=str(root), datasets=corpora,
                 assignment_seeds=ASSIGNMENTS,training_seeds=SEEDS,classes=sources["class_columns"],
                 input_dimensions=dict(local_audio=[8,769],retained_local=[5,769],video=1536,hidden=64,classes=6),
                 checks="Train/val/test actor sets disjoint; A/B/RB init and batch-order hashes matched; "
                        "local delivery and model receipts verified. Current exercise reuses archived embeddings. "
                        "Final scoring keys hashed only; individual test labels never parsed in input audit.",
                 dependencies={k:version(k) for k in ("numpy","pandas","torch","scikit-learn")},
                 runtime=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                              cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None),
                 elapsed_seconds=time.perf_counter()-tic,command=subprocess.list2cmdline([sys.executable,*sys.argv]),
                 relative_input_paths=manifest)
    with dest.open("x",encoding="utf-8") as fh:
        json.dump(audit,fh,ensure_ascii=False,indent=2)
    print(f"Verified {len(manifest)} inputs across two cohorts in {audit['elapsed_seconds']:.2f}s: {dest}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=Path("E:/mer_fusion_project"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    main(args.project,args.out)
