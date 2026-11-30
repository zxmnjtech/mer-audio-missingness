"""Reproduce the locked two-corpus experiment from the verified project archives."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def command(out, argv):
    cmd = [sys.executable, "-B", *map(str, argv)]
    start = time.perf_counter()
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", env=env)
    entry = dict(utc_end=now(), command=cmd, exit=result.returncode, seconds=time.perf_counter()-start,
                 stdout=result.stdout, stderr=result.stderr)
    with (out / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if result.returncode:
        raise RuntimeError(f"{cmd}\n{result.stdout}\n{result.stderr}")
    print(f"{Path(cmd[2]).name} {' '.join(cmd[3:5])} completed in {entry['seconds']:.1f}s", flush=True)


def check_pair(project, out, dataset, assignment, seed):
    fit = out / dataset / str(assignment) / str(seed)
    stage3 = project / "stage3_fixed_mask_assignment" / dataset
    bridge = project / "reviewer_gap_persistence_20261124" / dataset / str(assignment) / str(seed)
    receipt = get(fit / "predictions_frozen.json")
    assert receipt["prediction_sha256"] == digest(fit / "predictions.npz") and receipt["test_label_read_denied"]
    with np.load(fit / "predictions.npz") as new, np.load(stage3 / "predictions" / f"{assignment}_{seed}" / "predictions.npz") as old:
        assert np.array_equal(new["idx"], old["idx"]) and np.array_equal(new["fixed"], old["A"][:6])
        assert np.array_equal(new["redrawn"], new["logits_redrawn"].argmax(-1))
        assert np.array_equal(new["fixed"], new["logits_fixed"].argmax(-1))
        assert np.isfinite(new["logits_redrawn"]).all()
        count = new["fixed"].size
    historic = get(stage3 / "fits" / f"{assignment}_{seed}_A" / "fit.json")
    balanced = get(bridge / "train.json")
    train = get(fit / "train.json")
    for key in ("init_sha256", "order_sha256"):
        assert train[key] == historic[key] == balanced[key], key
    with np.load(stage3 / "inputs" / f"{assignment}_A.npz") as pack, np.load(fit / "schedule.npz") as rc, np.load(bridge / "schedule.npz") as rb:
        idx, y = pack["idx"], pack["y"]
        assert np.array_equal(idx, rc["idx"]) and np.array_equal(idx, rb["idx"])
        pos = np.arange(8)
        a0, b0 = rc["initial"], rb["initial"]
        a, b = rc["starts"], rb["starts"]
        initial_visible = (pos < a0[:,None]) | (pos >= a0[:,None] + 3)
        assert np.array_equal(np.where(initial_visible)[1].reshape(len(idx), 5), pack["slots"])
        assert np.array_equal(a[0], a0) and np.array_equal(b[0], b0) and a.shape == b.shape
        counts = np.bincount(6*y.astype(int)+a0, minlength=36).reshape(6,6)
        order = np.argsort(idx)
        for epoch, (starts_a, starts_b) in enumerate(zip(a, b), 1):
            assert np.array_equal(np.bincount(6*y.astype(int)+starts_a, minlength=36).reshape(6,6), counts)
            if epoch > 1:
                rng = np.random.default_rng(np.random.SeedSequence([assignment,51733,epoch]))
                for cls in range(6):
                    rows = order[y[order]==cls]
                    donors = rng.permutation(rows)
                    assert np.array_equal(starts_a[rows], a0[donors]) and np.array_equal(starts_b[rows], b0[donors])
        return dict(dataset=dataset, assignment=assignment, seed=seed, reproduced_fc_hard_predictions=count,
                    init_and_order_match=True, all_epoch_margins_match=True, rc_rb_share_donor_permutation=True,
                    schedule_sha=digest(fit/"schedule.npz"), new_model_sha=digest(fit/"redrawn.pt"),
                    prediction_receipt_sha=digest(fit/"predictions_frozen.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["lock", "smoke", "matrix", "score"])
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--project", type=Path, default=Path("E:/mer_fusion_project"))
    args = p.parse_args()
    out = args.out.resolve(strict=True)
    src = Path(__file__).resolve().parent
    project = args.project.resolve(strict=True)
    common = ["--out", out, "--project", project]
    sources = ["design.json", "audit_inputs.py", "analysis_rc.py", "train_rc.py", "run_factorial.py"]
    hashes = {f: digest(src/f) for f in sources}
    spec = get(src/"design.json")
    pairs = list(itertools.product(spec["datasets"], spec["assignment_seeds"], spec["training_seeds"]))
    lock_file = out/"protocol_lock.json"
    if args.step == "lock":
        if lock_file.exists() or list(out.rglob("redrawn.pt")):
            raise FileExistsError("Use a fresh result directory")
        if not (out/"input_audit.json").is_file():
            command(out, [src/"audit_inputs.py", *common])
        save(lock_file, dict(utc=now(), design=spec, code_sha256=hashes, input_audit_sha256=digest(out/"input_audit.json")))
        return
    lock = get(lock_file)
    assert lock["code_sha256"] == hashes and lock["input_audit_sha256"] == digest(out/"input_audit.json")
    if args.step in ("smoke","matrix"):
        if args.step == "matrix":
            anchor = get(out/"smoke_passed.json")
            assert anchor["protocol_sha256"] == digest(lock_file)
        for dataset, assignment, seed in (pairs[:1] if args.step == "smoke" else pairs):
            print(dataset, assignment, seed, flush=True)
            folder = out/dataset/str(assignment)/str(seed)
            fit_args = ["--dataset", dataset, "--assignment", assignment, "--seed", seed, *common]
            if not (folder/"train.json").exists():
                command(out, [src/"train_rc.py", "train", *fit_args])
            if not (folder/"predictions_frozen.json").exists():
                command(out, [src/"train_rc.py", "predict", *fit_args])
            result = check_pair(project, out, dataset, assignment, seed)
            if args.step == "smoke":
                save(out/"smoke_passed.json", dict(utc=now(), protocol_sha256=digest(lock_file), **result))
                return
            check_path = folder/"pair_checked.json"
            if check_path.exists():
                assert get(check_path) == result
            else:
                save(check_path, result)
        receipts = {f.relative_to(out).as_posix(): digest(f) for f in sorted(out.glob("*/*/*/predictions_frozen.json"))}
        assert len(receipts) == len(pairs) == 18
        for ds, m in itertools.product(spec["datasets"],spec["assignment_seeds"]):
            schedules = [out/ds/str(m)/str(s)/"schedule.npz" for s in spec["training_seeds"]]
            with np.load(schedules[0]) as first:
                for f in schedules[1:]:
                    with np.load(f) as next_schedule:
                        assert np.array_equal(first["starts"],next_schedule["starts"])
        save(out/"all_predictions_frozen.json", dict(utc=now(), protocol_sha256=digest(lock_file), receipts=receipts))
    else:
        frozen = get(out/"all_predictions_frozen.json")
        assert frozen["protocol_sha256"] == digest(lock_file) and len(frozen["receipts"]) == 18
        for f,h in frozen["receipts"].items():
            assert digest(out/f) == h
        for ds in spec["datasets"]:
            command(out, [src/"analysis_rc.py", "--dataset", ds, *common])


if __name__ == "__main__":
    main()
