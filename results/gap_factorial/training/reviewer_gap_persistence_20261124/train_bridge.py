"""Train one locked fixed-versus-redrawn bridge pair, using the historical fixed fit.

--verify-fixed runs only a fixed replay, with no access to the eight-segment archive.
The regular worker fits only the redrawn head. Neither worker opens evaluation data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def visible_mask(starts):
    pos = np.arange(8)[None, :]
    return (pos < starts[:, None]) | (pos >= starts[:, None] + 3)


def table(y, starts):
    return np.bincount(y * 6 + starts, minlength=36).reshape(6, 6)


def make_schedule(y, idx, initial, assignment, epochs, fixed):
    schedule = np.tile(initial, (epochs, 1)).astype(np.int8)
    expected = table(y, initial)
    require(np.ptp(expected, axis=1).max() <= 1, "Unbalanced archived B starts")
    if not fixed:
        ordered = np.argsort(idx)
        class_rows = [ordered[y[ordered] == k] for k in range(6)]
        for epoch in range(2, epochs + 1):
            rng = np.random.default_rng(np.random.SeedSequence([assignment, 51733, epoch]))
            for rows in class_rows:
                schedule[epoch - 1, rows] = rng.permutation(initial[rows])
    for starts in schedule:
        require(np.array_equal(table(y, starts), expected), "Class/start margin drift")
        require((visible_mask(starts).sum(1) == 5).all(), "Deletion amount mismatch")
    return schedule


def install_guard(project, reads, writes):
    """After library initialization restrict reads/writes to exact files, incl. output."""
    allowed_libs = tuple(Path(p).resolve() for p in (sys.prefix, sys.base_prefix, os.environ["SystemRoot"]))
    seen = set()

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path in writes:
            return
        if path in reads:
            require(not (args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)), "Read-only input")
            seen.add(path)
            return
        if not path.is_relative_to(project) and any(path.is_relative_to(root) for root in allowed_libs):
            return
        raise PermissionError(f"Unapproved file: {path}")

    sys.addaudithook(audit)
    return seen


def read_pack(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in keys}


def normalize(b, scaler):
    return (b - scaler[0]) / scaler[1]


def moments(x):
    return x.mean(0, dtype="d").astype("f"), x.std(0, dtype="d").astype("f").clip(1e-5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["CREMA-D", "RAVDESS"], required=True)
    p.add_argument("--assignment", type=int, choices=[731035, 731036, 731037], required=True)
    p.add_argument("--seed", type=int, choices=[20260929, 20260930, 20261001], required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--project", type=Path, default=Path("E:/mer_fusion_project"))
    p.add_argument("--verify-fixed", action="store_true")
    args = p.parse_args()
    then = time.perf_counter()
    root = args.project.resolve()
    require((root / "STATUS.md").is_file() and (root / "protocol_lock.json").is_file(), "Not the original project")
    s3 = root / "stage3_fixed_mask_assignment"
    ds = s3 / args.dataset
    s2 = root / "stage2_train_access"
    if args.dataset == "RAVDESS":
        s2 = s2 / "ravdess_locked"
    hist = ds / "fits" / f"{args.assignment}_{args.seed}_B"
    pack_path = ds / "inputs" / f"{args.assignment}_B.npz"
    full_path = s2 / "data/100/train.npz"
    orig_path = hist / "head.pt"
    config_path = s3 / "protocol.json"
    scale_path = hist / "scale.npz"
    meta_path = hist / "fit.json"
    reads = {pack_path, scale_path, config_path, meta_path}
    reads.add(orig_path if args.verify_fixed else full_path)
    out = args.out.resolve() / args.dataset / str(args.assignment) / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    summary = out / ("fixed_replay.json" if args.verify_fixed else "train.json")
    model_path = out / "redrawn.pt"
    schedule_path = out / "schedule.npz"
    outputs = {summary} if args.verify_fixed else {summary, model_path, schedule_path}
    require(not any(path.exists() for path in outputs), "Output exists, refusing to overwrite")

    device = torch.device("cuda")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = nn.Sequential(nn.Linear(8*769 + 1536, 64), nn.ReLU(), nn.Linear(64, 6)).to(device)
    init_sha = sha_array(np.concatenate([x.detach().cpu().numpy().ravel() for x in model.parameters()]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    hardware = torch.cuda.get_device_name(device)
    environment = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                       gpu=hardware, cuda=torch.version.cuda, executable=sys.executable, threads=torch.get_num_threads())
    seen = install_guard(root, reads, outputs)
    blocked = [ds / "inputs/val.npz", s2 / "data/test_eval.npz", ds / "audit/test_masks.npz"]
    if args.verify_fixed:
        blocked.append(full_path)
    for forbidden in blocked:
        try:
            with forbidden.open("rb"):
                raise AssertionError("Forbidden input opened")
        except PermissionError:
            pass
    config, meta = read_json(config_path), read_json(meta_path)
    hp = config["training"][args.dataset]
    epochs = hp["epochs"]
    require(epochs == (6 if args.dataset == "CREMA-D" else 11) and hp["lr"] == 0.001, "Unexpected historical schedule")
    require(config["batch"] == 256 and config["wd"] == 0.001, "Unexpected historical optimizer")
    require([meta[k] for k in ["dataset", "assignment", "training_seed", "arm", "epochs", "lr"]] ==
            [args.dataset, args.assignment, args.seed, "B", epochs, hp["lr"]], "Wrong comparator")
    require(init_sha == meta["init_sha256"], "Initialization differs from historical fixed B")
    inputs = {str(path): sha_file(path) for path in sorted(reads)}
    require(inputs[str(pack_path)] == meta["train_input"], "Archived fixed data hash changed")
    b = read_pack(pack_path, ["idx", "slots", "visible", "y", "v"])
    y, idx, v, slots = (b[k] for k in ["y", "idx", "v", "slots"])
    n = len(y)
    require(len(set(idx.tolist())) == n and np.array_equal(np.unique(y), np.arange(6)), "IDs/classes inconsistent")
    require(b["visible"].shape == (n,5,769) and slots.shape == (n,5) and v.shape == (n,1536), "Fixed input shapes")
    require(np.logical_and(slots >= 0, slots < 8).all() and (np.diff(slots) > 0).all(), "Bad retained slot labels")
    fixed_visible = np.zeros((n,8), dtype=bool)
    fixed_visible[np.arange(n)[:, None], slots] = True
    initial = (~fixed_visible).argmax(1)
    require(np.array_equal(fixed_visible, visible_mask(initial)), "Fixed holes not three contiguous positions")
    sc = read_pack(scale_path, ["am","ast","vm","vst"])
    am, ast = moments(b["visible"].reshape(-1, 769))
    vm, vst = moments(v)
    require(all(np.array_equal(sc[k], z) for k, z in zip(("am","ast","vm","vst"), (am,ast,vm,vst))), "Scaler mismatch")
    video = normalize(v, (vm,vst))
    fixed_audio = np.zeros((n,8,769), dtype=np.float32)
    fixed_audio[fixed_visible] = normalize(b["visible"], (am,ast)).reshape(-1,769)
    if not args.verify_fixed:
        full = read_pack(full_path, ["idx","y","v","a","access"])
        require(np.array_equal(idx,full["idx"]) and np.array_equal(y,full["y"]) and
                np.array_equal(v,full["v"]) and full["access"].all(), "Historical training archives do not align")
        require(full["a"].shape == (n,8,769) and np.array_equal(full["a"][fixed_visible],
                b["visible"].reshape(-1,769)), "Visible local audio differs")
        all_audio = normalize(full["a"], (am,ast))
        del full
    schedule = make_schedule(y, idx, initial, args.assignment, epochs, args.verify_fixed)
    require(np.array_equal(schedule[0], initial), "First epoch mismatch")
    labels = torch.as_tensor(y, device=device)
    rand = np.random.default_rng(args.seed + 111)
    orders = hashlib.sha256()
    union = np.zeros((n,8), dtype=bool)
    mean_coverage = []
    torch.cuda.synchronize()
    training_start = time.perf_counter()
    for epoch, starts in enumerate(schedule):
        observed = visible_mask(starts)
        union |= observed
        mean_coverage.append(float(union.sum(axis=1).mean()))
        if args.verify_fixed:
            if epoch == 0:
                x = torch.as_tensor(np.column_stack([fixed_audio.reshape(n,-1),video]), device=device)
        else:
            audio = np.where(observed[:,:,None], all_audio, np.float32(0))
            if epoch == 0:
                require(np.array_equal(audio, fixed_audio), "First-epoch feature mismatch")
            x = torch.as_tensor(np.column_stack([audio.reshape(n,-1),video]), device=device)
        ix = rand.permutation(n)
        orders.update(ix.astype("<i8").tobytes())
        for ids in np.array_split(ix, int(np.ceil(n / 256))):
            rows = torch.as_tensor(ids, device=device)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[rows]), labels[rows], reduction="none").mean().backward()
            optimizer.step()
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - training_start
    order_sha = orders.hexdigest()
    require(order_sha == meta["order_sha256"], "Samples/minibatch order differs from fixed B")
    result = dict(dataset=args.dataset, assignment=args.assignment, training_seed=args.seed, epochs=epochs,
                  arm="fixed_replay" if args.verify_fixed else "redrawn", lr=hp["lr"], weight_decay=0.001,
                  batch=256, train_n=n, loss="unweighted cross-entropy", input_sha256=inputs,
                  scale_file=str(scale_path), init_sha256=init_sha, order_sha256=order_sha, environment=environment,
                  positions_per_record_per_epoch=5, mean_distinct_positions_by_epoch=mean_coverage,
                  class_by_start_each_epoch=table(y,initial).tolist(), train_id_sha256=sha_array(idx),
                  schedule_id_order="archived B pack row order, idx in schedule.npz", start_base=0,
                  schedule_sha256=sha_array(schedule), fit_seconds=fit_seconds,
                  peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                  peak_cuda_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                  permissions_block_test=[str(x) for x in blocked], command=subprocess.list2cmdline([sys.executable,*sys.argv]))
    if args.verify_fixed:
        historical = torch.load(orig_path, map_location="cpu", weights_only=True)
        maxdiff = {k:float(torch.max(torch.abs(v.detach().cpu()-historical[k]))) for k,v in model.state_dict().items()}
        result.update(max_abs_tensor_differences=maxdiff, passed=all(d==0 for d in maxdiff.values()))
    else:
        with model_path.open("xb") as handle:
            torch.save(model.state_dict(),handle)
        with schedule_path.open("xb") as handle:
            np.savez_compressed(handle,idx=idx,initial=initial.astype(np.int8),starts=schedule)
        result.update(model_sha256=sha_file(model_path), schedule_file_sha256=sha_file(schedule_path))
    result.update(read_files=sorted(map(str,seen)), total_seconds=time.perf_counter()-then)
    with summary.open("x", encoding="utf-8") as handle:
        json.dump(result,handle,indent=2)
    require(result.get("passed",True), f"Fixed replay differed from archived weights: {summary}")
    print(summary)


if __name__ == "__main__":
    main()
