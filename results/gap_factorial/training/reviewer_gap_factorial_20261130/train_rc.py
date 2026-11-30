"""Fit or blindly predict one class-related redrawn cell of the gap-persistence factorial."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def network():
    return nn.Sequential(nn.Linear(8 * 769 + 1536, 64), nn.ReLU(), nn.Linear(64, 6)).cuda()


def paths(args):
    stage3 = args.project / "stage3_fixed_mask_assignment"
    fit = stage3 / args.dataset / "fits" / f"{args.assignment}_{args.seed}_A"
    out = args.out / args.dataset / str(args.assignment) / str(args.seed)
    return stage3, fit, out


def fresh(paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(path)


def deny_open(paths):
    for path in paths:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise AssertionError(f"Guard failed: {path}")


def save_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)


def schedule_rc(y, idx, initial, assignment, archived_rb, bridge):
    """Index the same per-class donor permutation for both the RC and RB schedules."""
    rb = archived_rb["starts"]
    assert np.array_equal(archived_rb["idx"], idx) and np.array_equal(archived_rb["initial"], rb[0])
    order = np.argsort(idx)
    class_rows = [order[y[order] == k] for k in range(6)]
    schedule = np.tile(initial, (len(rb), 1)).astype(np.int8)
    for epoch in range(2, len(rb) + 1):
        rng = np.random.default_rng(np.random.SeedSequence([assignment, 51733, epoch]))
        for rows in class_rows:
            donors = rng.permutation(rows)
            schedule[epoch - 1, rows] = initial[donors]
            assert np.array_equal(rb[epoch - 1, rows], rb[0, donors])
    expected = bridge.table(y, initial)
    for starts in schedule:
        assert np.array_equal(bridge.table(y, starts), expected)
        assert (bridge.visible_mask(starts).sum(axis=1) == 5).all()
    return schedule


def train(args, bridge):
    then = time.perf_counter()
    s3, fit, out = paths(args)
    sources = args.project / "stage2_train_access"
    if args.dataset == "RAVDESS":
        sources = sources / "ravdess_locked"
    same_pair = args.project / "reviewer_gap_persistence_20261124" / args.dataset / str(args.assignment) / str(args.seed)
    local8 = sources / "data/100/train.npz"
    local5 = s3 / args.dataset / "inputs" / f"{args.assignment}_A.npz"
    scale = fit / "scale.npz"
    meta_file = fit / "fit.json"
    cfg = s3 / "protocol.json"
    rb_schedule = same_pair / "schedule.npz"
    reads = {local5, local8, scale, meta_file, cfg, rb_schedule}
    out.mkdir(parents=True, exist_ok=True)
    model_file, schedule_file, receipt = (out / name for name in ("redrawn.pt", "schedule.npz", "train.json"))
    writes = {model_file, schedule_file, receipt}
    fresh(writes)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = network()
    init_sha = bridge.sha_array(np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()]))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    hardware = torch.cuda.get_device_name()
    seen = bridge.install_guard(args.project, reads, writes)
    blocked = [s3 / args.dataset / "inputs/val.npz", sources / "data/test_eval.npz",
               s3 / args.dataset / "audit/test_masks.npz"]
    deny_open(blocked)
    meta, config = bridge.read_json(meta_file), bridge.read_json(cfg)
    epochs = {"CREMA-D": 6, "RAVDESS": 11}[args.dataset]
    assert [meta[k] for k in ("dataset", "assignment", "training_seed", "epochs", "lr", "arm")] == [
        args.dataset, args.assignment, args.seed, epochs, .001, "A"]
    assert config["training"][args.dataset]["epochs"] == epochs and config["training"][args.dataset]["lr"] == .001
    assert config["batch"] == 256 and config["wd"] == .001 and init_sha == meta["init_sha256"]
    hashes = {str(p): bridge.sha_file(p) for p in sorted(reads)}
    assert meta["train_input"] == hashes[str(local5)]
    a = bridge.read_pack(local5, ["idx", "slots", "visible", "y", "v"])
    idx, slots, y, video = (a[k] for k in ("idx", "slots", "y", "v"))
    n = len(idx)
    assert n == {"CREMA-D": 4485, "RAVDESS": 528}[args.dataset] and len(np.unique(idx)) == n
    assert np.array_equal(np.unique(y), np.arange(6))
    assert slots.shape == (n, 5) and np.logical_and(slots >= 0, slots < 8).all() and (np.diff(slots) > 0).all()
    assert a["visible"].shape == (n, 5, 769) and video.shape == (n, 1536)
    keep = np.zeros((n, 8), dtype=bool)
    keep[np.arange(n)[:, None], slots] = True
    initial = (~keep).argmax(axis=1)
    assert np.array_equal(keep, bridge.visible_mask(initial))
    sc = bridge.read_pack(scale, ["am", "ast", "vm", "vst"])
    am, ast = bridge.moments(a["visible"].reshape(-1, 769))
    vm, vst = bridge.moments(video)
    assert all(np.array_equal(sc[k], v) for k, v in zip(("am","ast","vm","vst"), (am,ast,vm,vst)))
    full = bridge.read_pack(local8, ["idx", "y", "v", "a", "access"])
    assert full["access"].all() and full["a"].shape == (n, 8, 769)
    assert all(np.array_equal(a[k],full[k]) for k in ("idx","y","v"))
    assert np.array_equal(full["a"][keep], a["visible"].reshape(-1, 769))
    video = (video - vm) / vst
    eight = full["a"]
    del full
    rb = bridge.read_pack(rb_schedule, ["idx", "initial", "starts"])
    assert rb["starts"].shape == (epochs, n)
    schedule = schedule_rc(y, idx, initial, args.assignment, rb, bridge)
    assert np.array_equal(schedule[0], initial)
    orders = hashlib.sha256()
    rand = np.random.default_rng(args.seed + 111)
    labels = torch.as_tensor(y, device="cuda")
    union = np.zeros_like(keep)
    coverage = []
    torch.cuda.synchronize()
    fit_start = time.perf_counter()
    for epoch, starts in enumerate(schedule):
        visible = bridge.visible_mask(starts)
        union |= visible
        coverage.append(float(union.sum(1).mean()))
        audio = np.zeros_like(eight)
        audio[visible] = (eight[visible] - am) / ast
        assert not np.any(audio[~visible])
        if epoch == 0:
            assert np.array_equal(audio[keep], (a["visible"].reshape(-1, 769) - am) / ast)
        x = torch.as_tensor(np.column_stack([audio.reshape(n, -1), video]), device="cuda")
        perm = rand.permutation(n)
        orders.update(perm.astype("<i8").tobytes())
        for ids in np.array_split(perm, int(np.ceil(n / 256))):
            rows = torch.as_tensor(ids, device="cuda")
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[rows]), labels[rows], reduction="none").mean().backward()
            opt.step()
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - fit_start
    assert orders.hexdigest() == meta["order_sha256"]
    with model_file.open("xb") as f:
        torch.save(model.state_dict(), f)
    with schedule_file.open("xb") as f:
        np.savez_compressed(f, idx=idx, initial=initial.astype(np.int8), starts=schedule)
    save_json(receipt, dict(dataset=args.dataset, assignment=args.assignment, training_seed=args.seed, arm="RC",
              epochs=epochs, lr=.001, weight_decay=.001, batch=256, loss="unweighted cross-entropy",
              input_sha256=hashes, scale_file=str(scale), train_n=n, init_sha256=init_sha, order_sha256=orders.hexdigest(),
              positions_per_record_per_epoch=5, mean_distinct_positions_by_epoch=coverage,
              class_by_start_each_epoch=[bridge.table(y,starts).tolist() for starts in schedule],
              same_first_epoch_as_FC=True, same_permutation_as_RB=True, scaler_verified_on_initial_five=True,
              schedule_sha256=bridge.sha_array(schedule), schedule_file_sha256=bridge.sha_file(schedule_file),
              model_sha256=bridge.sha_file(model_file), permissions_block_test=list(map(str, blocked)),
              read_files=sorted(map(str, seen)), fit_seconds=fit_seconds, total_seconds=time.perf_counter()-then,
              peak_cuda_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
              peak_cuda_reserved_MiB=torch.cuda.max_memory_reserved()/2**20, environment=dict(gpu=hardware,
              cuda=torch.version.cuda, torch=str(torch.__version__), numpy=np.__version__, python=sys.version),
              command=subprocess.list2cmdline([sys.executable, "-B", *sys.argv])))
    print(receipt, flush=True)


def predict(args, bridge):
    then = time.perf_counter()
    s3, fit, out = paths(args)
    s4 = args.project / "stage4_mask_prior_correction" / args.dataset
    source = s4 / "visible_test"
    files = [source / name for name in ["idx.npy","v.npy",*(f"start{k}.npy" for k in range(6))]]
    delivery = s4 / "audit/receipt.json"
    fixed, redraw, scale = fit / "head.pt", out / "redrawn.pt", fit / "scale.npz"
    trained = out / "train.json"
    target, receipt = out / "predictions.npz", out / "predictions_frozen.json"
    writes = {target, receipt}
    fresh(writes)
    torch.set_num_threads(2)
    torch.cuda.init()
    hardware = torch.cuda.get_device_name()
    nets = [network().eval() for _ in range(2)]
    reads = {delivery, *files, fixed, redraw, scale, trained}
    seen = bridge.install_guard(args.project, reads, writes)
    blocked = [s4 / "evaluation_inputs/truth_final_evaluation_only.csv",
               s3 / args.dataset / "predictions" / f"{args.assignment}_{args.seed}" / "predictions.npz"]
    deny_open(blocked)
    file_hash = bridge.read_json(delivery)["deliveries"]
    assert all(bridge.sha_file(p) == file_hash[p.name] for p in files)
    sources = {str(p): bridge.sha_file(p) for p in (fixed, redraw, scale, trained)}
    assert sources[str(redraw)] == bridge.read_json(trained)["model_sha256"]
    idx, video = (np.load(p, allow_pickle=False) for p in files[:2])
    n = len(idx)
    assert n == {"CREMA-D": 1456, "RAVDESS": 352}[args.dataset] and len(np.unique(idx)) == n
    assert video.shape == (n,1536) and np.isfinite(video).all()
    for net, p in zip(nets, (fixed, redraw)):
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    sc = bridge.read_pack(scale, ["am", "ast", "vm", "vst"])
    video = (video - sc["vm"]) / sc["vst"]
    logits = np.empty((2,6,n,6),np.float32)
    with torch.inference_mode():
        for k, path in enumerate(files[2:]):
            segments = np.load(path, allow_pickle=False)
            assert segments.shape == (n,5,769) and np.isfinite(segments).all()
            slots = [p for p in range(8) if not k <= p < k+3]
            audio = np.zeros((n,8,769),np.float32)
            audio[:,slots] = (segments-sc["am"]) / sc["ast"]
            assert not np.any(audio[:,k:k+3])
            x = torch.as_tensor(np.column_stack([audio.reshape(n,-1),video]), device="cuda")
            for i, net in enumerate(nets):
                logits[i,k] = torch.cat([net(b) for b in x.split(512)]).cpu().numpy()
    assert np.isfinite(logits).all()
    hard = logits.argmax(-1).astype(np.int8)
    with target.open("xb") as f:
        np.savez_compressed(f, idx=idx, start=np.arange(6), class_id=np.arange(6), fixed=hard[0], redrawn=hard[1],
                            logits_fixed=logits[0], logits_redrawn=logits[1])
    save_json(receipt, dict(dataset=args.dataset, assignment=args.assignment, training_seed=args.seed,
              pair_sources=sources, delivery_sha256={p.name:file_hash[p.name] for p in files},
              permissions_block_test=list(map(str,blocked)), read_files=sorted(map(str,seen)),
              test_label_read_denied=True, prediction_sha256=bridge.sha_file(target), device=hardware,
              seconds=time.perf_counter()-then, peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
              command=subprocess.list2cmdline([sys.executable, "-B", *sys.argv])))
    print(receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train","predict"))
    p.add_argument("--project", type=Path, default=Path("E:/mer_fusion_project"))
    p.add_argument("--dataset", choices=("CREMA-D","RAVDESS"), required=True)
    p.add_argument("--assignment", type=int, choices=(731035,731036,731037), required=True)
    p.add_argument("--seed", type=int, choices=(20260929,20260930,20261001), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions must be enabled.")
    args.project = args.project.resolve(strict=True)
    args.out = args.out.resolve()
    assert all((args.project / name).is_file() for name in ("STATUS.md","protocol_lock.json"))
    sys.path.insert(0, str(args.project / "reviewer_gap_persistence_20261124"))
    import train_bridge as bridge
    (train if args.action == "train" else predict)(args, bridge)
