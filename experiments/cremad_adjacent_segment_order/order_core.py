"""Model and invariants shared by the two adjacent-pair heads."""
from pathlib import Path
import sys
import json
import hashlib
from itertools import combinations
import numpy as np
import torch
from torch import nn

R = Path(__file__).resolve().parent
P = next(p for p in R.parents if (p / "STATUS.md").is_file() and (p / "protocol_lock.json").is_file())
S7 = P / "stage7_segment_visibility_weighting"
sys.path.insert(0, str(S7))
import settings as old
from settings import read, now, hashfile, M, T, C, G, H

ARMS = ("ordered", "symmetric")
METHODS = (*ARMS, "equal", "video")
PANELS = ("reverse", "keep")
CONTRASTS = (("ordered", "symmetric"), ("ordered", "equal"), ("ordered", "video"),
             ("symmetric", "equal"), ("symmetric", "video"), ("equal", "video"))
ANCHOR = S7 / "config_lock.json"
VAL = G / "inputs/val.npz"
TRUTH = H / "evaluation_inputs/truth_final_evaluation_only.csv"
MASKS = H / "evaluation_inputs/locked_test_masks.npz"
WEIGHTS = H / "analysis/cluster_draws.npz"

def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def fitpath(m, t):
    return R / "fits" / f"{m}_{t}"

def check_code():
    lock = read(R / "design_lock.json")
    for name, digest in lock["code_sha256"].items():
        assert hashfile(R / name) == digest, name
    assert hashfile(R / "protocol.json") == lock["protocol_sha256"]

def slots_for(k):
    return np.array([j for j in range(8) if not k <= j < k + 3], dtype=np.int8)

def match_options(slots):
    edges = [(i, i + 1) for i in range(4) if slots[i + 1] == slots[i] + 1]
    return [(a, b) for a, b in combinations(edges, 2) if set(a).isdisjoint(b)]

def check_matching(slots, starts, pairs, single):
    n = len(slots)
    assert slots.shape == (n, 5) and pairs.shape == (n, 2, 2) and starts.shape == single.shape == (n,)
    assert np.array_equal(slots, np.stack([slots_for(k) for k in range(6)])[starts])
    flat = pairs.reshape(n, 4)
    chosen = np.concatenate((flat, single[:, None]), axis=1)
    assert np.array_equal(np.sort(chosen, axis=1), np.broadcast_to(np.arange(5), (n, 5)))
    global_pairs = slots[np.arange(n)[:, None, None], pairs]
    assert (global_pairs[:, :, 1] - global_pairs[:, :, 0] == 1).all()
    return global_pairs

def pair_pack(name):
    return R / "pairs" / (name + ".npz")

def load_pair_rows(path, ids, slots):
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(z["idx"], ids) and np.array_equal(z["slots"], slots)
        pairs, starts, single = z["pairs"], z["start"], z["single"]
        assert np.array_equal(check_matching(slots, starts, pairs, single), z["original_pairs"])
    return pairs

def gather(x, pairs):
    ind = torch.as_tensor(pairs.astype(np.int64), device=x.device)
    return x[torch.arange(len(x), device=x.device)[:, None, None], ind]

def pair_net():
    net = nn.Sequential(nn.Linear(1538, 64), nn.ReLU(), nn.Linear(64, 6))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net

def correction(head, pairs, arm):
    # Both arms evaluate the very same two orientations with the same parameter count.
    assert pairs.shape[1:] == (2, 2, 769) and arm in ARMS
    fw = head(pairs.flatten(2))
    bw = head(pairs.flip(2).flatten(2))
    per_pair = fw if arm == "ordered" else (fw + bw) * 0.5
    return per_pair.mean(1)

def frozen_audio(m, t):
    path = old.fitdir(m, t) / "equal.pt"
    head = old.mlp().cuda().eval()
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return head.requires_grad_(False)

def state_hash(net):
    h = hashlib.sha256()
    for name, val in net.state_dict().items():
        h.update(name.encode()); h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def locked_guard(files, dst, forbidden):
    return old.guard(files, dst, forbidden)

