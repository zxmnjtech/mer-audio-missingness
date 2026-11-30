"""Generate label-blind scores, then evaluate frozen predictions in a separate call."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ASSIGNMENTS = (731035, 731036, 731037)
SEEDS = (20260929, 20260930, 20261001)
DATASETS = {"CREMA-D": 1456, "RAVDESS": 352}
PANELS = {"six": 6, "keep": 8, "reverse": 8}
METRICS = ("MacroF1", "UAR")
NBOOT = 10000
BOOT_SEED = 424242


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_new(path, values):
    with path.open("x", encoding="utf-8") as f:
        json.dump(values, f, indent=2, ensure_ascii=False, allow_nan=False)


def csv_new(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_dir(args, assignment, seed):
    return args.out / args.dataset / str(assignment) / str(seed)


def stage(args, name):
    return args.project / name / args.dataset


def paths(args, m, s):
    old = stage(args, "stage3_fixed_mask_assignment")
    p = pair_dir(args, m, s)
    fixed = old / "fits" / f"{m}_{s}_B"
    return (fixed / "head.pt", p / "redrawn.pt", fixed / "scale.npz",
            old / "predictions" / f"{m}_{s}" / "predictions.npz")


def guard_project(roots, allowed_reads, allowed_writes):
    """Restrict all project and result reads during label-blind prediction."""
    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if not any(p.is_relative_to(root) for root in roots):
            return
        writing = bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if p not in (allowed_writes if writing else allowed_reads):
            raise PermissionError(f"Outside blind inference allowlist: {p}")
    sys.addaudithook(guard)


def predict(args, pairs):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.cuda.init()
    blind = stage(args, "stage4_mask_prior_correction")
    delivery = blind / "visible_test"
    receipt = blind / "audit" / "receipt.json"
    features = [delivery / x for x in ("idx.npy", "v.npy", *(f"start{k}.npy" for k in range(6)))]
    allowed = {receipt, *features}
    writes = set()
    for m, s in pairs:
        allowed.update(paths(args, m, s))
        dst = pair_dir(args, m, s)
        writes.update((dst / "predictions.npz", dst / "predictions_frozen.json"))
    guard_project([args.project, args.out], allowed | writes, writes)
    try:
        with (blind / "evaluation_inputs" / "truth_final_evaluation_only.csv").open("rb"):
            pass
    except PermissionError:
        pass
    else:
        raise AssertionError("Inference guard permitted test labels")
    delivery_hashes = json_read(receipt)["deliveries"]
    assert all(sha(p) == delivery_hashes[p.name] for p in features)
    idx = np.load(features[0], allow_pickle=False)
    video = np.load(features[1], allow_pickle=False)
    assert idx.shape == (DATASETS[args.dataset],) and len(np.unique(idx)) == len(idx)
    assert video.shape == (len(idx), 1536) and np.isfinite(video).all()
    for m, s in pairs:
        tic = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        fixed_head, redraw_head, scale_file, original = paths(args, m, s)
        sources = {str(p): sha(p) for p in (fixed_head, redraw_head, scale_file, original)}
        out = pair_dir(args, m, s)
        target, freeze = out / "predictions.npz", out / "predictions_frozen.json"
        if freeze.exists():
            done = json_read(freeze)
            assert done["pair_sources"] == sources and done["delivery_sha256"] == delivery_hashes
            assert done["prediction_sha256"] == sha(target)
            continue
        if target.exists():
            raise FileExistsError(f"Partial result without freeze receipt: {target}")
        nets = []
        for file in (fixed_head, redraw_head):
            net = nn.Sequential(nn.Linear(7688, 64), nn.ReLU(), nn.Linear(64, 6)).cuda().eval()
            net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            nets.append(net)
        with np.load(scale_file, allow_pickle=False) as sc:
            am, ast, vm, vst = [sc[k] for k in ("am", "ast", "vm", "vst")]
        vv = (video - vm) / vst
        logits = np.empty((2, 6, len(idx), 6), dtype=np.float32)
        with torch.inference_mode():
            for k in range(6):
                visible = np.load(features[2+k], allow_pickle=False)
                assert visible.shape == (len(idx), 5, 769) and np.isfinite(visible).all()
                slots = [j for j in range(8) if not k <= j < k+3]
                audio = np.zeros((len(idx), 8, 769), dtype="f")
                audio[:, slots] = (visible - am) / ast
                assert not audio[:, k:k+3].any()
                inputs = torch.as_tensor(np.column_stack([audio.reshape(len(idx), -1), vv]), device="cuda")
                for i, net in enumerate(nets):
                    logits[i,k] = torch.cat([net(chunk) for chunk in inputs.split(512)]).cpu().numpy()
        assert np.isfinite(logits).all()
        hard = logits.argmax(-1).astype("int8")
        with np.load(original, allow_pickle=False) as archive:
            assert np.array_equal(archive["idx"], idx) and np.array_equal(archive["B"][:6], hard[0])
        buf = io.BytesIO()
        np.savez_compressed(buf, idx=idx, start=np.arange(6), class_id=np.arange(6),
                            logits_fixed=logits[0], logits_redrawn=logits[1],
                            fixed=hard[0], redrawn=hard[1])
        with target.open("xb") as f:
            f.write(buf.getbuffer())
        json_new(freeze, dict(dataset=args.dataset, assignment=m, training_seed=s,
                 pair_sources=sources, delivery_sha256=delivery_hashes, prediction_sha256=sha(target),
                 test_label_read_denied=True, stage3_B_hard_predictions_exact=int(6*len(idx)),
                 seconds=time.perf_counter()-tic, peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                 device=torch.cuda.get_device_name(), command=sys.argv))
        print(f"{args.dataset} {m} {s} predictions frozen", flush=True)


def rates(counts):
    """Macro-F1 and UAR from per-class correct, actual and predicted counts."""
    tp, actual, predicted = np.split(counts, 3, axis=-1)
    den = actual + predicted
    f1 = np.divide(2.0*tp, den, out=np.zeros_like(tp, dtype=float), where=den!=0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp, dtype=float), where=actual!=0)
    return np.stack([f1.mean(-1), recall.mean(-1)], axis=-1)


def draw_counts(hard, starts, actor, labels, nactors):
    recording = np.arange(len(labels))
    rows = []
    for indices in starts:
        pred = hard[indices, recording].astype(np.int64)
        encoded = 36*actor + 6*labels + pred
        cm = np.bincount(encoded, minlength=36*nactors).reshape(nactors, 6, 6)
        rows.append(np.concatenate([cm.diagonal(axis1=1,axis2=2), cm.sum(2), cm.sum(1)], axis=-1))
    return np.stack(rows, axis=1)


def score(args):
    import pandas as pd
    tic = time.perf_counter()
    pairs = list(itertools.product(ASSIGNMENTS, SEEDS))
    ds = args.dataset
    target = args.out / ds / "analysis"
    if target.exists():
        raise FileExistsError(target)
    frozen = {}
    for m, s in pairs:
        root = pair_dir(args,m,s)
        receipt = json_read(root / "predictions_frozen.json")
        p = root / "predictions.npz"
        assert (receipt["dataset"],receipt["assignment"],receipt["training_seed"]) == (ds,m,s)
        assert receipt["test_label_read_denied"] and receipt["prediction_sha256"] == sha(p)
        assert receipt["stage3_B_hard_predictions_exact"] == 6*DATASETS[ds]
        frozen[str(p)] = receipt["prediction_sha256"]
    # Only open the scoring key once all nine blinded predictions have been verified.
    s3 = stage(args,"stage3_fixed_mask_assignment")
    ev = stage(args,"stage4_mask_prior_correction") / "evaluation_inputs"
    truth = ev / "truth_final_evaluation_only.csv"
    mask = s3 / "audit" / "test_masks.npz"
    assert sha(mask) == sha(ev / "locked_test_masks.npz")
    truths = pd.read_csv(truth)
    labels = truths.y.to_numpy(dtype=np.int64)
    idx = truths.idx.to_numpy()
    speakers, actor = np.unique(truths.actor, return_inverse=True)
    K = len(speakers)
    assert K == {"CREMA-D":18,"RAVDESS":8}[ds] and len(idx) == DATASETS[ds]
    assert len(np.unique(idx)) == len(idx) and np.array_equal(np.unique(labels), np.arange(6))
    history = pd.read_csv(s3 / "analysis" / "arm_scores.csv")
    historical_B = history.loc[history.arm=="B"].set_index(["assignment","train_seed","panel"])
    with np.load(mask,allow_pickle=False) as panel:
        assert np.array_equal(panel["idx"],idx)
        assignments = {c:np.stack([panel[f"{c}_{j}"] for j in range(n)]) for c,n in PANELS.items()}
    for c, starts in assignments.items():
        assert starts.shape == (PANELS[c],len(idx)) and np.isin(starts,np.arange(6)).all()
        if c == "six":
            assert (starts==np.arange(6)[:,None]).all()
    draws = np.random.default_rng(BOOT_SEED).integers(K,size=(NBOOT,K))
    weights = np.stack([np.bincount(row,minlength=K) for row in draws]).astype(float)
    pair_rows, ci_rows, marginal_rows, views = [], [], [], []
    # Shapes: 9 fit pairs x 2 arms x 2 metrics. Draw aggregation precedes fit aggregation.
    point = {c:np.empty((len(pairs),2,2)) for c in PANELS}
    repl_delta = {c:np.zeros((NBOOT,2)) for c in PANELS}
    for i,(m,s) in enumerate(pairs):
        with np.load(pair_dir(args,m,s)/"predictions.npz", allow_pickle=False) as pr:
            assert np.array_equal(pr["idx"],idx) and np.array_equal(pr["start"],np.arange(6))
            for a, arm in enumerate(("fixed","redrawn")):
                hard = pr[arm]
                assert np.array_equal(hard,pr["logits_"+arm].argmax(-1))
                for c, starts in assignments.items():
                    counts = draw_counts(hard, starts, actor, labels, K)
                    per_view = rates(counts.sum(0))
                    value = per_view.mean(axis=0)
                    point[c][i,a] = value
                    if arm == "fixed":
                        ref = historical_B.loc[(m,s,c),list(METRICS)].to_numpy(float)
                        np.testing.assert_allclose(ref,value,rtol=0,atol=1e-10)
                    for j,v in enumerate(per_view):
                        views.append(dict(dataset=ds,assignment=m,training_seed=s,arm=arm,panel=c,
                                          start_or_draw=j,MacroF1_pct=100*v[0],UAR_pct=100*v[1]))
                    flat = counts.reshape(K,-1).astype(float)
                    for j in range(0,NBOOT,256):
                        block = weights[j:j+256]
                        counts_b = (block @ flat).reshape(len(block),len(starts),18)
                        mean = rates(counts_b).mean(1)
                        repl_delta[c][j:j+len(block)] += (1 if a else -1)*mean/len(pairs)
    for c, arms in point.items():
        delta = 100*(arms[:,1]-arms[:,0])
        for j,metric in enumerate(METRICS):
            lo,hi = np.percentile(100*repl_delta[c][:,j],[2.5,97.5])
            ci_rows.append(dict(dataset=ds,panel=c,metric=metric,fixed_pct=100*arms[:,0,j].mean(),
                           redrawn_pct=100*arms[:,1,j].mean(),redrawn_minus_fixed_pp=delta[:,j].mean(),
                           lo95_pp=lo,hi95_pp=hi,n_positive=int((delta[:,j]>0).sum()),n_pairs=len(pairs)))
            for i,(m,s) in enumerate(pairs):
                pair_rows.append(dict(dataset=ds,panel=c,metric=metric,assignment=m,training_seed=s,
                                 fixed_pct=100*arms[i,0,j],redrawn_pct=100*arms[i,1,j],delta_pp=delta[i,j]))
            grid = delta[:,j].reshape(len(ASSIGNMENTS),len(SEEDS))
            for axis,levels,values in (("assignment",ASSIGNMENTS,grid.mean(1)),("training_seed",SEEDS,grid.mean(0))):
                for level,value in zip(levels, values):
                    marginal_rows.append(dict(dataset=ds,panel=c,metric=metric,axis=axis,level=level,
                                              mean_delta_pp=value,sd_across_marginal_means_pp=values.std(ddof=1)))
    tmp = Path(tempfile.mkdtemp(prefix="analysis_pending_",dir=target.parent))
    csv_new(tmp/"paired_ci.csv",ci_rows)
    csv_new(tmp/"paired_fits.csv",pair_rows)
    csv_new(tmp/"seed_marginals.csv",marginal_rows)
    csv_new(tmp/"per_view.csv",views)
    np.savez_compressed(tmp/"paired_bootstrap.npz",speakers=speakers,weights=weights.astype(np.uint8),
                        **{k:100*v for k,v in repl_delta.items()})
    json_new(tmp/"receipt.json",dict(dataset=ds,n_recordings=len(idx),n_speakers=K,seed=BOOT_SEED,
             resamples=NBOOT,pointwise_95="percentile; conditional on nine fits, assignments and shared test views",
             units="scores in percent; redrawn minus fixed differences in percentage points",
             primary="six-start equal-weight MacroF1, redrawn minus fixed", prior_fixed_arm_scores_replayed=True,
             evaluation_source_hashes={str(p):sha(p) for p in (truth,mask,s3/"analysis"/"arm_scores.csv")},
             frozen_prediction_hashes=frozen,seconds=time.perf_counter()-tic,command=sys.argv))
    tmp.rename(target)
    print(f"{ds} frozen predictions scored in {target}",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("predict","score"))
    p.add_argument("--dataset",required=True,choices=list(DATASETS))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--project",type=Path,default=Path("E:/mer_fusion_project"))
    p.add_argument("--assignment",type=int,choices=ASSIGNMENTS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    args=p.parse_args()
    args.project=args.project.resolve(strict=True)
    args.out=args.out.resolve(strict=True)
    if args.action=="predict":
        pairs = list(itertools.product((args.assignment,) if args.assignment else ASSIGNMENTS,
                                       (args.seed,) if args.seed else SEEDS))
        predict(args,pairs)
    else:
        if args.assignment or args.seed:
            p.error("Scoring requires all nine frozen predictions")
        score(args)
