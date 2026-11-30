"""Score the frozen 2x2 gap-policy experiment. All scores are in percent and differences in points."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ASSIGNMENTS = (731035, 731036, 731037)
SEEDS = (20260929, 20260930, 20261001)
PAIRS = list(itertools.product(ASSIGNMENTS, SEEDS))
COHORTS = {"CREMA-D": (1456, 18), "RAVDESS": (352, 8)}
VIEWS = {"six": 6, "keep": 8, "unlink": 8, "reverse": 8}
ARMS = ("FC", "FB", "RB", "RC")
METRICS = ("MacroF1", "UAR")
CONTRASTS = {
    "(RC-FC)-(RB-FB)": [-1, 1, -1, 1],
    "RC-FC": [-1, 0, 0, 1],
    "RB-FB": [0, -1, 1, 0],
    "FB-FC": [-1, 1, 0, 0],
    "RB-RC": [0, 0, 1, -1],
}
BOOT_SEED = 424242
NBOOT = 10000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def paired_path(dataset, assignment, seed):
    return Path(dataset) / str(assignment) / str(seed)


def verify_freeze(root):
    """Require the 18 frozen NPZs before opening either corpus's evaluation key."""
    manifest = read_json(root / "all_predictions_frozen.json")
    receipts = {k.replace(chr(92), "/"): v for k, v in manifest["receipts"].items()}
    expected_paths = {(paired_path(ds, m, s) / "predictions_frozen.json").as_posix()
                      for ds in COHORTS for m, s in PAIRS}
    assert expected_paths == receipts.keys()
    for ds, m, s in itertools.product(COHORTS, ASSIGNMENTS, SEEDS):
        d = root / paired_path(ds, m, s)
        p = d / "predictions_frozen.json"
        assert sha(p) == receipts[p.relative_to(root).as_posix()]
        receipt = read_json(p)
        assert (receipt["dataset"], receipt["assignment"], receipt["training_seed"]) == (ds, m, s)
        assert receipt["test_label_read_denied"] is True
        assert receipt["prediction_sha256"] == sha(d / "predictions.npz")


def scorer_from_history(bridge):
    path = bridge / "evaluate_bridge.py"
    lock = read_json(bridge / "evaluation_code_lock.json")
    assert sha(path) == lock["script"]
    spec = importlib.util.spec_from_file_location("archived_bridge_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (mod.BOOT_SEED, mod.NBOOT, mod.METRICS) == (BOOT_SEED, NBOOT, METRICS)
    return mod


def hard_pair(folder, idx):
    with np.load(folder / "predictions.npz", allow_pickle=False) as f:
        assert np.array_equal(f["idx"], idx)
        assert np.array_equal(f["start"], np.arange(6)) and np.array_equal(f["class_id"], np.arange(6))
        fixed, redrawn = f["fixed"], f["redrawn"]
        for arm, pred in (("fixed", fixed), ("redrawn", redrawn)):
            logits = f["logits_" + arm]
            assert logits.shape == (6, len(idx), 6) and np.isfinite(logits).all()
            assert np.array_equal(logits.argmax(-1), pred)
        return fixed, redrawn


def attach_derived(per_panel):
    # Each array contains a point estimate or replicates, per fit, arm and metric.
    per_panel["worst"] = np.minimum.reduce([per_panel[c] for c in ("keep", "unlink", "reverse")])
    per_panel["keep_minus_reverse"] = per_panel["keep"] - per_panel["reverse"]


def score(project, out, ds):
    started = time.perf_counter()
    dest = out / ds / "analysis"
    if dest.exists():
        raise FileExistsError(dest)
    bridge = project / "reviewer_gap_persistence_20261124"
    stage3 = project / "stage3_fixed_mask_assignment" / ds
    locked = project / "stage4_mask_prior_correction" / ds / "evaluation_inputs"
    verify_freeze(out)
    verify_freeze(bridge)
    old = scorer_from_history(bridge)
    src = read_json(bridge / "protocol_lock.json")["historical_sha256"]
    mask = stage3 / "audit" / "test_masks.npz"
    key = locked / "truth_final_evaluation_only.csv"
    assert sha(mask) == src[mask.relative_to(project).as_posix()] == sha(locked / "locked_test_masks.npz")
    assert sha(key) == src[key.relative_to(project).as_posix()]
    truth = pd.read_csv(key)
    idx = truth.idx.to_numpy()
    y = truth.y.to_numpy(dtype=np.int64)
    speakers, actor = np.unique(truth.actor, return_inverse=True)
    n, k = COHORTS[ds]
    assert len(idx) == len(np.unique(idx)) == n and len(speakers) == k
    assert np.array_equal(np.unique(y), np.arange(6))
    with np.load(mask, allow_pickle=False) as f:
        assert np.array_equal(f["idx"], idx)
        panels = {c: np.stack([f[f"{c}_{v}"] for v in range(num)]) for c, num in VIEWS.items()}
    for c, starts in panels.items():
        assert starts.shape == (VIEWS[c], n) and np.isin(starts, np.arange(6)).all()
    assert np.all(panels["six"] == np.arange(6)[:, None])
    history = pd.read_csv(stage3 / "analysis" / "arm_scores.csv").set_index(["assignment", "train_seed", "arm", "panel"])
    draws = np.random.default_rng(BOOT_SEED).integers(k, size=(NBOOT, k))
    weights = np.array([np.bincount(draw, minlength=k) for draw in draws], dtype=np.float64)
    with np.load(bridge / ds / "analysis" / "paired_bootstrap.npz", allow_pickle=False) as hist_boot:
        assert np.array_equal(weights, hist_boot["weights"]) and np.array_equal(speakers, hist_boot["speakers"])

    views, indiv, summaries, marginals, arm_scores = [], [], [], [], []
    panel_keys = [*VIEWS, "worst", "keep_minus_reverse"]
    per_pair = {c: np.empty((len(PAIRS), len(ARMS), 2)) for c in panel_keys}
    boot_means = {c: np.zeros((NBOOT, len(ARMS), 2)) for c in panel_keys}
    for i, (m, s) in enumerate(PAIRS):
        rel = paired_path(ds, m, s)
        pred_source = stage3 / "predictions" / f"{m}_{s}" / "predictions.npz"
        assert sha(pred_source) == src[pred_source.relative_to(project).as_posix()]
        with np.load(pred_source, allow_pickle=False) as f:
            assert np.array_equal(f["idx"], idx)
            fc_hist, fb_hist = f["A"][:6], f["B"][:6]
        fc, rc = hard_pair(out / rel, idx)
        fb, rb = hard_pair(bridge / rel, idx)
        assert np.array_equal(fc_hist, fc) and np.array_equal(fb_hist, fb)
        for j, (arm, pred) in enumerate(zip(ARMS, (fc, fb, rb, rc))):
            scores, replicates = {}, {}
            for c, starts in panels.items():
                counts = old.draw_counts(pred, starts, actor, y, k)
                start_scores = 100.0 * old.rates(counts.sum(0))
                scores[c] = start_scores.mean(0)
                if arm in ("FC", "FB"):
                    ref = history.loc[(m, s, {"FC": "A", "FB": "B"}[arm], c), list(METRICS)].to_numpy(float)
                    np.testing.assert_allclose(scores[c], 100 * ref, rtol=0, atol=1e-8)
                for v, (f1, uar) in enumerate(start_scores):
                    views.append(dict(dataset=ds, assignment=m, training_seed=s, arm=arm, panel=c,
                                      start_or_draw=v, MacroF1_pct=f1, UAR_pct=uar))
                # A block keeps the simultaneous speaker draws intact across all views and arms.
                flat = counts.reshape(k, -1).astype(float)
                arr = np.empty((NBOOT, 2))
                for b in range(0, NBOOT, 256):
                    w = weights[b:b + 256]
                    arr[b:b + len(w)] = 100.0 * old.rates((w @ flat).reshape(len(w), len(starts), 18)).mean(1)
                replicates[c] = arr
            attach_derived(scores)
            attach_derived(replicates)
            for c in panel_keys:
                per_pair[c][i, j] = scores[c]
                boot_means[c][:, j] += replicates[c] / len(PAIRS)
        print(f"{ds} scored {m}/{s}", flush=True)
    assert all(np.isfinite(array).all() for array in [*per_pair.values(), *boot_means.values()])
    for c in panel_keys:
        for t, metric in enumerate(METRICS):
            mat, reps = per_pair[c][:, :, t], boot_means[c][:, :, t]
            for j, arm in enumerate(ARMS):
                lo, hi = np.percentile(reps[:, j], (2.5, 97.5))
                arm_scores.append(dict(dataset=ds, panel=c, metric=metric, arm=arm,
                                       score_pct=mat[:, j].mean(), lo95_pct=lo, hi95_pct=hi))
            for name, coeffs in CONTRASTS.items():
                delta = mat @ coeffs
                lo, hi = np.percentile(reps @ coeffs, (2.5, 97.5))
                base = dict(dataset=ds, panel=c, metric=metric, contrast=name)
                primary = c == "six" and metric == "MacroF1" and name == "(RC-FC)-(RB-FB)"
                summaries.append(dict(**base, analysis_role="primary" if primary else "secondary_exploratory",
                                      delta_pp=delta.mean(), lo95_pp=lo, hi95_pp=hi,
                                      positive=int((delta > 0).sum()), n_pairs=len(delta),
                                      min_pair_pp=delta.min(), max_pair_pp=delta.max()))
                for i, (m, s) in enumerate(PAIRS):
                    indiv.append(dict(**base, assignment=m, training_seed=s, delta_pp=delta[i],
                                      **{a+"_pct": mat[i, j] for j, a in enumerate(ARMS)}))
                grid = delta.reshape(len(ASSIGNMENTS), len(SEEDS))
                for axis, levels, vals in (("assignment", ASSIGNMENTS, grid.mean(1)),
                                           ("training", SEEDS, grid.mean(0))):
                    for level, val in zip(levels, vals):
                        marginals.append(dict(**base, axis=axis, level=level, mean_delta_pp=val,
                                              sd_across_level_means_pp=vals.std(ddof=1)))
    stats = pd.DataFrame(summaries).set_index(["contrast", "panel", "metric"])
    old_rb = pd.read_csv(bridge / ds / "analysis" / "paired_ci.csv")
    for row in old_rb.itertuples():
        data = stats.loc[("RB-FB", row.panel, row.metric), ["delta_pp","lo95_pp","hi95_pp"]].to_numpy(float)
        np.testing.assert_allclose(data, [row.redrawn_minus_fixed_pp, row.lo95_pp, row.hi95_pp], rtol=0, atol=1e-8)
    old_fb = pd.read_csv(stage3 / "analysis" / "paired_ci.csv")
    for row in old_fb.query("comparison == 'B-A' and panel != 'complete'").itertuples():
        c = "keep_minus_reverse" if row.panel == "drop" else row.panel
        data = stats.loc[("FB-FC", c, row.metric), ["delta_pp","lo95_pp","hi95_pp"]].to_numpy(float)
        np.testing.assert_allclose(data, 100*np.array([row.delta, row.lo, row.hi]), rtol=0, atol=1e-8)
    temp = Path(tempfile.mkdtemp(dir=dest.parent, prefix="analysis_pending_"))
    for fname, rows in (("paired_ci", summaries), ("paired_fits", indiv), ("arm_scores", arm_scores),
                        ("per_view", views), ("seed_marginals", marginals)):
        pd.DataFrame(rows).to_csv(temp / (fname + ".csv"), index=False)
    np.savez_compressed(temp / "paired_bootstrap.npz", speakers=speakers, weights=weights.astype(np.uint8),
                        arms=np.array(ARMS), metrics=np.array(METRICS), **boot_means)
    receipt = dict(dataset=ds, test_recordings=n, test_speakers=k, resamples=NBOOT, bootstrap_seed=BOOT_SEED,
                   pairs=len(PAIRS), primary="six-start equal-weight MacroF1 (RC-FC)-(RB-FB)",
                   intervals="pointwise paired percentile; conditional on fitted heads, training and test schedules",
                   reduction="metric within each draw/start then average within fit; equal weight per fit",
                   historical_replay="Stage3 FC/FB predictions exact and scores verified on all four panels; "
                                     "FB-FC and existing RB-FB point estimates and interval endpoints reproduced",
                   hashes={str(p):sha(p) for p in (out / "all_predictions_frozen.json", bridge / "all_predictions_frozen.json",
                                                      key, mask, bridge / "evaluate_bridge.py", Path(__file__))},
                   command=sys.argv, seconds=time.perf_counter()-started, scoring_device="CPU")
    (temp / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    temp.rename(dest)
    print(f"{ds} wrote verified scores to {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(COHORTS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("E:/mer_fusion_project"))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        score(args.project.resolve(strict=True), args.out.resolve(strict=True), args.dataset)
