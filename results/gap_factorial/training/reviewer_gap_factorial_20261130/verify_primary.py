"""Independently verify every balanced-panel primary contrast, including all bootstrap draws."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hard_from_frozen(folder, receipt_digest, idx):
    receipt = folder / "predictions_frozen.json"
    assert digest(receipt) == receipt_digest
    path = folder / "predictions.npz"
    meta = read(receipt)
    assert meta["test_label_read_denied"] and meta["prediction_sha256"] == digest(path)
    with np.load(path, allow_pickle=False) as f:
        assert np.array_equal(f["idx"], idx) and np.array_equal(f["start"], np.arange(6))
        return f["fixed"], f["redrawn"]


def sklearn_balanced(y, pred, weights=None):
    per_start = [f1_score(y, p, labels=np.arange(6), average="macro", zero_division=0, sample_weight=weights)
                 for p in pred]
    return np.mean(per_start) * 100


def independently_bootstrap(y, pred, speaker, weights):
    # Separate TP/FP/FN definitions based on Boolean events, disjoint for each class.
    k = weights.shape[1]
    truth = y[None, :, None] == np.arange(6)
    decided = pred[:, :, None] == np.arange(6)
    events = np.stack([truth & decided, ~truth & decided, truth & ~decided], axis=3)
    by_speaker = np.stack([events[:, speaker == j, :, :].sum(axis=1) for j in range(k)])
    counts = (weights @ by_speaker.reshape(k, -1)).reshape(len(weights), 6, 6, 3)
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denominator = 2 * tp + fp + fn
    by_start_class = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
    return by_start_class.mean(axis=(1, 2)) * 100


def corpus(project, out, dataset):
    bridge = project / "reviewer_gap_persistence_20261124"
    a = out / dataset / "analysis"
    score_receipt = read(a / "receipt.json")
    assert score_receipt["resamples"] == 10000 and score_receipt["bootstrap_seed"] == 424242
    def receipts(root):
        return {p.replace(chr(92), "/"): h for p,h in read(root / "all_predictions_frozen.json")["receipts"].items()}
    frozen_rc, frozen_rb = receipts(out), receipts(bridge)
    assert len(frozen_rc) == len(frozen_rb) == 18
    csvpath = project / "stage4_mask_prior_correction" / dataset / "evaluation_inputs/truth_final_evaluation_only.csv"
    key = pd.read_csv(csvpath)
    ids, labels = key.idx.to_numpy(), key.y.to_numpy()
    speakers, code = np.unique(key.actor, return_inverse=True)
    k = len(speakers)
    assert (len(ids), k) == {"CREMA-D": (1456, 18), "RAVDESS": (352, 8)}[dataset]
    speaker_indices = np.random.default_rng(424242).integers(k, size=(10000, k))
    weights = (speaker_indices[:, :, None] == np.arange(k)).sum(axis=1)
    coeff = np.array([[-1, 1, -1, 1.0]]).T
    with np.load(a / "paired_bootstrap.npz", allow_pickle=False) as summary:
        assert list(summary["arms"]) == ["FC", "FB", "RB", "RC"] and summary["metrics"][0] == "MacroF1"
        assert np.array_equal(weights, summary["weights"]) and np.array_equal(speakers, summary["speakers"])
        archive_difference = (summary["six"][:, :, 0] @ coeff).ravel()
    target = "(RC-FC)-(RB-FB)"
    per = pd.read_csv(a / "paired_fits.csv")
    per = per[(per.panel == "six") & (per.metric == "MacroF1") & (per.contrast == target)].set_index(["assignment","training_seed"])
    assert len(per) == 9 and per.index.is_unique
    aggregate = pd.read_csv(a / "paired_ci.csv")
    agg = aggregate.loc[aggregate.analysis_role == "primary"].iloc[0]
    assert (agg.contrast, agg.panel, agg.metric) == (target, "six", "MacroF1")
    boot = np.zeros(10000)
    paired, check_single_draw = [], []
    for i,(m,s) in enumerate(itertools.product((731035,731036,731037),(20260929,20260930,20261001))):
        relative = Path(dataset) / str(m) / str(s)
        receipt_key = (relative / "predictions_frozen.json").as_posix()
        fc, rc = hard_from_frozen(out / relative, frozen_rc[receipt_key], ids)
        fb, rb = hard_from_frozen(bridge / relative, frozen_rb[receipt_key], ids)
        models = [fc, fb, rb, rc]
        point = np.array([sklearn_balanced(labels,p) for p in models])
        saved = per.loc[(m,s), ["FC_pct", "FB_pct", "RB_pct", "RC_pct"]].to_numpy(float)
        np.testing.assert_allclose(point,saved,rtol=0,atol=1e-9)
        delta = float((point @ coeff).item())
        paired.append(delta)
        assert abs(per.loc[(m,s),"delta_pp"] - delta) < 1e-9
        replicate = np.column_stack([independently_bootstrap(labels,p,code,weights) for p in models])
        # Explicit sklearn sample weights for a pre-fixed independent check for every fitted head.
        j = [0, 114, 417, 1234, 4321, 5678, 6543, 9000, 9999][i]
        direct = np.array([sklearn_balanced(labels,p,weights[j,code]) for p in models])
        check_single_draw.append(float(np.abs(direct-replicate[j]).max()))
        boot += (replicate @ coeff).ravel() / 9
    np.testing.assert_allclose(boot, archive_difference, rtol=0, atol=1e-9)
    assert max(check_single_draw) < 1e-9
    actual = np.r_[np.mean(paired), np.quantile(boot,[.025,.975])]
    reported = np.array([agg.delta_pp, agg.lo95_pp, agg.hi95_pp])
    np.testing.assert_allclose(actual, reported, atol=1e-9, rtol=0)
    return dict(dataset=dataset, pair_interactions_pp=paired, expected_all_pairs=9,
                point_low_high_pp=actual.tolist(), bootstrap_draws=10000,
                max_abs_all_draws_vs_report_pp=float(np.abs(boot-archive_difference).max()),
                max_abs_sklearn_weighted_checks_pp=max(check_single_draw),
                max_abs_mean_and_interval_vs_report_pp=float(np.abs(actual-reported).max()),
                code_sha256=digest(Path(__file__)), scoring_receipt_sha256=digest(a/"receipt.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path("E:/mer_fusion_project"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save", type=Path, help="New JSON receipt. Existing files are never overwritten.")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        result = [corpus(args.project,args.out,ds) for ds in ("CREMA-D", "RAVDESS")]
    print(json.dumps(result, indent=2))
    if args.save:
        with args.save.open("x",encoding="utf-8") as f:
            json.dump(dict(command=sys.argv, verified=result),f,indent=2,allow_nan=False)
