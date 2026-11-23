"""Read-only post hoc CREMA-D sensitivity check. Both predictors were frozen in stage 3."""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_votes(ratings_dir, clips):
    """Official query type 3 denotes simultaneous face and voice."""
    columns = ["A", "D", "F", "H", "N", "S"]
    votes = pd.read_csv(ratings_dir / "tabulatedVotes.csv", index_col=0)
    rows = votes.loc[votes.index.to_numpy() // 100000 == 3].set_index("fileName", verify_integrity=True)
    summary = pd.read_csv(ratings_dir / "summaryTable.csv").set_index("FileName", verify_integrity=True)
    observed = rows.loc[clips, columns].to_numpy(dtype=np.int64)
    n = observed.sum(1)
    assert (observed >= 0).all() and (n > 0).all()
    assert np.array_equal(n, rows.loc[clips, "numResponses"].to_numpy())
    # Check modality, IDs, ordering and tied winners against the second official file.
    for counts, winner in zip(observed, summary.loc[clips, "MultiModalVote"]):
        assert set(np.array(columns)[counts == counts.max()]) == set(winner.split(":"))
    return observed / n[:, None], n


def run(project, cremad, out):
    out.mkdir(parents=True, exist_ok=True)
    s3 = project / "stage3_fixed_mask_assignment"
    s4 = project / "stage4_mask_prior_correction"
    base = s3 / "CREMA-D"
    source = json.loads((s4 / "source_sha256.json").read_text(encoding="utf-8"))
    protocol = json.loads((s3 / "protocol.json").read_text(encoding="utf-8"))
    pairs = list(product(protocol["assignment_seeds"], protocol["training_seeds"]))
    assert len(pairs) == 9
    design = dict(
        status="Post hoc after stages 1–8. Exploratory evaluation of archived predictions.",
        dataset="All 1,456 CREMA-D main-test clips; no filters on human agreement or ties.",
        comparison="Stage 3 permanent class-independent B minus class-related A, original MLPs.",
        measure="Fraction of clean audiovisual crowd votes assigned to the predicted class; six starts, then nine paired models, equally weighted; clips equally weighted.",
        uncertainty="Paired speaker percentile interval using the 10,000 historical cluster draws. Conditional on models, fixed six starts and recorded panel of human judgments.",
        study_code_sha256=sha(Path(__file__)),
        time_utc=datetime.now(timezone.utc).isoformat(),
    )
    write_json(out / "analysis_scope.json", design)
    split_path = base / "audit/split.csv"
    assert sha(split_path) == source[str(split_path)]
    split = pd.read_csv(split_path)
    assert split["idx"].is_unique and split["clip"].is_unique and split.groupby("actor").split.nunique().max() == 1
    test = split[split.split == "test"].copy()
    n = len(test)
    speakers, groups = np.unique(test.actor, return_inverse=True)
    assert n == 1456 and len(speakers) == 18
    ratings_dir = cremad / "processedResults"
    support, votes_per_clip = load_votes(ratings_dir, test["clip"])
    bootstrap_path = s4 / "CREMA-D/analysis/cluster_draws.npz"
    with np.load(bootstrap_path, allow_pickle=False) as data:
        assert np.array_equal(data["actors"], speakers)
        draws = data["multiplicities"].astype(float)
        assert draws.shape == (10000, 18) and (draws.sum(1) == len(speakers)).all()
    expected_draws = np.random.default_rng(424242).integers(18, size=(10000,18))
    assert np.array_equal(draws, np.stack([np.bincount(row, minlength=18) for row in expected_draws]))
    denominator = draws @ np.bincount(groups)
    rows, clip_series = [], []
    references = [split_path, s3 / "common.py", s3 / "protocol.json", bootstrap_path, cremad / "summarizeVotes.r",
                  ratings_dir / "summaryTable.csv", ratings_dir / "tabulatedVotes.csv", s4 / "source_sha256.json"]
    def summarize(mask, train, scores):
        delta = scores[1] - scores[0]
        cluster_sums = np.bincount(groups, weights=delta)
        lower, upper = np.quantile(draws @ cluster_sums / denominator, [0.025, 0.975])
        return dict(mask=mask, training=train, A_percent=100*scores[0].mean(), B_percent=100*scores[1].mean(),
                    B_minus_A_pp=100*delta.mean(), paired_low_pp=100*lower, paired_high_pp=100*upper)

    for m, t in pairs:
        p = base / f"predictions/{m}_{t}/predictions.npz"
        assert sha(p) == source[str(p)]
        references.append(p)
        with np.load(p, allow_pickle=False) as z:
            assert np.array_equal(z["idx"], test.idx.to_numpy())
            scores = []
            for arm in ("A", "B"):
                all_pred = z[arm]
                assert all_pred.shape == (7, n) and (all_pred >= 0).all() and (all_pred < 6).all()
                # The seventh row is the complete-input condition. Only the six real gaps are evaluated.
                scores.append(support[np.arange(n)[None, :], all_pred[:6]].mean(axis=0))
        series = np.stack(scores)
        rows.append(summarize(m, t, series))
        clip_series.append(series)
    pooled = np.mean(clip_series, axis=0)
    joint = summarize("all_equal", "all_equal", pooled)
    assert np.isclose(joint["B_minus_A_pp"], np.mean([r["B_minus_A_pp"] for r in rows]))
    pd.DataFrame([joint, *rows]).to_csv(out / "human_vote_support.csv", index=False, mode="x", encoding="utf-8-sig")
    write_json(out / "audit.json", dict(n=n, n_speakers=len(speakers), votes_per_clip_range=[int(votes_per_clip.min()), int(votes_per_clip.max())],
               tied_av_pluralities=int(((support == support.max(1, keepdims=True)).sum(1) > 1).sum()),
               positive_pairs=int(sum(row["B_minus_A_pp"] > 0 for row in rows)), python=platform.python_version(),
               command=[sys.executable, *sys.argv], numpy=np.__version__, pandas=pd.__version__,
               inputs_sha256={str(p):sha(p) for p in references}))
    print(json.dumps(joint, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--cremad", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="New or empty result location")
    args = ap.parse_args()
    run(args.project.resolve(), args.cremad.resolve(), args.out.resolve())
