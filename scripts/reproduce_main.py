"""Recompute the matched-deletion (M0 minus B0) Macro-F1 results from speaker counts."""
import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments" if (ROOT / "experiments/protocol_lock.json").is_file() else ROOT
SEEDS = (20260929, 20260930, 20261001)
PANELS = {"CREMA-D": (18, 1456), "RAVDESS": (8, 352), "EmotionTalk": (6, 3543)}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as data:
        return list(csv.DictReader(data))


def historical_result(corpus, condition):
    if corpus == "EmotionTalk":
        folder = EXPERIMENTS / "emotiontalk_external_replication/results"
        result, = (r for r in rows(folder / "summary.csv") if r["comparison"] == "M0-B0")
        seeds = {int(r["seed"]): float(r["Macro_F1_or_difference"]) for r in rows(folder / "by_seed.csv")
                 if r["metric_or_contrast"] == "M0-B0"}
        return ([seeds[s] for s in SEEDS], float(result["mean_Macro_F1_or_difference"]),
                float(result["lower95"]), float(result["upper95"]))
    folder = EXPERIMENTS / "stage2_train_access"
    if corpus == "RAVDESS":
        folder = folder / "ravdess_locked"
    result, = (r for r in rows(folder / "analysis/paired.csv") if
               (r["type"], r["model"], r["reference"], r["condition"], r["ref_condition"], r["metric"])
               == ("dose_matched", "M0", "B0", condition, condition, "MacroF1"))
    return ([float(result[str(s)]) for s in SEEDS], float(result["delta"]),
            float(result["lo"]), float(result["hi"]))


def speaker_terms(raw, n_speakers):
    """Reduce each 6x6 matrix to true positive counts and true/predicted supports."""
    if len(raw) != n_speakers:
        raise ValueError("Incorrect number of speaker clusters")
    terms = []
    for speaker in raw:
        if len(speaker) != len(SEEDS) or any(len(draws) != 8 for draws in speaker):
            raise ValueError("Expected three training seeds and eight mask draws")
        observations = []
        for draws in speaker:
            for cm in draws:
                if len(cm) != 6 or any(len(row) != 6 for row in cm):
                    raise ValueError("Expected a six-class confusion matrix")
                if any(type(x) is not int or x < 0 for row in cm for x in row):
                    raise ValueError("Confusion counts must be nonnegative integers")
                support = [sum(row) for row in cm]
                if observations and support != observations[0][2]:
                    raise ValueError("The speaker's true-label support changed across evaluations")
                observations.append(([cm[i][i] for i in range(6)], list(map(sum, zip(*cm))), support))
        terms.append(observations)
    return terms


def point(terms):
    draw_scores = []
    for panel in zip(*terms):
        tp, pred, true = ([sum(values) for values in zip(*part)] for part in zip(*panel))
        draw_scores.append(mean(2 * a / (b + c) if b + c else 0 for a, b, c in zip(tp, pred, true)))
    return [mean(draw_scores[start:start + 8]) for start in range(0, len(draw_scores), 8)]


def paired_interval(arms):
    import numpy as np

    n = len(arms[0])
    # This is the original cluster ordering and PCG64 sampling protocol in all three studies.
    sampled = np.random.default_rng(424242).integers(0, n, size=(10000, n))
    weights = (sampled[:, :, None] == np.arange(n)).sum(axis=1)
    results = []
    for terms in arms:
        # n_speakers x 24 panels x 3 counts (TP, predicted, true) x 6 classes.
        cells = np.asarray(terms)
        numerator = (2 * cells[:, :, 0]).reshape(n, -1)
        denominator = (cells[:, :, 1] + cells[:, :, 2]).reshape(n, -1)
        arm_scores = []
        for w in np.array_split(weights, 40):
            den = w @ denominator
            f1 = np.divide(w @ numerator, den, out=np.zeros_like(den, dtype=float), where=den > 0)
            arm_scores.extend(f1.mean(axis=1))
        results.append(np.asarray(arm_scores))
    return np.quantile(results[0] - results[1], [.025, .975]).tolist()


def check_close(actual, reference, label):
    if len(actual) != len(reference) or not all(
        math.isclose(x, y, rel_tol=0, abs_tol=1e-10) for x, y in zip(actual, reference)
    ):
        raise ValueError(f"{label}: recalculated {actual}, expected {reference}")


def calculate(bootstrap):
    with gzip.open(ROOT / "results/reproducibility/speaker_confusions.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    if tuple(data["seeds"]) != SEEDS or data["classes"] != ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]:
        raise ValueError("Unexpected seed or class order")
    output = []
    for corpus, (n, n_recordings) in PANELS.items():
        conditions = ("reverse",) if corpus == "EmotionTalk" else ("reverse", "keep")
        first_support = None
        for condition in conditions:
            counts = data["counts"][corpus][condition]
            arms = [speaker_terms(counts[method], n) for method in ("M0", "B0")]
            for arm in arms:
                support = [cluster[0][2] for cluster in arm]
                if sum(map(sum, support)) != n_recordings or (first_support is not None and support != first_support):
                    raise ValueError(f"{corpus}: unmatched recordings or speaker support")
                first_support = support
            deltas = [a - b for a, b in zip(point(arms[0]), point(arms[1]))]
            means = mean(deltas)
            historical_seeds, historical_mean, lo, hi = historical_result(corpus, condition)
            check_close(deltas + [means], historical_seeds + [historical_mean], f"{corpus} {condition} point")
            if bootstrap:
                interval = paired_interval(arms)
                check_close(interval, [lo, hi], f"{corpus} {condition} CI")
                lo, hi = interval
            output.append([corpus, condition, n, n_recordings, *[f"{100*v:.8f}" for v in (*deltas, means, lo, hi)],
                           "recomputed" if bootstrap else "historical_table"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true",
                        help="Also recalculate 10,000 paired speaker draws (NumPy required).")
    parser.add_argument("--output", type=Path, help="Write CSV to this path; the default is stdout.")
    args = parser.parse_args()
    try:
        output = calculate(args.bootstrap)
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        parser.exit(2, "--bootstrap requires NumPy. Install NumPy, or omit --bootstrap for a standard-library run.\n")
    header = ["corpus", "condition", "speakers", "recordings", *[f"seed_{s}_pp" for s in SEEDS],
              "mean_delta_pp", "ci95_low_pp", "ci95_high_pp", "ci_source"]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([header, *output])
    else:
        csv.writer(sys.stdout, lineterminator="\n").writerows([header, *output])


if __name__ == "__main__":
    main()
