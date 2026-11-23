"""Recompute training-position exposures for the deletion-matched M0 and B0 arms."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

import numpy as np


REPO = Path(__file__).resolve().parents[2]
CORPORA = ("CREMA-D", "RAVDESS", "EmotionTalk")
SEEDS = (20260929, 20260930, 20261001)
ARMS = ("M0", "B0")
SCHEDULE = 24
WINDOWS = ("common_checkpoint", "selected_checkpoint", "full_schedule")
SLOTS = np.arange(8)
DELETED = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little").astype(bool)
METRICS = ("mean_unique", "pct_all8", "mean_visible_per_record", "mean_initial_gap_seen")
BY_SEED_KEY = ("corpus", "seed", "arm", "window", "epochs", "n")
BY_POSITION = ("position", "mean_times", "median_times", "pct_ever", "p10_times", "p90_times")
PAIR_METRICS = ("mean_delta_unique", "mean_delta_total_presentations", "mean_delta_initial_gap_seen",
                "pct_more_unique", "pct_equal_unique", "pct_fewer_unique", "n_cumulative_dose_mismatch")
RECORD_FIELDS = ("corpus", "recording", "seed", "arm", "window", "epochs", "initial_start",
                 *(f"p{i}" for i in range(1, 9)), "distinct_positions", "total_presentations",
                 "initial_gap_positions_seen")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percent(boolean_array):
    return 100.0 * np.count_nonzero(boolean_array) / boolean_array.size


def csv_writer(stack, folder, name, header):
    path = folder / name
    if path.suffix == ".gz":
        raw = stack.enter_context(path.open("wb"))
        compressed = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0))
        out = stack.enter_context(io.TextIOWrapper(compressed, newline="", encoding="utf-8"))
    else:
        out = stack.enter_context(path.open("w", newline="", encoding="utf-8"))
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    return writer


def replay(initial, seed, epoch_index, budget):
    # Draws are indexed by original training row order; the minibatch permutation
    # is downstream and visits every row exactly once.
    gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch_index, 957])))
    redraw = gen.integers(0, 6, len(initial))
    append_one = gen.random(len(initial)) < budget
    priorities = gen.random((len(initial), 8))
    masks = {}
    for arm, starts in (("M0", redraw), ("B0", initial)):
        blocked = (starts[:, None] <= SLOTS) & (SLOTS < starts[:, None] + 3)
        extra = np.where(blocked, -1.0, priorities).argmax(axis=1)
        blocked[np.flatnonzero(append_one), extra[append_one]] = True
        masks[arm] = np.packbits(blocked, axis=1, bitorder="little")[:, 0]
    return masks


def record_measures(counts, initial_gap):
    seen = counts > 0
    return seen.sum(axis=1), counts.sum(axis=1), (seen & initial_gap).sum(axis=1)


def arm_means(measures):
    distinct, presentations, initially_missing_seen = measures
    return (distinct.mean(), percent(distinct == 8), presentations.mean(), initially_missing_seen.mean())


def process_seed(corpus, run, initial, initial_gap, banks, writers, runs):
    n = len(initial)
    seed = run["seed"]
    budget = run["budget"]
    selected = run["selected_epochs"]
    require(run["epochs"] == SCHEDULE and all(1 <= selected[a] <= SCHEDULE for a in ARMS),
            f"{corpus} {seed}: invalid training horizon")
    require(0 <= budget <= 1, f"{corpus} {seed}: invalid extra mask budget")
    counts = {arm: np.zeros((n, 8), dtype=np.uint8) for arm in ARMS}
    windows = {
        "common_checkpoint": dict.fromkeys(ARMS, min(selected[a] for a in ARMS)),
        "selected_checkpoint": selected,
        "full_schedule": dict.fromkeys(ARMS, SCHEDULE),
    }
    snapshots = {arm: {} for arm in ARMS}
    for t in range(SCHEDULE):
        repacked = replay(initial, seed, t, budget)
        shown = {}
        for arm in ARMS:
            expected = banks[arm][t]
            require(np.array_equal(repacked[arm], expected),
                    f"{corpus} {seed} {arm} epoch {t+1}: replay differs from historical mask bank")
            shown[arm] = ~DELETED[expected]
        require(not np.any(shown["B0"] & initial_gap),
                f"{corpus} {seed} epoch {t+1}: original gap exposed in restricted arm")
        require(np.array_equal(shown["M0"].sum(axis=1), shown["B0"].sum(axis=1)),
                f"{corpus} {seed} epoch {t+1}: per-recording deletion counts differ")
        for arm in ARMS:
            counts[arm] += shown[arm]
            epoch = t + 1
            if epoch in {v[arm] for v in windows.values()}:
                snapshots[arm][epoch] = counts[arm].copy()
            writers["curve"].writerow((corpus, seed, arm, epoch, n,
                                       *arm_means(record_measures(counts[arm], initial_gap))))

    aliases = [f"T{i+1:05d}" for i in range(n)]
    for window in WINDOWS:
        measures = {}
        for arm in ARMS:
            epochs = windows[window][arm]
            snapshot = snapshots[arm][epochs]
            measures[arm] = record_measures(snapshot, initial_gap)
            averages = arm_means(measures[arm])
            key = (corpus, seed, arm, window, epochs, n)
            writers["seed"].writerow((*key, *averages))
            runs.setdefault((corpus, arm, window), []).append((epochs, *averages))
            # Quantiles use NumPy's default linear interpolation between observations.
            low, center, high = np.quantile(snapshot, [0.1, 0.5, 0.9], axis=0)
            for pos in range(8):
                writers["position"].writerow((*key, pos+1, snapshot[:, pos].mean(), center[pos],
                                               percent(snapshot[:, pos] > 0), low[pos], high[pos]))
            for i, (unique, total, recovered) in enumerate(zip(*measures[arm])):
                writers["record"].writerow((corpus, aliases[i], seed, arm, window, epochs, int(initial[i])+1,
                                             *snapshot[i], unique, total, recovered))
        # Cast to signed integers before subtracting nonnegative counts.
        m = np.asarray(measures["M0"], dtype=np.int64)
        b = np.asarray(measures["B0"], dtype=np.int64)
        delta, dose_delta, inside_delta = m - b
        n_mismatch = int(np.count_nonzero(dose_delta))
        if window != "selected_checkpoint" or selected["M0"] == selected["B0"]:
            require(n_mismatch == 0, f"{corpus} {seed} {window}: cumulative visible dose differs")
        writers["paired"].writerow((corpus, seed, window, n, windows[window]["M0"], windows[window]["B0"],
                                    delta.mean(), dose_delta.mean(), inside_delta.mean(),
                                    percent(delta > 0), percent(delta == 0), percent(delta < 0), n_mismatch))


def calculate(inputs, folder):
    evidence_path = inputs / "evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    meta = evidence["corpora"]
    require(set(meta) == set(CORPORA), "Expected the three locked corpora")
    runs, receipts = {}, {}
    with ExitStack() as stack:
        writers = {
            "record": csv_writer(stack, folder, "recording_counts.csv.gz", RECORD_FIELDS),
            "seed": csv_writer(stack, folder, "by_seed.csv", (*BY_SEED_KEY, *METRICS)),
            "position": csv_writer(stack, folder, "by_position.csv", (*BY_SEED_KEY, *BY_POSITION)),
            "curve": csv_writer(stack, folder, "coverage_curve.csv",
                                ("corpus", "seed", "arm", "epoch", "n", *METRICS)),
            "paired": csv_writer(stack, folder, "paired.csv",
                                 ("corpus", "seed", "window", "n", "epochs_M0", "epochs_B0", *PAIR_METRICS)),
        }
        summary = csv_writer(stack, folder, "summary.csv",
                             ("corpus", "arm", "window", "n", "seeds", "mean_epochs", *METRICS))
        for corpus in CORPORA:
            n = meta[corpus]["n"]
            training = meta[corpus]["seeds"]
            require(n > 0 and tuple(x["seed"] for x in training) == SEEDS, f"{corpus}: unexpected rows or seeds")
            path = inputs / (corpus + ".npz")
            bank_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            require(bank_digest == meta[corpus]["output_sha256"], f"{corpus}: input bank hash differs from evidence.json")
            with np.load(path, allow_pickle=False) as pack:
                require(set(pack.files) == {"initial_start", "B0_final", "M0_final"}, f"{corpus}: unexpected keys")
                initial = pack["initial_start"]
                banks = {arm: pack[arm + "_final"] for arm in ARMS}
            require(initial.dtype == np.uint8 and initial.shape == (n,) and np.all(initial < 6),
                    f"{corpus}: expected N legal zero-based initial starts")
            for arm, bank in banks.items():
                require(bank.shape == (len(SEEDS), SCHEDULE, n) and bank.dtype == np.uint8,
                        f"{corpus} {arm}: expected packed bytes indexed by seed, epoch, training row")
            initial_gap = (SLOTS >= initial[:, None]) & (SLOTS < initial[:, None] + 3)
            for i, run in enumerate(training):
                process_seed(corpus, run, initial, initial_gap, {a: banks[a][i] for a in ARMS}, writers, runs)
            pair_epochs = n * len(SEEDS) * SCHEDULE
            receipts[corpus] = {
                "train_recordings": n, "paired_recording_epochs_validated": pair_epochs,
                "final_mask_bytes_replayed_and_verified": pair_epochs * len(ARMS),
                "recording_window_arm_seed_rows": n * len(WINDOWS) * len(ARMS) * len(SEEDS),
                "input_npz_sha256": bank_digest,
            }
            for arm in ARMS:
                for window in WINDOWS:
                    values = runs[corpus, arm, window]
                    summary.writerow((corpus, arm, window, n, len(values), *(mean(x) for x in zip(*values))))
    checks = {
        "definition": "One visible model-input position for a recording in an epoch of the selected training recipe.",
        "historical_records": "Historical fit records establish validation-selected checkpoint and model identity. "
                              "The historical trainer regenerated final mask banks after fitting.",
        "replay": "Independent PCG64 replay verified every deposited final mask byte. "
                  "There is no per-minibatch forward-input trace in this release.",
        "checks": ["Legal mask starts and byte shapes", "Independent replay equality for both arms",
                   "B0 original gap hidden at every epoch", "Per-recording matched deletion each epoch",
                   "Equal cumulative dose for equal horizons"],
        "evidence_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        "corpora": receipts,
        "total_paired_recording_epochs": sum(r["paired_recording_epochs_validated"] for r in receipts.values()),
        "total_final_mask_bytes_verified": sum(r["final_mask_bytes_replayed_and_verified"] for r in receipts.values()),
        "total_recording_window_rows": sum(r["recording_window_arm_seed_rows"] for r in receipts.values()),
    }
    (folder / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8", newline="\n")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=REPO / "results/training_coverage/inputs")
    parser.add_argument("--output", type=Path, default=REPO / "reproduced/training_coverage")
    args = parser.parse_args()
    out = args.output.resolve()
    inputs = args.inputs.resolve()
    require(inputs != out and inputs not in out.parents, "Use an output directory outside the inputs directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".coverage-", dir=out.parent) as temp:
        folder = Path(temp)
        checks = calculate(inputs, folder)
        out.mkdir(exist_ok=True)
        for path in folder.iterdir():
            path.replace(out / path.name)
    print(f"Validated {checks['total_paired_recording_epochs']:,} paired recording-epochs. "
          f"Wrote {checks['total_recording_window_rows']:,} recording-level rows to {out}.")


if __name__ == "__main__":
    main()
