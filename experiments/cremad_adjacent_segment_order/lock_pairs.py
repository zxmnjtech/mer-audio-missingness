"""Seal design and build one audio/label-independent pairing for each existing ID and gap."""
import pandas as pd
from order_core import *

def build(name, ids, slots):
    known = {tuple(slots_for(k)): k for k in range(6)}
    options = [match_options(slots_for(k)) for k in range(6)]
    assert list(map(len, options)) == [3, 1, 2, 2, 1, 3]
    starts = np.array([known[tuple(row)] for row in slots], dtype=np.int8)
    pairs = np.empty((len(ids), 2, 2), dtype=np.int8)
    single = np.empty(len(ids), dtype=np.int8)
    for i, (rid, k) in enumerate(zip(ids, starts)):
        # One label-free draw per opaque recording ID and actual start, shared across runs and arms.
        rng = np.random.default_rng(np.random.SeedSequence([15827, int(rid), int(k)]))
        pairs[i] = options[k][rng.integers(len(options[k]))]
        single[i], = set(range(5)) - set(pairs[i].ravel())
    global_pairs = check_matching(slots, starts, pairs, single)
    np.savez_compressed(pair_pack(name), idx=ids, start=starts, slots=slots, pairs=pairs, single=single,
                        original_pairs=global_pairs, original_single=slots[np.arange(len(ids)), single])
    return dict(name=name, rows=len(ids), start_counts=np.bincount(starts, minlength=6).tolist(),
                sha256=hashfile(pair_pack(name)))

def main():
    assert M == [731035, 731036, 731037] and T == [20260929, 20260930, 20261001]
    selected = read(ANCHOR)["selected"]
    assert selected == {"lr": .001, "epochs": 12, "aux": .25}
    original = read(S7 / "inputs_sha256.json")
    saved = read(S7 / "result_sha256.json")
    sealed = read(S7 / "predictions_frozen.json")["files"]
    history = read(G / "audit/construction.json")["pack_sha256"]
    sources = [P/"STATUS.md", P/"protocol_lock.json", S7/"settings.py", S7/"train.py", S7/"infer.py", S7/"evaluate.py",
               ANCHOR, S7/"split.csv", S7/"predictions_frozen.json", S7/"result_sha256.json", S7/"inputs_sha256.json",
               S7/"analysis/repeat_metrics.csv", S7/"analysis/intervals.csv", old.S4/"design.py",
               G/"audit/construction.json", old.S1/"official_mp3/features/SUCCESS.json", old.S1/"prepare.py",
               G.parent/"construct.py", VAL, MASKS, WEIGHTS, H/"visible_test/idx.npy", H/"visible_test/v.npy"]
    sources += [H/f"visible_test/start{k}.npy" for k in range(6)]
    for m in M:
        p = old.trainpack(m); assert hashfile(p) == history[p.name]
        sources.append(p)
        for t in T:
            prior = old.fitdir(m,t)
            sources += [prior/i for i in ("equal.pt", "audio_scale.npz", "val_equal.npz", "video_outputs.npz")]
            pred = S7/f"predictions/{m}_{t}.npz"
            assert hashfile(pred) == sealed[pred.name]
            sources.append(pred)
    assert hashfile(VAL) == history[VAL.name]
    for t in T:
        pred = S7/f"predictions/video_{t}.npz"
        assert hashfile(pred) == sealed[pred.name]
        sources += [pred, old.vfiles(t)/"E.pt", old.vfiles(t)/"scale.npz"]
    inv = {}
    for p in sorted(set(sources)):
        digest = hashfile(p)
        if str(p) in original: assert original[str(p)] == digest, p
        if p.is_relative_to(S7) and p.relative_to(S7).as_posix() in saved:
            assert saved[p.relative_to(S7).as_posix()] == digest, p
        inv[str(p)] = digest
    inv[str(TRUTH)] = original[str(TRUTH)]  # sealed historical hash only, no truth file read before scoring
    write(R/"source_hashes.json", inv)
    protocol = dict(dataset="CREMA-D historical A fixed missing data only, original five local WavLM + log RMS segments; exploratory",
        assignment=M, training=T, classes=C, inputs="Stage 7 train-only scalers, historical equal audio and E video frozen per corresponding run; same five segments, no new masking",
        pairing="Two disjoint true adjacent pairs + one singleton. Enumerate legal maximum matchings lexicographically on chronological visible-slot indices. Choose one uniformly with NumPy PCG64 SeedSequence([15827,opaque_idx,true_start]); fixed across epochs, arms and training seeds. Metadata and singleton index never enter a trainable forward.",
        model="Frozen video logits + five frozen single-segment logits averaged + mean of two pair scores. Pair MLP 1538->64 ReLU->6 on concatenated standardized 769d features. Ordered g(u,v); symmetric (g(u,v)+g(v,u))/2. No global pair order dependence; no slot numbers, gap start, pair count variation, or zero-padded slots in the head.",
        fitting=dict(lr=selected["lr"],epochs=selected["epochs"],batch=256,weight_decay=.001,optimizer="AdamW",loss="fused utterance CE; historical auxiliary loss used in frozen base only",selection="zero new grid or stopping search, exact stage7 locked optimizer budget",initialization="default PyTorch hidden affine, zero final layer for zero residual, identical per paired training seed",shuffle="default_rng(training+111), historical near-equal minibatches"),
        validation="shared fixed stage3 validation panel; check shapes/symmetry/baseline parity, no selection",
        main="Ordered minus symmetric reverse Macro-F1; within each model and draw compute six-class Macro-F1 before equal-weighting eight draws and nine seed pairs",
        keep_cost="symmetric minus ordered in keep, positive indicates a cost; also report signed ordered minus equal/video on both conditions",
        criteria="Stable directional benefit requires all 9 paired reverse differences >0 AND 95% paired test-speaker percentile lower bound >0. Otherwise stop order-model expansion; no further seeds/data/model search.",
        uncertainty="same 10000 historical speaker draws, seed 424242. Whole recordings and all versions move together across methods and seed pairs. CI conditional on nine trained pairs and masks. Secondary intervals nominal.",
        scope="only reverse and keep, eight historical shared draws each, only CREMA-D; all test labels reserved for post-freeze evaluation")
    write(R/"protocol.json", protocol)
    split = pd.read_csv(S7/"split.csv")
    assert split.idx.is_unique and split.groupby("actor").split.nunique().max() == 1
    counts = split.groupby("split").agg(recordings=("idx","count"), speakers=("actor","nunique")).to_dict("index")
    assert counts == {"train":{"recordings":4485,"speakers":55},"val":{"recordings":1468,"speakers":18},"test":{"recordings":1456,"speakers":18}}
    write(R/"design_lock.json",dict(utc=now(),code_sha256={p.name:hashfile(p) for p in sorted(R.glob("*.py"))},
          protocol_sha256=hashfile(R/"protocol.json"),sources_sha256=hashfile(R/"source_hashes.json"),roles=counts,
          truth_hash_inherited_unopened=True, numpy=np.__version__, torch=torch.__version__,python=sys.version))
    (R/"pairs").mkdir()
    rows=[]
    for name, pack, role in [*[(f"train_{m}", old.trainpack(m), "train") for m in M],("val", VAL,"val")]:
        with np.load(pack, allow_pickle=False) as z:
            assert set(z.files)=={"idx","slots","visible","v","y"}
            ids, slots = z["idx"], z["slots"]
        assert np.array_equal(ids, split.loc[split.split==role, "idx"])
        rows.append(build(name, ids, slots))
    test_ids=np.load(H/"visible_test/idx.npy")
    assert np.array_equal(test_ids, split.loc[split.split=="test", "idx"])
    for k in range(6):
        rows.append(build(f"test_{k}", test_ids, np.broadcast_to(slots_for(k),(len(test_ids),5))))
    write(R/"pairs_frozen.json",dict(utc=now(),rows=rows,options_per_gap=[3,1,2,2,1,3],
                                     constructor_inputs=["idx","slots"],seed=15827))
    print("locked", counts, "pair manifests", len(rows), flush=True)
if __name__=="__main__":main()

