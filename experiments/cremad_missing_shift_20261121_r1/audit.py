"""Check saved data, coverage, masks, selections and independently replay checkpoint predictions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment_v2 import ROOT, FEAT, METHODS, FUSIONS, LABELS, CONDITIONS, DRAWS, SPEC, native, labels, digest, save_json


def audit(seed):
    dest = ROOT/"runs_v2"/f"seed_{seed}"
    cost = json.loads((dest/"SUCCESS.json").read_text())
    for name,h in cost["sha256"].items():
        assert digest(dest/name)==h
    assert digest(ROOT/"config.json")==cost["config_sha256"]
    assert digest(ROOT/"experiment_v2.py")==cost["script_sha256"]
    f = pd.read_csv(FEAT/"manifest.csv").rename(columns={"clip":"clip_id"})
    test = f[f.split=="test"].set_index("idx")
    tc = labels(test)
    p = pd.read_csv(dest/"predictions.csv.gz")
    m = pd.read_csv(dest/"test_masks.csv.gz")
    assert not m.duplicated(["idx","condition","draw"]).any()
    assert set(m.idx)==set(test.index) and len(m)==len(test)*3*DRAWS
    assert len(p)==len(test)*(8*3*(2*3+2)+11)  # 3 fused + 3 ablations + mask + audio; 11 clean views
    for key,g in p.groupby(["method","view","condition","draw"]):
        assert np.array_equal(np.sort(g.idx),test.index)
        assert np.isin(g.pred,range(6)).all()
    masks = {}
    for (c,d),g in m.groupby(["condition","draw"]):
        g = g.set_index("idx").loc[test.index]
        assert np.array_equal(g.end_sample-g.start_sample,3*test.bin_samples)
        assert np.array_equal(g.start_sample,g.start_bin*test.bin_samples)
        assert (g.end_sample<=test.n).all()
        masks[c,d] = g.start_bin.to_numpy()
    for d in range(DRAWS):
        marginal = np.bincount(masks["keep",d],minlength=6)
        for c in CONDITIONS:
            assert np.array_equal(marginal,np.bincount(masks[c,d],minlength=6))
    scaler = np.load(dest/"scaler.npz")
    assert np.array_equal(scaler["fit_ids"],f.loc[f.split=="train","idx"])
    chosen = {}
    sample = np.arange(0,len(test),37)
    ids = test.index.to_numpy()[sample]
    a = (np.load(FEAT/"audio.npy",mmap_mode="r")[ids]-scaler["audio_mean"])/scaler["audio_std"]
    v = (np.load(FEAT/"visual.npy",mmap_mode="r")[ids]-scaler["video_mean"])/scaler["video_std"]
    for method in METHODS:
        vals = json.loads((dest/(method+"_validation.json")).read_text())
        chosen[method] = vals["chosen"]
        assert vals["chosen"]["criterion"] == max(r["criterion"] for r in vals["epochs"])
        state = {k:x.numpy() for k,x in torch.load(dest/(method+".pt"),map_location="cpu",weights_only=True).items()}
        for (view,c,d),chunk in p[p.method==method].groupby(["view","condition","draw"]):
            if d not in (-1,0):
                continue
            start = np.full(len(ids),-8) if c=="clean" else masks[c,d][sample]
            gap = (np.arange(8)>=start[:,None]) & (np.arange(8)<start[:,None]+3)
            heard = (a*(~gap[:,:,None])).reshape(len(ids),-1)
            if view=="mask":
                x = np.column_stack([gap,gap.mean(1),start/8]).astype("f")
            elif view=="audio_head":
                x = heard
            elif view=="video_head":
                x = v
            else:
                x = np.column_stack([np.zeros_like(heard) if view=="video_only" else heard,
                                     np.zeros_like(v) if view=="remaining_audio" else v])
            logits = np.maximum(x@state["0.weight"].T+state["0.bias"],0)@state["2.weight"].T+state["2.bias"]
            assert np.array_equal(logits.argmax(1),chunk.set_index("idx").loc[ids].pred), (method,view,c,d)
    # Full-sample evaluation completes first-seed check; no test scores sent back into fitting.
    macro = []
    for d,g in p[(p.method=="ERM") & (p.view=="av") & (p.condition=="keep")].groupby("draw"):
        cm = np.bincount(tc*6+g.set_index("idx").loc[test.index].pred.to_numpy(),minlength=36).reshape(6,6)
        macro.append(float((2*np.diag(cm)/(cm.sum(1)+cm.sum(0))).mean()))
    save_json(dest/"audit.json",dict(verified=True,independent_replay_clips=len(ids),n_predictions=len(p),
                                     chosen=chosen,first_e2e_metric=np.mean(macro),test_draws=len(macro)))
    print("AUDIT PASSED",seed,len(p),"rows",len(ids),"replayed clips")


if __name__=="__main__":
    audit(int(sys.argv[1]))
