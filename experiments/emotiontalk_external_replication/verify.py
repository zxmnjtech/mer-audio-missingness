"""Independent result audit using the saved predictions and the exact same speaker draws."""
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
from design import R, SEEDS, HISTORY, read, dump, now, sha
from sklearn.metrics import f1_score

def run():
    tic=time.perf_counter()
    tr=read(R/"training_frozen.json");fr=read(R/"predictions_frozen.json")
    lock=read(R/"analysis_lock.json");ev=read(R/"results/evaluation.json")
    assert lock["utc"]<tr["utc"]<fr["utc"]<ev["utc"]
    for pack in [tr["sha256"],fr["sha256"],lock["input_sha256"]]:
        for path,h in pack.items():assert sha(R/path)==h
    src=pd.read_csv(R/"split.csv");truth=pd.read_csv(R/"construction/truth_evaluation_only.csv")
    assert src.idx.is_unique and src.clip.is_unique
    assert all(src.groupby(k).split.nunique().max()==1 for k in ("actor","conversation","group"))
    assert set(src.loc[src.actor.isin([2,13]),"split"])=={"test"}
    assert np.array_equal(src[src.split=="test"].idx,truth.idx)
    raw=[]
    with (R/"trusted_features/completed.jsonl").open() as h:
        for line in h:raw.extend(json.loads(line)["source"])
    media=pd.DataFrame(raw,columns=["idx","audio_sha","video_feature_sha","bin_samples"])
    assert media.idx.is_unique and len(media)==len(src)
    joined=media.merge(src,on="idx",validate="one_to_one");assert len(joined)==len(src)
    overlaps={k:int((joined.groupby(k).split.nunique()>1).sum()) for k in ("audio_sha","video_feature_sha")}
    selected=read(HISTORY[2])["models"]
    prior_hits={k:dict(lr=v["selected_lr"],epoch=v["best_epoch"]) for k,v in selected.items() if "selected_lr" in v}
    assert prior_hits
    with np.load(R/"results/bootstrap.npz") as z:
        actors,w=z["speaker"],z["weights"];names=list(z["method"]);stored=z["macro_f1"]
    assert list(actors)==sorted(truth.actor.unique())
    # Re-use the actual saved draws; each speaker multiplicity indexes individual recordings.
    unique,order=np.unique(w,axis=0,return_inverse=True)
    who=np.searchsorted(actors,truth.actor.to_numpy());y=truth.y.to_numpy(dtype="int64")
    check=np.empty((len(unique),len(SEEDS),len(names)))
    for j,seed in enumerate(SEEDS):
        with np.load(R/f"predictions/{seed}.npz") as z:
            assert np.array_equal(z["idx"],truth.idx)
            for k,name in enumerate(names):
                ps=z["pred_"+name].astype("int64")
                if name=="E":assert (ps==ps[:1]).all()
                cells=y*6+ps;out=np.empty(len(unique))
                for i,weights in enumerate(unique):
                    utter_weights=weights[who]
                    scores=[]
                    for cell in cells:
                        tab=np.bincount(cell,weights=utter_weights,minlength=36).reshape(6,6)
                        den=tab.sum(0)+tab.sum(1)
                        scores.append(np.divide(2*tab.diagonal(),den,out=np.zeros(6),where=den>0).mean())
                    out[i]=np.mean(scores)
                check[:,j,k]=out
                # One nonuniform speaker draw, also verified using a third-party implementation.
                row=w[0]
                sk=np.mean([f1_score(y,p,sample_weight=row[who],average="macro",labels=range(6),zero_division=0) for p in ps])
                assert np.isclose(sk,out[order[0]],rtol=0,atol=1e-12)
    err=float(np.max(np.abs(check[order]-stored)));assert err<1e-12
    p=check[order][:,:,names.index("B100")]-check[order][:,:,names.index("B0")]
    ci=np.quantile(p.mean(1),[.025,.975])
    assert np.allclose(ci,ev["stats"]["B100-B0"]["ci"],rtol=0,atol=1e-12)
    dump(R/"verification.json",dict(utc=now(),seconds=time.perf_counter()-tic,unique_actor_weight_vectors=int(len(unique)),
        verified_all_10000_bootstraps_all_conditions_from_per_record_predictions=True,max_absolute_discrepancy=err,
        verified_primary_ci=ci.tolist(),across_split_duplicate_sha256_counts=overlaps,
        manifest_total=int(len(joined)),all_speakers_and_dialogues_and_groups_disjoint=True,historical_lr_and_epoch_examples=prior_hits,
        construction_commands=[[r"D:\Anaconda\envs\mer\python.exe","-B",str(R/"design.py")]]+
            [[r"D:\Anaconda\envs\mer\python.exe","-B",str(R/"construct.py"),s] for s in ["manifest","extract","deliver"]],
        environment_paths=list(map(str,[R,Path(sys.executable)])),hash_of_verifier=sha(Path(__file__))))
    print("verified bootstraps",err,"duplicates",overlaps,flush=True)
if __name__=="__main__":
    import sys
    run()
