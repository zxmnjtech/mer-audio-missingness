"""Summarize each mask draw separately, cluster-bootstrap the identical test actors jointly."""
import json
import time
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_v2 import ROOT,FEAT,FUSIONS,SEEDS,LABELS,CONDITIONS,SPEC,DRAWS,labels,save_json


def summarize(cm):
    tp = np.diagonal(cm,axis1=-2,axis2=-1)
    actual = cm.sum(-1)
    pred = cm.sum(-2)
    assert (actual>0).all()
    recall = tp/actual
    return np.concatenate([(2*tp/(actual+pred)).mean(-1,keepdims=True),recall.mean(-1,keepdims=True),recall],axis=-1)


def main():
    start = time.perf_counter()
    out = ROOT/"analysis"
    out.mkdir()
    frame = pd.read_csv(FEAT/"manifest.csv").rename(columns={"clip":"clip_id"}).set_index("idx")
    test = frame[frame.split=="test"].copy()
    y = labels(test)
    actors,sp = np.unique(test.actor,return_inverse=True)
    K = len(actors)
    # Full WAV-versus-video duration and energy serve solely as descriptive evaluation diagnostics.
    visual_seconds = np.array([json.loads(np.load(p)["metadata"].item())["video"]["video_duration"] for p in test.video])
    test["video_seconds"] = visual_seconds
    test["duration_difference"] = abs(test.n/16000-visual_seconds)
    ok = ((test.duration_difference<=.1) & (test.silent==0)).to_numpy()
    test["sensitivity_included"] = ok
    test["emotion"] = [LABELS[j] for j in y]
    test.to_csv(out/"test_quality.csv")
    energy = []
    for p in test.wav:
        with wave.open(p) as f:
            w = np.frombuffer(f.readframes(f.getnframes()),"<i2").astype("d")
        b=len(w)//8
        energy.append((w[:b*8].reshape(8,b)**2).sum(1))
    energy = np.array(energy)
    cms = {}
    quality_rows,mask_rows,seed_rows,draw_rows,choices,costs = [],[],[],[],[],[]
    mask_ref = None
    for i,seed in enumerate(SEEDS):
        dest = ROOT/"runs_v2"/f"seed_{seed}"
        audit = json.loads((dest/"audit.json").read_text())
        assert audit["verified"]
        for m,row in audit["chosen"].items():
            choices.append(dict(seed=seed,method=m,**row))
        cost = json.loads((dest/"SUCCESS.json").read_text())
        costs.append({k:cost[k] for k in ("seed","seconds","peak_allocated_MiB","peak_reserved_MiB","command")})
        m = pd.read_csv(dest/"test_masks.csv.gz")
        if i>0:
            pd.testing.assert_frame_equal(m,mask_ref)
        else:
            mask_ref=m
            for (c,d),g in m.groupby(["condition","draw"]):
                g=g.set_index("idx").loc[test.index]
                starts=g.start_bin.to_numpy()
                gap=(np.arange(8)>=starts[:,None]) & (np.arange(8)<starts[:,None]+3)
                retained=1-np.divide((energy*gap).sum(1),energy.sum(1),out=np.full(len(y),np.nan),where=energy.sum(1)>0)
                for cls in range(-1,6):
                    ix=np.ones(len(y),dtype=bool) if cls<0 else y==cls
                    dur=(3*test.bin_samples[ix]/16000)
                    mask_rows.append(dict(condition=c,draw=d,emotion="ALL" if cls<0 else LABELS[cls],n=ix.sum(),
                                          p_early=(starts[ix]<3).mean(),n_starts=np.bincount(starts[ix],minlength=6).tolist(),
                                          mean_gap_s=dur.mean(),min_gap_s=dur.min(),max_gap_s=dur.max(),
                                          mean_retained_energy=np.nanmean(retained[ix])))
        pred=pd.read_csv(dest/"predictions.csv.gz")
        for (method,view,c,d),g in pred.groupby(["method","view","condition","draw"]):
            yh=g.set_index("idx").loc[test.index].pred.to_numpy()
            cm = np.bincount(sp*36+y*6+yh,minlength=K*36).reshape(K,6,6)
            key=(method,view,c)
            if key not in cms:
                cms[key]=np.zeros((K,len(SEEDS),1 if c=="clean" else DRAWS,6,6),dtype="int32")
            cms[key][:,i,max(0,d)]=cm
            names=["macro_f1","uar",*LABELS]
            draw_rows.append(dict(seed=seed,method=method,view=view,condition=c,draw=d,**dict(zip(names,summarize(cm.sum(0))))))
            if method in FUSIONS and view=="av":
                cmok=np.bincount(y[ok]*6+yh[ok],minlength=36).reshape(6,6)
                quality_rows.append(dict(seed=seed,method=method,condition=c,draw=d,**dict(zip(names,summarize(cmok)))))
    resampled=np.random.default_rng(SPEC["bootstrap_seed"]).integers(0,K,(SPEC["bootstrap_reps"],K))
    multiplicity=np.array([np.bincount(ids,minlength=K) for ids in resampled],dtype="d")
    estimates,boots={},{}
    summary,contrast=[],[]
    for key,cm in cms.items():
        per_seed=summarize(cm.sum(0)).mean(1)
        estimates[key]=per_seed
        flat=cm.reshape(K,-1).astype("d")
        vals=[]
        for weights in np.array_split(multiplicity,40):
            replicated=(weights@flat).reshape(len(weights),*cm.shape[1:])
            vals.append(summarize(replicated)[...,:2].mean(axis=(1,2)))
        boot=np.concatenate(vals)
        boots[key]=boot
        method,view,c=key
        for seed,values in zip(SEEDS,per_seed):
            seed_rows.append(dict(seed=seed,method=method,view=view,condition=c,**dict(zip(names,values))))
        row=dict(method=method,view=view,condition=c,**dict(zip(names,per_seed.mean(0))))
        for j,name in enumerate(names[:2]):
            row[name+"_lo"],row[name+"_hi"]=np.percentile(boot[:,j],[2.5,97.5])
        summary.append(row)
    def compare(name,terms):
        dif=sum(sign*estimates[k][:,:2] for sign,k in terms)
        spread=sum(sign*boots[k] for sign,k in terms)
        for j,metric in enumerate(names[:2]):
            low,high=np.percentile(spread[:,j],[2.5,97.5])
            contrast.append(dict(contrast=name,metric=metric,delta=dif[:,j].mean(),lo=low,hi=high,
                                 **{str(s):v for s,v in zip(SEEDS,dif[:,j])}))
    for method,view,c in cms:
        if c!="keep":
            continue
        for cond in ["unlink","reverse"]:
            compare(f"{method}.{view}.keep-{cond}",[(1,(method,view,"keep")),(-1,(method,view,cond))])
    for method in ["Random","GroupDRO"]:
        for c in CONDITIONS:
            compare(f"{method}-ERM.{c}",[(1,(method,"av",c)),(-1,("ERM","av",c))])
        for c in ["reverse","unlink"]:
            compare(f"drop_ERM-drop_{method}.{c}",[(1,("ERM","av","keep")),(-1,("ERM","av",c)),
                    (-1,(method,"av","keep")),(1,(method,"av",c))])
    for c in CONDITIONS:
        compare(f"Random-GroupDRO.{c}",[(1,("Random","av",c)),(-1,("GroupDRO","av",c))])
    for name,rows in [("summary",summary),("seed_metrics",seed_rows),("draw_metrics",draw_rows),("paired_ci",contrast),
                      ("mask_balance",mask_rows),("duration_sensitivity",quality_rows),("choices",choices),("costs",costs)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    src = [str(p) for p in sorted((ROOT/"runs_v2").glob("*/predictions.csv.gz"))]
    save_json(out/"analysis.json",dict(seconds=time.perf_counter()-start,speakers=actors.tolist(),n_test=len(test),
              n_quality_ok=int(ok.sum()),test_silent=int(test.silent.sum()),duration_flag=int((test.duration_difference>.1).sum()),
              max_duration_difference=test.duration_difference.max(),inputs=src,cluster_draws=10000))
    print(pd.DataFrame(summary).query("view in ['av','mask','video_head','audio_head']")[["method","condition","macro_f1","uar"]].to_string(index=False))
    print(pd.DataFrame(contrast).head(12).to_string(index=False))


if __name__=="__main__":
    main()
