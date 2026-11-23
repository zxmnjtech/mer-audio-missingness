"""Export evaluation-only data, report and a checksum inventory. No fitting or model access."""
import json,shutil,sys,subprocess,time
from html.parser import HTMLParser
import pandas as pd
from design import *
from make_report import report

if __name__=="__main__":
    start=time.perf_counter()
    audit=dict(UTC=now(),mask_generator="stage 1 sample_starts(y,rng,'keep') replayed exactly on all 6 A manifests",
        features={"CREMA-D":"official MP3; independent 8-bin WavLM; historical global video","RAVDESS":"published speech WAV; independent 8-bin WavLM; historical global video"},
        class_columns=dict(enumerate(C)),dropped_slots={k:list(range(k,k+3)) for k in range(6)},score_axes=["start","opaque idx","class"],
        historical_predictions="hard integer labels; all missing-input logits recomputed from frozen head and frozen train scale",
        training="unweighted cross_entropy(reduction='none').mean(); permutation without replacement each epoch",
        source_equivalence="ordinary empirical sampling and loss; minibatches and learned model do not imply an exact posterior",
        B_role="final evaluation checkpoint and training-fitted scaler only; no B input feature pack or validation performance in priors or selection",
        checks={"labels_for_scores":False,"changed_training_masks":False,"full_training_audio_used":False,"trainings":0},
        sources=read(ROOT/"lock.json")["source_list_sha256"])
    if not (ROOT/"source_audit.json").exists(): dump(ROOT/"source_audit.json",audit)
    combined=[]
    for ds in SETS:
        out=ROOT/ds/"evaluation_inputs";out.mkdir(exist_ok=True)
        f=pd.read_csv(hist(ds)/"construction/test.csv")
        y=f.y if "y" in f else [C.index(k.split("_")[2]) for k in f["clip"]]
        truthfile=out/"truth_final_evaluation_only.csv"
        truth=pd.DataFrame(dict(idx=f.idx,actor=f.actor,y=y))
        if truthfile.exists(): assert truth.equals(pd.read_csv(truthfile))
        else: truth.to_csv(truthfile,index=False)
        maskfile=out/"locked_test_masks.npz"
        if maskfile.exists(): assert hashfile(maskfile)==hashfile(S3/ds/"audit/test_masks.npz")
        else: shutil.copyfile(S3/ds/"audit/test_masks.npz",maskfile)
        inp=pd.read_csv(ROOT/ds/"analysis/intervals.csv")
        combined.append(inp.assign(dataset=ds).loc[:,["dataset",*inp.columns]])
    ci_file=ROOT/"第四阶段_两库配对区间.csv"
    if ci_file.exists(): pd.testing.assert_frame_equal(pd.concat(combined,ignore_index=True),pd.read_csv(ci_file))
    else: pd.concat(combined).to_csv(ci_file,index=False)
    report()
    path=next(ROOT.glob("*.html"))
    class CheckHTML(HTMLParser):
        def __init__(self): super().__init__();self.tables=self.details=0
        def handle_starttag(self,tag,attrs):
            self.tables+=tag=="table";self.details+=tag=="details"
    doc=path.read_text(encoding="utf8");parser=CheckHTML();parser.feed(doc)
    assert parser.tables>=20 and parser.details>=6 and all(k in doc for k in ["CREMA-D","RAVDESS","保持","反转","绝对指标误差","1,470"])
    assert not any(bad in doc for bad in ["NaN","<td>nan</td>","TODO"])
    checks={}
    for ds in SETS:
        d=ROOT/ds
        assert len(list((d/"scores").glob("*/*_receipt.json")))==18
        assert len(pd.read_csv(d/"analysis/repeat_metrics.csv"))==9*7*6
        assert len(pd.read_csv(d/"analysis/start_metrics.csv"))==9*7*6
        assert len(pd.read_csv(d/"analysis/paired_repeats.csv").query("contrast=='main-A' and panel=='six'"))==9
        receipt=read(d/"analysis/independent_check.json")
        checks[ds]=dict(all_completed=True,independent_ci=receipt["replayed_primary_ci"],max_probability_error=receipt["max_probability_difference"])
    dump(ROOT/"delivery_check.json",dict(command=subprocess.list2cmdline([sys.executable,"-B",str(Path(__file__).resolve())]),
        verification_command=subprocess.list2cmdline([sys.executable,"-B",str(ROOT/"verify_report_data.py")]),
        utc=now(),report_tables=parser.tables,sections=parser.details,checks=checks,seconds=time.perf_counter()-start))
    paths=sorted(p for p in ROOT.rglob("*") if p.is_file() and "visible_test" not in p.parts and "__pycache__" not in p.parts)
    dump(ROOT/"result_sha256.json",{p.relative_to(ROOT).as_posix():hashfile(p) for p in paths})

