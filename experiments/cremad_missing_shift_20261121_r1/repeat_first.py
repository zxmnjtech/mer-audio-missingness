"""Repeat the pilot seed after the end-to-end check and compare its full output."""
import json
import shutil

import numpy as np
import pandas as pd
import experiment_v2 as exp
import audit


def main():
    root=exp.ROOT
    seed=exp.SEEDS[0]
    repeat=root/"repeat_first"
    repeat.mkdir()
    shutil.copy2(root/"experiment_v2.py",repeat/"experiment_v2.py")
    shutil.copy2(root/"config.json",repeat/"config.json")
    exp.ROOT=repeat
    audit.ROOT=repeat
    exp.main(seed)
    audit.audit(seed)
    src=root/"runs_v2"/f"seed_{seed}"
    rep=repeat/"runs_v2"/f"seed_{seed}"
    left=pd.read_csv(src/"predictions.csv.gz")
    right=pd.read_csv(rep/"predictions.csv.gz")
    assert left.drop(columns="pred").equals(right.drop(columns="pred"))
    differs=(left.pred!=right.pred)
    result=dict(seed=int(seed),original_rows=len(left),prediction_disagreements=int(differs.sum()),
                disagreement_by_method=left.assign(differs=differs).groupby("method").differs.sum().to_dict(),
                selection_equal=all(json.loads((src/(m+"_validation.json")).read_text())["chosen"] ==
                                    json.loads((rep/(m+"_validation.json")).read_text())["chosen"] for m in exp.METHODS))
    exp.save_json(repeat/"comparison.json",result)
    print(result)


if __name__=="__main__":
    main()
