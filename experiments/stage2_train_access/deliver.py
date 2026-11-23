"""Write provenance and distributable outputs without bundling the raw corpora or feature tensors."""
import hashlib,json,os,shutil,subprocess,sys,zipfile
from pathlib import Path
from html.parser import HTMLParser
import numpy as np
import pandas as pd
import sklearn,torch,transformers

R=Path(__file__).resolve().parent
OUT=Path(sys.argv[1])
old=next(p for p in R.parents if (p/"protocol_lock.json").exists())/"cremad_missing_shift_20261121_r1/official_mp3"
manifest=pd.read_csv(old/"features/manifest.csv")
manifest[["idx","clip","actor","split","bin_samples","n","wav_sha256","video_cache_sha256"]].to_csv(R/"construction/sample_split.csv",index=False)
env=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,
         transformers=transformers.__version__,sklearn=sklearn.__version__,gpu=torch.cuda.get_device_name(),
         nvidia_smi=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"],text=True).strip(),
         previous_source=str(old),result_dir=str(R),primary_initial_command="python -B train.py 20260929 0 shared")
(R/"environment.json").write_text(json.dumps(env,indent=2),encoding="utf8")
report=R/"第二阶段诊断报告.html"
page=report.read_text(encoding="utf8")
HTMLParser().feed(page)
assert page.count("<table>")==page.count("</table>")>=20
assert page.count("<details>")==page.count("</details>")>=10
assert all(x in page for x in ["52.57","67.42","19.32","RAVDESS","4,434","61.53","65.55","14.85"])
target=OUT/"第二阶段_训练录音访问受限_实验报告.html"
if target.exists(): raise FileExistsError(target)
shutil.copy2(report,target)
archive=OUT/"第二阶段_代码预测与审计记录.zip"
with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    sums=[]
    for file in sorted(R.rglob("*")):
        rel=file.relative_to(R)
        if not file.is_file() or "data" in rel.parts or "__pycache__" in rel.parts: continue
        key=rel.as_posix()
        sums.append(hashlib.sha256(file.read_bytes()).hexdigest()+"  "+key)
        z.write(file,key)
    z.writestr("SHA256SUMS.txt","\n".join(sums)+"\n")
    z.writestr("阅读说明.txt","主分析在根目录，独立复核在 ravdess_locked。先读中文 HTML 报告。analysis/scores.csv 为各条件与逐类指标；paired.csv 为配对差异及种子值，单位为 0–1。corrections_draw.csv 提供逐类、逐种子、逐次抽样的纠正/破坏数。fits 保存模型、训练掩码及验证记录，evaluation 为硬预测。test_masks.npz 的每列按 idx 排列；用起点 0–5 查找 predictions.npz 的对应行，即得逐样本预测。construction/permissions.csv 与 sample_split.csv（RAVDESS 为 manifest.csv）记录权限和划分。复现请在原项目下新建空子目录，只复制根部 Python 脚本，按报告命令运行。原始媒体和大型特征未打包，项目中的 data/ 保留实际运行输入。")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for f in ["analysis/paired.csv","ravdess_locked/analysis/paired.csv","ravdess_locked/replication_lock.json",
              "construction/sample_split.csv","construction/permissions.csv","analysis/independent_checks.json"]:
        assert f in z.namelist()
    print("verified",len(z.namelist()),"archive entries;",archive.stat().st_size,"bytes;",len(page),"report characters")
