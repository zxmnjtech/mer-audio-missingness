"""Build independent eight-bin WavLM embeddings and verify historical visual caches."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
if os.name == "nt":
    dll_handle = os.add_dll_directory(str(Path(sys.executable).parent / "Library/bin"))
from transformers import WavLMModel, __version__ as transformers_version

ROOT = Path(__file__).resolve().parent
DATA = Path("E:/dataset/CREMA-D")
FEATURE = Path("E:/dataset/av_phase1_features")
DEV = FEATURE / "development_v2/cremad"
TEST = FEATURE / "final_test_v1/cremad"
REV = "4c66d4806a428f2e922ccfa1a962776e232d487b"
MODEL = Path.home() / ".cache/huggingface/hub/models--microsoft--wavlm-base-plus/snapshots" / REV


def sha(path):
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_wave(file):
    with wave.open(str(file)) as f:
        assert (f.getframerate(), f.getsampwidth(), f.getnchannels()) == (16000, 2, 1)
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("f") / 32768


@torch.inference_mode()
def encode(model, waves, width):
    # Every row of the WavLM batch is ONE bin. Padding length depends only on that bin.
    parts = [w[:len(w)//8*8].reshape(8, -1) for w in waves]
    samples = np.zeros((len(parts)*8, width), dtype="f")
    lengths = np.repeat([p.shape[1] for p in parts], 8)
    rms = np.concatenate([np.log(np.maximum((p**2).mean(1)**0.5, 1.e-6)) for p in parts])
    for i, p in enumerate(parts):
        samples[8*i:8*i+8, :p.shape[1]] = (p-p.mean(1, keepdims=True)) / np.sqrt(p.var(1, keepdims=True)+1.e-7)
    x = torch.as_tensor(samples, device="cuda")
    n = torch.as_tensor(lengths, device="cuda")
    mask = torch.arange(width, device="cuda")[None, :] < n[:, None]
    with torch.autocast("cuda", dtype=torch.float16):
        h = model(x, attention_mask=mask.long()).last_hidden_state
    valid = torch.arange(h.shape[1], device="cuda")[None, :] < model._get_feat_extract_output_lengths(n)[:, None]
    mean = (h.float()*valid[:,:,None]).sum(1) / valid.sum(1,keepdim=True)
    result = np.column_stack([mean.cpu().numpy(), rms]).reshape(len(parts),8,769)
    assert np.isfinite(result).all()
    return result.astype("float32")


def main():
    start = time.perf_counter()
    dest = ROOT / "features"
    dest.mkdir()
    manifest, visual, groups = [], [], defaultdict(list)
    split_actors, included = {}, set()
    for split, folder in [("train", DEV/"train"), ("val",DEV/"val"), ("test",TEST)]:
        cfgpath = (DEV if split != "test" else TEST) / "config.json"
        cfg = json.loads(cfgpath.read_text())
        split_actors[split] = set()
        assert cfg["visual_revision"] == "57c216476eefef5ab752ec549e440a49ae4ae5f3"
        for path in sorted(folder.glob("*.npz")):
            key = path.stem
            actor = key.split("_")[0]
            assert key not in included
            included.add(key)
            split_actors[split].add(actor)
            with np.load(path,allow_pickle=False) as cache:
                meta = json.loads(cache["metadata"].item())
                assert key == cache["sample_id"].item() == meta["sample_id"]
                assert (str(meta["actor_id"]),meta["split"]) == (actor,split)
                assert cache["signature"].item() == cfg["signature"]
                v = cache["video_face"]
                assert v.shape == (1536,) and np.isfinite(v).all()
                visual.append(v)
            wav = DATA/"AudioWAV"/(key+".wav")
            x = load_wave(wav)
            n = len(x)//8
            width = ((n+1599)//1600)*1600
            idx = len(manifest)
            groups[width].append(idx)
            manifest.append(dict(idx=idx,clip=key,actor=actor,split=split,wav=str(wav),n=len(x),bin_samples=n,
                                 silent=int(not np.any(x)),video=str(path),wav_sha256=sha(wav),video_cache_sha256=sha(path)))
    assert sum(map(len,split_actors.values())) == len(set.union(*split_actors.values())) == 91
    with (dest/"manifest.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    absent = sorted(p.stem for p in (DATA/"AudioWAV").glob("*.wav") if p.stem not in included)
    (dest/"excluded.json").write_text(json.dumps(absent,indent=2))
    np.save(dest/"visual.npy",np.stack(visual))
    torch.manual_seed(20260929)
    model,info = WavLMModel.from_pretrained(str(MODEL),local_files_only=True,output_loading_info=True)
    assert not any(info.values()), info
    model.eval().requires_grad_(False).cuda()
    audio = np.empty((len(manifest),8,769),dtype="f")
    count = 0
    for width, indices in sorted(groups.items()):
        for i in range(0,len(indices),12):
            ids = indices[i:i+12]
            waves = [load_wave(manifest[j]["wav"]) for j in ids]
            audio[ids] = encode(model,waves,width)
            if count == 0:
                altered = [w.copy() for w in waves]
                for w in altered:
                    w[:3*(len(w)//8)] = 0
                check = encode(model,altered,width)
                error = float(np.max(np.abs(check[:,3:] - audio[ids,3:])))
                assert error < 1e-5, error
            count += len(ids)
            if count%500 < len(ids):
                print("encoded",count,"/",len(manifest),flush=True)
    np.save(dest/"audio.npy",audio)
    env = dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),python=sys.version,
               torch=torch.__version__,transformers=transformers_version,numpy=np.__version__,gpu=torch.cuda.get_device_name(),
               seconds=time.perf_counter()-start,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
               peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,locality_max_abs=error,
               hashes={str(p):sha(p) for p in [MODEL/"pytorch_model.bin",DEV/"config.json",TEST/"config.json",
                       ROOT.parent/"protocol_lock.json",ROOT.parent/"STATUS.md",Path(__file__),dest/"manifest.csv",dest/"audio.npy",dest/"visual.npy"]},
               splits={k:sorted(v) for k,v in split_actors.items()},excluded=len(absent))
    (dest/"SUCCESS.json").write_text(json.dumps(env,indent=2))
    print("feature preparation complete",env["seconds"],flush=True)


if __name__ == "__main__":
    main()
