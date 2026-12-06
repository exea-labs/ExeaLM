"""The training-time check of finished runs, scored again with chosen window settings, to see which windows a run's
logged val_bits_per_byte was read on.

pretrain.py's in-training evaluation draws --eval_batches batches of --batch x --stream rows from the held-out mix,
with a fixed seed (10,000). The rows leave out --accum, so two runs with the same tokens per step but different GPU
counts can read different windows: 64 rows x 4 batches are the first 256 of the 512 windows that 128 rows x 4 read.
This rebuilds that evaluation exactly (the same draws, bf16 autocast on a GPU as in training, and division by the
TRAINING mix's bytes per token, as pretrain.py does) for every ROWSxBATCHES setting given, and prints each run's last
logged value beside the results:

    python experiments/expanse/diag/val_windows.py runs/exealm_500m_20x_s0 runs/qwen_500m_20x_s0 \\
        --val data/mix_pretrain_val.json --data data/mix_pretrain.json --settings 64x4,64x8,128x4

The setting that reproduces a run's logged number is the one it was evaluated with. Settings with the same total
windows read the same windows (64x8 and 128x4 both read the first 512).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from exealm import MemoryContext  # noqa: E402
from exealm.config import ModelConfig  # noqa: E402
from exealm.data.loader import open_data  # noqa: E402
from exealm.train.pretrain import load_model, pick_device  # noqa: E402


def checkpoint(path):
    if os.path.isdir(path):
        for name in ("model.pt", "ckpt.pt"):
            if os.path.exists(os.path.join(path, name)):
                return os.path.join(path, name)
        raise SystemExit(f"{path} holds neither model.pt nor ckpt.pt")
    return path


def logged(run):
    """The last in-training evaluation in the run's log.jsonl: (step, val_bits_per_byte), or None."""
    p = os.path.join(run, "log.jsonl") if os.path.isdir(run) else None
    if not p or not os.path.exists(p):
        return None
    last = None
    for line in open(p):
        if '"event": "eval"' in line:
            last = json.loads(line)
    return None if last is None else (last["step"], last.get("val_bits_per_byte"))


@torch.no_grad()
def check(model, cfg, kind, val, rows, batches, seq, dev, amp, bpt):
    swarm = cfg.swarm_size if kind == "tonn" else 1        # as pretrain.py
    seams = getattr(cfg, "board_order", "time") != "doc"
    r = np.random.default_rng(10_000)                       # pretrain.py: fixed_batches(val, ..., 10_000, rows=...)
    total = 0.0
    for _ in range(batches):
        x, y, d = val.batch(rows, seq, r, swarm, "mixed", mask_seams=seams)
        with torch.autocast(**amp) if amp else torch.no_grad():
            mem = MemoryContext(doc_ids=d.to(dev), swarm_size=swarm)
            total += float(model(x.to(dev), mem, y.to(dev))[1])
    return total / batches / math.log(2) / bpt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders (with model.pt or ckpt.pt, and log.jsonl) or checkpoints")
    ap.add_argument("--val", required=True, help="the held-out mix the runs trained with (--val)")
    ap.add_argument("--data", default=None, help="the training mix (--data): pretrain.py divides by its bytes per token")
    ap.add_argument("--bpt", type=float, default=None, help="that bytes per token, instead of opening --data")
    ap.add_argument("--settings", default="64x4,64x8,128x4", help="ROWSxBATCHES, comma-separated")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "none"], help="auto: bf16 on a GPU, as training")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.bpt is None and a.data is None:
        raise SystemExit("give --data (the training mix) or --bpt")
    dev = pick_device(a.device)
    use_amp = a.amp == "bf16" or (a.amp == "auto" and dev.type == "cuda")
    amp = dict(device_type=dev.type, dtype=torch.bfloat16) if use_amp else None
    bpt = a.bpt if a.bpt is not None else float(open_data(a.data).meta.get("bytes_per_token", 1.0))
    val = open_data(a.val)
    settings = [tuple(int(v) for v in s.lower().split("x")) for s in a.settings.split(",")]
    print(f"training mix bytes per token {bpt:.4f}; settings " + ", ".join(f"{r}x{b} ({r * b} windows)" for r, b in settings))
    out = []
    for run in a.runs:
        model, ck = load_model(checkpoint(run), dev)
        model.eval()
        cfg = ModelConfig.from_dict(ck["cfg"])
        rec = dict(run=os.path.basename(os.path.normpath(run)), step=ck["step"], logged=logged(run), bits_per_byte={})
        for rows, batches in settings:
            rec["bits_per_byte"][f"{rows}x{batches}"] = round(
                check(model, cfg, ck["kind"], val, rows, batches, a.seq, dev, amp, bpt), 4)
        lg = "" if rec["logged"] is None else f"  logged at step {rec['logged'][0]}: {rec['logged'][1]}"
        print(f"{rec['run']} (step {rec['step']}): " + ", ".join(f"{k} {v:.4f}" for k, v in rec["bits_per_byte"].items()) + lg,
              flush=True)
        out.append(rec)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    main()
