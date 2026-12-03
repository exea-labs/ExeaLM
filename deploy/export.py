"""A fine-tune's folder (model.pt, tokenizer.json) as a release folder the demo loads: config.json, model.safetensors
with the weights in bf16 (12 GB to 6 GB at 3B), tokenizer.json and log.jsonl.

    python deploy/export.py ~/exealm_work/agentic2_exealm_3b /models/exealm-3b-demo

exealm.hub.load_ckpt reads such a folder (config.json and model.safetensors, as experiments/release/export_hf.py
writes them) into a model of 32-bit parameters, so the answers are the same as from model.pt up to rounding the
weights to bf16; deploy/app.py --dtype bf16 then keeps them in bf16 in memory. Buffers (the TONN layers' measured
scales, the word rarities) stay 32-bit. Run it where the checkpoint is: loading a 3B checkpoint takes about 12 GB of
memory.
"""
import argparse
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exealm.hub import build_model  # noqa: E402


def export(src, out, dtype="bf16"):
    ck = torch.load(os.path.join(src, "model.pt"), map_location="cpu", weights_only=False)
    params = {n for n, _ in build_model(ck).named_parameters()}
    to = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    weights = {}
    for k, v in ck["model"].items():
        v = v.detach()
        if v.is_floating_point():
            v = v.to(to if k in params else torch.float32)
        weights[k] = v.contiguous().clone()                     # clone: no memory shared between tensors
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    save_file(weights, os.path.join(out, "model.safetensors"), metadata={"format": "pt", "dtype": dtype,
                                                                         "source": os.path.basename(src.rstrip("/"))})
    cfg = dict(run=os.path.basename(src.rstrip("/")), kind=ck.get("kind"), step=ck.get("step"), cfg=ck["cfg"],
               specs=ck.get("specs"), dtype=dtype, params=sum(weights[k].numel() for k in params if k in weights))
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "log.jsonl"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(out, f))
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="a folder with model.pt (and tokenizer.json)")
    ap.add_argument("out")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    a = ap.parse_args(argv)
    cfg = export(a.src, a.out, a.dtype)
    size = os.path.getsize(os.path.join(a.out, "model.safetensors")) / 1e9
    print(f"wrote {a.out}: {cfg['params'] / 1e9:.2f}B parameters in {a.dtype}, model.safetensors {size:.1f} GB")


if __name__ == "__main__":
    main()
