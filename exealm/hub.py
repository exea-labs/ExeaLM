"""Load a checkpoint in one line, from a local file or from the Hugging Face repo.

    import exealm
    model, tok = exealm.from_pretrained("17m/exealm_together_gated_seed0")

The name is a path under checkpoints/ in https://huggingface.co/exea-labs/ExeaLM (without ".pt"), or a local .pt file.
Downloads need `pip install huggingface_hub`; the tokenizer needs `pip install tokenizers`. These are research
checkpoints of a base model (results/README.md says what each one is): they continue text, they do not chat yet.
"""
import os

import torch

from .config import ModelConfig
from .model import ExeaLM, Llama

REPO = "exea-labs/ExeaLM"
TOKENIZER = "tokenizer/tokenizer.json"
NAIRR = "exea-labs/exealm-nairr"                        # the NAIRR study's released models: hf:<run>


def build_model(ck):
    """The model a checkpoint dict holds. Reads both formats: exealm.train.pretrain.save (which records the kind of
    model) and the experiment scripts' (which don't: a state dict with TONN layers or a chunk encoder is an ExeaLM)."""
    cfg = ModelConfig.from_dict(ck["cfg"])
    kind = ck.get("kind")
    if kind is None:
        kind = "tonn" if any(k.startswith(("layers.", "encoder.")) for k in ck["model"]) else "llama"
    model = ExeaLM(cfg, ck.get("specs")) if kind == "tonn" else Llama(cfg)
    model.load_state_dict(ck["model"])
    if getattr(model, "encoder", None) is not None:
        model.encoder.idf_ready = True                     # keep the word rarities saved in the checkpoint
    return model


def _download(filename, revision=None):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError("pip install huggingface_hub to download checkpoints, or pass a local .pt file") from e
    return hf_hub_download(REPO, filename, revision=revision)


def from_pretrained(name, device="cpu", tokenizer=True, revision=None):
    """Returns (model in eval mode, tokenizer). tokenizer: True for the project's published 32k tokenizer, a path to
    a tokenizer.json (or its folder), or False for None (for example a `tiny` checkpoint trained on bytes)."""
    if os.path.exists(name):
        ck = torch.load(name, map_location="cpu", weights_only=False)        # your own file: may hold training state
    else:
        if name.endswith(".pt"):
            name = name[:-3]
        path = _download((name if name.startswith("checkpoints/") else f"checkpoints/{name}") + ".pt", revision)
        ck = torch.load(path, map_location="cpu", weights_only=True)         # downloaded: tensors and plain data only
    model = build_model(ck).to(device).eval()
    tok = None
    if tokenizer:
        from .data.tokenizer import load
        tok = load(_download(TOKENIZER, revision) if tokenizer is True else tokenizer)
        if tok.get_vocab_size() != model.cfg.vocab_size:
            raise ValueError(f"the tokenizer has {tok.get_vocab_size()} tokens but the checkpoint was trained with "
                             f"{model.cfg.vocab_size}: pass the tokenizer it was trained with, or tokenizer=False")
    return model, tok


def _from_release(folder):
    """A released model folder (config.json and model.safetensors, as experiments/release/export_hf.py writes)."""
    import json
    from safetensors.torch import load_file
    c = json.load(open(os.path.join(folder, "config.json")))
    return build_model(dict(cfg=c["cfg"], kind=c["kind"], specs=c.get("specs"),
                            model=load_file(os.path.join(folder, "model.safetensors"))))


def _tokenizer_beside(folder):
    for p in (os.path.join(folder, "tokenizer.json"), os.path.join(folder, "tokenizer", "tokenizer.json")):
        if os.path.exists(p):
            return p
    return None


def load_ckpt(spec, device="cpu", revision=None):
    """(model in eval mode on device, path of its tokenizer or None, a short name) from any of:

        hf:<run>              a released NAIRR model, e.g. hf:ragpost_exealm_3b_final (exea-labs/exealm-nairr; the
                              study's tokenizer comes from the same repo's tokenizer/)
        runs/<run>            a run folder with model.pt (and, after exealm.train.sft, tokenizer.json beside it)
        path/model.pt         a checkpoint file (exealm.train.pretrain.save, or the experiment scripts' format)
        path/<run>            a released folder with config.json and model.safetensors
        17m/<name>            a name under checkpoints/ in exea-labs/ExeaLM (from_pretrained's names)

    The tokenizer path is a guess from where the weights came from; pass your own when it is None."""
    if spec.startswith("hf:"):
        from huggingface_hub import snapshot_download
        run = spec[3:].strip("/")
        root = snapshot_download(NAIRR, revision=revision, allow_patterns=[f"{run}/config.json",
                                                                          f"{run}/model.safetensors", "tokenizer/*"])
        if not os.path.exists(os.path.join(root, run, "model.safetensors")):
            raise FileNotFoundError(f"{NAIRR} has no {run}/model.safetensors")
        tok = os.path.join(root, "tokenizer", "tokenizer.json")
        return _from_release(os.path.join(root, run)).to(device).eval(), (tok if os.path.exists(tok) else None), run
    if os.path.isdir(spec):
        name = os.path.basename(os.path.normpath(spec))
        if os.path.exists(os.path.join(spec, "model.safetensors")):
            return _from_release(spec).to(device).eval(), _tokenizer_beside(spec), name
        path = os.path.join(spec, "model.pt")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return build_model(ck).to(device).eval(), _tokenizer_beside(spec), name
    if os.path.exists(spec):
        ck = torch.load(spec, map_location="cpu", weights_only=False)
        folder = os.path.dirname(os.path.abspath(spec))
        return build_model(ck).to(device).eval(), _tokenizer_beside(folder), os.path.basename(folder)
    model, _ = from_pretrained(spec, device, tokenizer=False, revision=revision)
    return model, _download(TOKENIZER, revision), spec
