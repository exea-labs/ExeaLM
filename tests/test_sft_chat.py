"""SFT in the chat format: packing, the chat tokens added to model and tokenizer, windows, accumulation, entries
from a library, and several processes training like one."""
import json
import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("tokenizers")
import _tiny  # noqa: E402
from exealm.chat import load_chat_model  # noqa: E402
from exealm.chat_format import TOOL_CALL, chat_tokenizer  # noqa: E402
from exealm.train import sft  # noqa: E402
from exealm.train.pretrain import save  # noqa: E402


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("sftchat")
    tok = _tiny.tokenizer(d)
    m = _tiny.model(tok.get_vocab_size())
    save(str(d / "base.pt"), m, None, 0, m.cfg, "tonn")
    m = _tiny.model(tok.get_vocab_size(), "llama")
    save(str(d / "llama.pt"), m, None, 0, m.cfg, "llama")
    rng = np.random.default_rng(0)
    rows = _tiny.word_conversations(300, rng)
    call = dict(role="assistant", content="", tool_call=dict(name="search", arguments=dict(query="red")))
    rows += [dict(messages=[dict(role="user", content="find red"), call, dict(role="tool", content="apple"),
                            dict(role="assistant", content="apple")])] * 20
    with open(d / "data.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return d, tok


def test_pack_rows_keeps_conversations_whole():
    rng = np.random.default_rng(0)
    ex = [([k] * n, [0] + [1] * (n - 1)) for k, n in enumerate([5, 9, 3, 7, 12, 2, 16, 4] * 3)]
    rows = sft.pack_rows(ex, 16, rng, eot=99)
    assert all(len(i) <= 16 and len(i) == len(m) for i, m in rows)
    got = sorted(sum(1 for t in i if t == k) for i, _ in rows for k in set(i) - {99})
    assert sum(got) == sum(len(e[0]) for e in ex)                         # every token, once
    for i, m in rows:
        for k in set(i) - {99}:                                          # one conversation sits in one run
            pos = [p for p, t in enumerate(i) if t == k]
            assert pos == list(range(pos[0], pos[0] + len(pos))) or len(pos) % len(ex[k][0]) == 0
        assert all(m[p] == 0 for p, t in enumerate(i) if t == 99)
    assert len(rows) <= 1 + sum(len(e[0]) + 1 for e in ex) // 16 + 2       # close to full


def test_packed_windowed_sft_with_chat_tokens_learns_and_saves_its_tokenizer(base, tmp_path):
    d, tok = base
    out = tmp_path / "run"
    sft.main(["--ckpt", str(d / "base.pt"), "--tokenizer", str(d / "tokenizer"), "--data", str(d / "data.jsonl"),
              "--steps", "120", "--batch", "8", "--accum", "2", "--pack", "1", "--max_len", "64", "--seq", "16",
              "--lr", "3e-3", "--eval_every", "40", "--device", "cpu", "--out", str(out)])
    log = [json.loads(line) for line in open(out / "log.jsonl")]
    assert log[0]["vocab_size"] == chat_tokenizer(tok).get_vocab_size() and log[0]["pack"] == 1
    assert log[-1]["val_loss"] < 0.3 * log[0]["val_loss"] and log[-1]["row_fill"] > 0.6
    model, t = load_chat_model(str(out))                                  # the run folder: model and tokenizer
    assert t.token_to_id(TOOL_CALL) == tok.get_vocab_size() and model.cfg.vocab_size == t.get_vocab_size()
    from exealm.agent import ModelBackend
    b = ModelBackend(model, t, window=16, max_new_tokens=6, temperature=0)
    said = [b.reply([dict(role="user", content=w)])[0]["content"].strip() for w in _tiny.WORDS]
    assert sum(s == _tiny.REPLY[w] for s, w in zip(said, _tiny.WORDS)) >= 5
    b.gen["max_new_tokens"] = 48                                          # room for the call's JSON
    msg, err = b.reply([dict(role="user", content="find red")])
    assert err is None and msg.get("tool_call") == dict(name="search", arguments=dict(query="red"))


def test_library_entries_are_added_before_questions(base, tmp_path):
    d, _ = base
    lib = tmp_path / "lib.jsonl"
    lib.write_text("\n".join(json.dumps(dict(title=w, text=f"{w} {r}")) for w, r in _tiny.REPLY.items()))
    out = tmp_path / "run"
    sft.main(["--ckpt", str(d / "base.pt"), "--tokenizer", str(d / "tokenizer"), "--data", str(d / "data.jsonl"),
              "--steps", "2", "--batch", "4", "--library", str(lib), "--retrieve_frac", "1.0", "--device", "cpu",
              "--out", str(out)])
    start = json.loads(open(out / "log.jsonl").readline())
    assert start["conversations"] > 0


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world, port, argv, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(world), RANK=str(rank),
                      LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    model = sft.main(argv)
    torch.save({n: p.detach().clone() for n, p in model.named_parameters()}, os.path.join(out, f"rank{rank}.pt"))


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="needs gloo")
@pytest.mark.parametrize("kind", ["llama", "tonn"])
def test_two_processes_train_like_one(base, tmp_path, monkeypatch, kind):
    """--batch 4 over 2 processes, --accum 2, packed rows read in windows: the processes stay one model and take one
    process's steps. A Llama matches to float rounding; ExeaLM's TONN layer measures its running output size on each
    process's own rows (as in pretraining, tests/test_ddp.py), so it may differ more."""
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    d, _ = base
    ckpt = d / ("base.pt" if kind == "tonn" else "llama.pt")
    args = ["--ckpt", str(ckpt), "--tokenizer", str(d / "tokenizer"), "--data", str(d / "data.jsonl"),
            "--steps", "6", "--batch", "4", "--accum", "2", "--pack", "1", "--max_len", "48", "--seq", "16",
            "--lr", "1e-3", "--eval_every", "6", "--device", "cpu"]
    one = tmp_path / "one"
    one.mkdir()
    torch.set_num_threads(1)
    single = sft.main(args + ["--out", str(one)])
    two = tmp_path / "two"
    two.mkdir()
    mp.spawn(worker, args=(2, free_port(), args + ["--out", str(two)], str(two)), nprocs=2, join=True)
    a, b = torch.load(two / "rank0.pt"), torch.load(two / "rank1.pt")
    far = 0.0
    for n, p in single.named_parameters():
        assert torch.equal(a[n], b[n]), n
        far = max(far, float((a[n] - p.detach()).abs().max()))
    assert far < (1e-4 if kind == "llama" else 5e-2), far
    ev = [json.loads(line) for line in open(two / "log.jsonl") if '"eval"' in line]
    assert all(e["processes_in_sync"] for e in ev)


@pytest.mark.parametrize("kind", ["llama", "tonn"])
def test_smaller_micro_rows_and_a_resumed_run_train_like_one_run(base, tmp_path, kind):
    """--micro_rows splits each micro-batch for the backward pass: the same gradient (TONN's running output size is
    measured on the smaller chunks, as on several processes). A run stopped after 3 steps with --save_opt and continued
    with --start_step 3 --opt_state ends where the unbroken run ends."""
    d, _ = base
    ckpt = str(d / ("base.pt" if kind == "tonn" else "llama.pt"))
    common = ["--data", str(d / "data.jsonl"), "--batch", "4", "--accum", "2", "--pack", "1", "--max_len", "48",
              "--seq", "16", "--lr", "1e-3", "--warmup", "1", "--decay_frac", "0", "--eval_every", "100",
              "--device", "cpu"]
    torch.set_num_threads(1)
    tok = ["--tokenizer", str(d / "tokenizer")]
    whole = sft.main(["--ckpt", ckpt, "--steps", "6", "--out", str(tmp_path / "whole")] + tok + common)
    split = sft.main(["--ckpt", ckpt, "--steps", "6", "--micro_rows", "1", "--out", str(tmp_path / "split")] + tok +
                     common)
    sft.main(["--ckpt", ckpt, "--steps", "3", "--save_opt", "1", "--out", str(tmp_path / "half")] + tok + common)
    assert (tmp_path / "half" / "opt.pt").exists()
    resumed = sft.main(["--ckpt", str(tmp_path / "half" / "model.pt"), "--steps", "6", "--start_step", "3",
                        "--opt_state", str(tmp_path / "half" / "opt.pt"), "--out", str(tmp_path / "resumed")] + common)
    ref = dict(whole.named_parameters())
    far = lambda m: max(float((p.detach() - ref[n].detach()).abs().max()) for n, p in m.named_parameters())
    assert far(split) < (1e-4 if kind == "llama" else 5e-2), far(split)
    assert far(resumed) < 1e-5, far(resumed)
    start = json.loads(open(tmp_path / "resumed" / "log.jsonl").readline())
    assert start["start_step"] == 3 and start["micro_rows"] == 4
    assert json.loads(open(tmp_path / "split" / "log.jsonl").readline())["micro_rows"] == 1
