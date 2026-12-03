"""Post-training step 1: supervised fine-tuning (SFT) on conversations, so the base model learns to answer.

The loss counts only the tokens assistant turns write. The format is exealm/chat_format.py's: turns between
<|im_start|><|role|> and <|im_end|>, tool calls after <|tool_call|>, tool results (and library entries, marked
<|retrieved|>) in tool turns, which are read but not trained on.

    python -m exealm.train.sft --ckpt hf:ragpost_exealm_3b_final --data data/sft/mix_v1/train.jsonl.gz \
        --val data/sft/mix_v1/heldout.jsonl.gz --pack 1 --max_len 2048 --seq 512 --batch 32 --accum 4 --steps 2000 \
        --lr 1e-4 --out runs/sft_exealm_3b
    torchrun --nproc_per_node 4 -m exealm.train.sft ... --zero 1          # several GPUs, as pretraining

--ckpt takes anything exealm.hub.load_ckpt does: hf:<run> (the released NAIRR models, with their tokenizer), a run
folder, a .pt file. --chat_tokens 1 (the default) appends <|tool_call|> and the reserved tokens to the tokenizer and
gives the model their rows (the mean of the old rows; exealm/chat_format.py says why), and writes the tokenizer next
to model.pt, so `python -m exealm.chat --ckpt <out>` finds it.

What it shares with pretraining (exealm/train/pretrain.py): the optimizer (AdamW, or ZeRO-1 with --zero 1 on several
processes), the warmup-stable-decay schedule, DistributedDataParallel under torchrun with --batch the total over all
processes and every process drawing the same batches, --accum, bf16 autocast on CUDA, and the stream: with --seq S a
row longer than S tokens is read as windows of S with the state carried and the gradient through it (--stream in
pretraining). The loss is the mean over every assistant token of the step, whatever process or micro-batch it is in.

Rows: --pack 0 gives every conversation its own row, cut to --max_len and padded (rows of similar length batched
together). --pack 1 packs whole conversations into rows of --max_len tokens, separated by <|endoftext|>
(best fit within pools of conversations), so few tokens are padding. A packed conversation can read the one before it
in its row, as pretraining's documents do; nothing is trained on across the seam.

Memory and stopping: --micro_rows R runs the backward pass R rows at a time, the same batches and gradient (TONN's
running output size is then measured on R rows, as it is on each process under DDP). --save_opt 1 keeps AdamW's state in
<out>/opt.pt; a stopped run continues with --ckpt <out>/model.pt --start_step <its last save> --opt_state <out>/opt.pt
and otherwise the same flags (it skips the batches already trained on), or with --rewarm K instead of --opt_state when
the state was not kept.

Library entries before the question: rows built by exealm/data/sft_build.py already hold them (the RAG post-training
layout). --library adds them here instead, for a share of the conversations that have none (--retrieve_frac, with
--wrong_frac of those given another question's entries).

Data: one conversation per line of a .jsonl or .jsonl.gz file, {"messages": [...]} or the ShareGPT form
{"conversations": [{"from": "human" | "gpt" | "system", "value": ...}]}.

With --swarm N (N > 1), each line instead holds {"agents": [<conversation>, ...]} with N conversations in agent order.
Consecutive rows from the same task share a board. Only the assistant tokens of --answer_agent (zero-based, default 0)
are supervised. --batch counts tasks, and only posts from earlier chunks are visible to the answering agent. Swarm SFT
runs on one process, one task per row, without the chat tokens.
"""
import argparse
import gzip
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..memory import MemoryContext

from ..chat_format import ROLE  # noqa: E402  (the format lives in exealm/chat_format.py)


def format_chat(messages, tok):
    """messages: [{"role": ..., "content": ...}], with tool calls as exealm/chat_format.py describes. Returns token ids
    and a loss mask (1 on the tokens assistant turns write)."""
    from ..chat_format import render
    return render(messages, tok)


def sft_loss(model, ids, mask, mem=None):
    """ids, mask (B, T+1). Mean next-token loss over positions whose TARGET is an assistant token."""
    logits = model(ids[:, :-1], mem)[0]
    tgt = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


FROM = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system",
        "tool": "tool"}


def _read_messages(rec):
    """A record's messages, keeping a tool call and the "train" flag of assistant turns (exealm/chat_format.py)."""
    from ..chat_format import check_messages
    if "messages" in rec:
        msgs = []
        for m in rec["messages"]:
            msg = dict(role=m["role"], content=m["content"])
            msg.update({k: m[k] for k in ("tool_call", "train") if m.get(k) is not None})
            msgs.append(msg)
    else:
        msgs = [dict(role=FROM[m["from"]], content=m["value"]) for m in rec["conversations"]]
    if not msgs or not all(m["role"] in ROLE and isinstance(m["content"], str) for m in msgs):
        raise ValueError("expected a nonempty conversation with valid roles and string content")
    check_messages(msgs)
    return msgs


def _has_answer(msgs):
    return any(m["role"] == "assistant" and m.get("train", True) and (m["content"].strip() or m.get("tool_call"))
               for m in msgs)


def load_conversations(path, swarm=1, answer_agent=0):
    """Read solo conversations or whole swarms. Skip malformed records and records missing the answer."""
    out, skipped = [], 0
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if swarm > 1:
                    agents = rec["agents"]
                    if not isinstance(agents, list) or len(agents) != swarm:
                        raise ValueError("wrong number of agents")
                    example = [_read_messages(agent) for agent in agents]
                    msgs = example[answer_agent]
                else:
                    example = msgs = _read_messages(rec)
                ok = _has_answer(msgs)
            except (KeyError, TypeError, ValueError):
                ok = False
            if ok:
                out.append(example)
            else:
                skipped += 1
    return out, skipped


def encode(conversations, tok, max_len):
    """[(ids, mask)] as lists, cut to max_len tokens. A conversation whose kept part holds no assistant token is
    dropped (its answer started after the cut)."""
    out = []
    for msgs in conversations:
        ids, mask = format_chat(msgs, tok)
        ids, mask = ids[:max_len], mask[:max_len]
        if len(ids) >= 2 and any(mask[1:]):
            out.append((ids, mask))
    return out


def encode_swarms(tasks, tok, max_len, answer_agent):
    """Keep all agent inputs but supervise only the answering row. Drop a whole task if its answer is cut."""
    out = []
    for agents in tasks:
        rows = []
        for i, msgs in enumerate(agents):
            ids, mask = format_chat(msgs, tok)
            ids, mask = ids[:max_len], mask[:max_len]
            rows.append((ids, mask if i == answer_agent else [0] * len(ids)))
        if any(rows[answer_agent][1][1:]):
            out.append(rows)
    return out


def _width(example, swarm):
    return max(len(ids) for ids, _ in example) if swarm > 1 else len(example[0])


def pad_batch(examples, pad, swarm=1):
    """Right-pad rows and keep each task's agents consecutive."""
    if swarm > 1:
        examples = [row for task in examples for row in task]
    width = max(len(i) for i, _ in examples)
    ids = torch.full((len(examples), width), pad, dtype=torch.long)
    mask = torch.zeros(len(examples), width, dtype=torch.long)
    for r, (i, m) in enumerate(examples):
        ids[r, :len(i)] = torch.tensor(i)
        mask[r, :len(m)] = torch.tensor(m)
    return ids, mask


def batches(examples, batch, rng, pad, pool=50, swarm=1):
    """Endless (ids, mask) batches. Shuffles, then sorts by length inside pools of `pool` batches, so the rows of a
    batch have similar lengths; the batches of a pool come in random order."""
    while True:
        order = rng.permutation(len(examples))
        for p in range(0, len(order), batch * pool):
            chunk = sorted(order[p:p + batch * pool], key=lambda k: _width(examples[k], swarm))
            groups = [chunk[b:b + batch] for b in range(0, len(chunk), batch)]
            for g in rng.permutation(len(groups)):
                yield pad_batch([examples[k] for k in groups[g]], pad, swarm)


@torch.no_grad()
def evaluate(model, examples, batch, pad, device, mem=None):
    """Mean loss per assistant token over all the examples (each token counted once)."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    swarm = mem.swarm_size if mem is not None else 1
    order = sorted(range(len(examples)), key=lambda k: _width(examples[k], swarm))
    for b in range(0, len(order), batch):
        ids, mask = pad_batch([examples[k] for k in order[b:b + batch]], pad, swarm)
        n = int(mask[:, 1:].sum())
        total += float(sft_loss(model, ids.to(device), mask.to(device), mem)) * n
        count += n
    model.train(was_training)
    return total / max(1, count)


def pack_rows(examples, row_len, rng, eot, pool=4096):
    """Whole conversations packed into rows of at most row_len tokens, best fit within pools: [(ids, mask)]. Each
    conversation shorter than a row is followed by <|endoftext|> (mask 0). examples: [(ids, mask)], each already cut
    to row_len."""
    order = rng.permutation(len(examples))
    rows = []
    for p in range(0, len(order), pool):
        part = sorted(order[p:p + pool], key=lambda k: -len(examples[k][0]))
        open_rows = []                                       # [ids, mask]
        for k in part:
            ids, mask = examples[k]
            sep = len(ids) < row_len
            need = len(ids) + sep
            best = None
            for r in open_rows:
                room = row_len - len(r[0])
                if room >= need and (best is None or room < row_len - len(best[0])):
                    best = r
            if best is None:
                best = [[], []]
                open_rows.append(best)
            best[0] += list(ids) + [eot] * sep
            best[1] += list(mask) + [0] * sep
        rows += [(r[0], r[1]) for r in open_rows]
    return rows


def packed_batches(examples, batch, row_len, rng, pad, eot, pool=4096):
    """Endless (ids, mask) batches of packed rows; every pass over the data packs it anew in a new order."""
    while True:
        rows = pack_rows(examples, row_len, rng, eot, pool)
        for b in rng.permutation(len(rows) // batch) if len(rows) >= batch else [0]:
            yield pad_batch([rows[(b * batch + i) % len(rows)] for i in range(batch)], pad)


@torch.no_grad()
def evaluate_windows(model, examples, batch, pad, device, window=0):
    """Mean loss per assistant token over the examples, reading rows in windows of `window` tokens (0: whole)."""
    from ..infer import window_loss
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    order = sorted(range(len(examples)), key=lambda k: len(examples[k][0]))
    for b in range(0, len(order), batch):
        ids, mask = pad_batch([examples[k] for k in order[b:b + batch]], pad)
        loss, n = window_loss(model, ids.to(device), mask.to(device), window)
        total += float(loss)
        count += n
    model.train(was_training)
    return total / max(1, count)


def load_start(spec, tokenizer, chat_tokens):
    """(model, tokenizer, kind) to start SFT from: the checkpoint, its tokenizer (or the one named), with the chat
    tokens added to both if asked and missing."""
    from ..chat_format import chat_tokenizer, extend_vocab, has_chat_tokens, tokenizer_for
    from ..data.tokenizer import load
    from ..hub import load_ckpt
    from ..model import ExeaLM
    model, found, _ = load_ckpt(spec, "cpu")
    path = found if tokenizer == "auto" else tokenizer
    if path is None:
        if not os.path.exists("tokenizer"):
            raise ValueError(f"no tokenizer came with {spec}: pass --tokenizer")
        path = "tokenizer"
    tok = tokenizer_for(load(path), model.cfg.vocab_size)
    if chat_tokens and not has_chat_tokens(tok):
        tok = chat_tokenizer(tok)
        extend_vocab(model, tok.get_vocab_size())
    for t in ("<|im_start|>", "<|im_end|>", "<|pad|>", "<|endoftext|>", *ROLE.values()):
        if tok.token_to_id(t) is None:
            raise ValueError(f"the tokenizer has no {t} token (train it with exealm.data.tokenizer)")
    return model, tok, "tonn" if isinstance(model, ExeaLM) else "llama"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="the checkpoint to start from (exealm.hub.load_ckpt: hf:<run>, ...)")
    ap.add_argument("--tokenizer", default="auto", help="'auto' (the checkpoint's own) or the tokenizer it was "
                                                        "trained with")
    ap.add_argument("--chat_tokens", type=int, default=1, help="1: add <|tool_call|> and the reserved tokens")
    ap.add_argument("--data", required=True, help="conversations, .jsonl or .jsonl.gz")
    ap.add_argument("--val", default=None, help="held-out conversations (default: the last --val_frac of --data)")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16, help="rows per micro-batch, the total over all processes "
                                                          "(swarm: tasks per batch)")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step")
    ap.add_argument("--pack", type=int, default=0, help="1: pack whole conversations into rows of --max_len")
    ap.add_argument("--seq", type=int, default=0, help="read rows in windows of this many tokens with the stream "
                                                       "state carried (0: a row in one pass)")
    ap.add_argument("--swarm", type=int, default=1, help="agents per board (1 takes solo conversations)")
    ap.add_argument("--answer_agent", type=int, default=0, help="zero-based index of the supervised agent")
    ap.add_argument("--max_len", type=int, default=1024, help="tokens per row; longer conversations are cut")
    ap.add_argument("--lr", type=float, default=3e-4, help="lower than pretraining's: the model already knows text")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--decay_frac", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--zero", type=int, default=0, help="1: split AdamW's state between processes (ZeRO-1)")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "none"],
                    help="bfloat16 autocast: auto turns it on for CUDA; bf16 also on Apple GPUs (MPS) and the CPU")
    ap.add_argument("--library", default=None, help="add library entries before the question (sft_build.py)")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--retrieve_frac", type=float, default=0.5)
    ap.add_argument("--wrong_frac", type=float, default=0.25)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=0, help="also write <out>/model.pt every this many steps "
                                                              "(weights only, for long runs; 0: only at the end)")
    ap.add_argument("--micro_rows", type=int, default=0,
                    help="rows per forward and backward pass (0: the whole micro-batch). Same batches, same "
                         "gradient, less memory: the 3B on the Mac Studio ran 2.7x slower at 8 rows of 2048 tokens")
    ap.add_argument("--save_opt", type=int, default=0, help="1: also write AdamW's state to <out>/opt.pt at each save")
    ap.add_argument("--start_step", type=int, default=0,
                    help="continue a run stopped after this many steps (--ckpt its model.pt, the same data, seed, "
                         "--batch, --accum, --steps): skips the batches it trained on, keeps its learning-rate schedule")
    ap.add_argument("--opt_state", default=None, help="with --start_step: the run's opt.pt (from --save_opt)")
    ap.add_argument("--rewarm", type=int, default=0,
                    help="with --start_step and no --opt_state: ramp the learning rate up over this many steps, as "
                         "AdamW starts again from empty moments")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/sft")
    a = ap.parse_args(argv)
    if a.swarm < 1 or not 0 <= a.answer_agent < a.swarm:
        ap.error("--swarm must be positive and --answer_agent must be in [0, --swarm)")
    if a.batch < 1 or a.accum < 1:
        ap.error("--batch and --accum must be positive")
    if a.micro_rows < 0 or not 0 <= a.start_step < a.steps:
        ap.error("--micro_rows must be >= 0 and --start_step in [0, --steps)")
    if a.opt_state and not a.start_step:
        ap.error("--opt_state needs --start_step")
    if a.swarm > 1:
        return _swarm_main(a)
    return _solo_main(a)


def _solo_main(a):
    import contextlib
    from ..model import count_params
    from .pretrain import dist_setup, in_sync, lr_at, make_optimizer, pick_device, save, sync_from_rank0, \
        zero_optimizer
    from ..infer import window_loss
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)                  # the same on every process: the same batches
    rank, world, dev = dist_setup(pick_device(a.device))
    if a.batch % world:
        raise ValueError(f"--batch {a.batch} is the total over {world} processes: use a multiple of {world}")
    per = a.batch // world
    model, tok, kind = load_start(a.ckpt, a.tokenizer, a.chat_tokens)
    pad, eot = tok.token_to_id("<|pad|>"), tok.token_to_id("<|endoftext|>")
    model = model.to(dev).train()

    def load_examples(path, attach):
        rows, skipped = load_conversations(path)
        if attach and a.library:
            from ..agent.library import open_library
            from ..data.sft_build import attach_entries
            wrapped = attach_entries([dict(messages=m) for m in rows], open_library(a.library, tok), a.topk,
                                     a.retrieve_frac, a.wrong_frac, seed=a.seed)
            rows = [w["messages"] for w in wrapped]
        examples = encode(rows, tok, a.max_len)
        return examples, skipped, len(rows) - len(examples)

    train, skipped, dropped = load_examples(a.data, True)
    if a.val:
        val, _, _ = load_examples(a.val, False)
    else:
        n_val = max(1, int(len(train) * a.val_frac))
        train, val = train[:-n_val], train[-n_val:]
    if not train or not val:
        raise ValueError("no usable train or validation examples: each needs an assistant turn inside the first "
                         "--max_len tokens")
    log = None
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        log = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(rec):
        if rank:
            return
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    val_loss = evaluate_windows(model, val, a.batch, pad, dev, a.seq) if rank == 0 else None
    emit(dict(event="start", model=kind, params=count_params(model), device=str(dev), processes=world,
              conversations=len(train), val_conversations=len(val), skipped_lines=skipped, dropped_after_cut=dropped,
              vocab_size=model.cfg.vocab_size, pack=a.pack, max_len=a.max_len, seq=a.seq, batch=a.batch,
              accum=a.accum, micro_rows=a.micro_rows or per, start_step=a.start_step,
              val_loss=round(val_loss, 4) if val_loss is not None else None))
    zero = a.zero and world > 1
    if zero and (a.save_opt or a.opt_state):
        raise ValueError("--save_opt and --opt_state are for one process or plain DDP, not --zero")
    opt = zero_optimizer(model, a.lr, a.wd, fused=dev.type == "cuda") if zero else \
        make_optimizer(model, a.lr, a.wd, fused=dev.type == "cuda")
    if a.opt_state:
        from .pretrain import place_optimizer_state
        opt.load_state_dict(torch.load(a.opt_state, map_location=dev, weights_only=False)["opt"])
        place_optimizer_state(opt)

    def save_all(step):
        save(os.path.join(a.out, "model.pt"), model, None, step, model.cfg, kind)
        tok.save(os.path.join(a.out, "tokenizer.json"))
        if a.save_opt:
            tmp = os.path.join(a.out, "opt.pt.tmp")
            torch.save(dict(opt=opt.state_dict(), step=step), tmp)
            os.replace(tmp, os.path.join(a.out, "opt.pt"))
    warmup = a.warmup if a.warmup is not None else max(1, min(500, a.steps // 20))
    use_amp = a.amp == "bf16" or (a.amp == "auto" and dev.type == "cuda")
    amp = dict(device_type=dev.type, dtype=torch.bfloat16) if use_amp else None
    stream = packed_batches(train, a.batch, a.max_len, rng, pad, eot) if a.pack else \
        batches(train, a.batch, rng, pad)
    net = model
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel
        net = DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None,
                                      find_unused_parameters=kind == "tonn", gradient_as_bucket_view=True)
    for _ in range(a.start_step * a.accum):                  # the batches the stopped run trained on
        next(stream)
    rows = a.micro_rows or per
    losses, filled, t0, tick = [], [], time.time(), time.time()
    n_tok = 0
    for step in range(a.start_step, a.steps):
        ramp = min(1.0, (step - a.start_step + 1) / a.rewarm) if (a.start_step and a.rewarm) else 1.0
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, warmup, a.decay_frac) * ramp
        micro = [next(stream) for _ in range(a.accum)]        # the same on every process
        total = max(1, sum(int(m[:, 1:].sum()) for _, m in micro))
        opt.zero_grad(set_to_none=True)
        done = 0.0
        for k, (ids, mask) in enumerate(micro):
            filled.append(float((ids != pad).float().mean()))
            n_tok += ids.numel()
            ids, mask = ids[rank * per:(rank + 1) * per].to(dev), mask[rank * per:(rank + 1) * per].to(dev)
            for j in range(0, per, rows):
                last = k == a.accum - 1 and j + rows >= per
                sync = net.no_sync() if world > 1 and not last else contextlib.nullcontext()
                with sync:
                    with torch.autocast(**amp) if amp else torch.enable_grad():
                        loss_sum, _ = window_loss(net, ids[j:j + rows], mask[j:j + rows], a.seq)
                    (loss_sum * (world / total)).backward()   # DDP averages over processes: the step's token mean
                done += float(loss_sum.detach()) / total
        if world > 1:
            import torch.distributed as dist
            t = torch.tensor([done], dtype=torch.float64, device=dev)
            dist.all_reduce(t)
            done = float(t[0])
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        losses.append(done)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            same = True
            if world > 1:
                same = in_sync(model, dev)
                if not same:
                    sync_from_rank0(model, opt, dev)
            if rank == 0:
                v = evaluate_windows(model, val, a.batch, pad, dev, a.seq)
                rec = dict(event="eval", step=step + 1, train_loss=round(sum(losses) / len(losses), 4),
                           val_loss=round(v, 4), val_bits_per_token=round(v / math.log(2), 4),
                           lr=round(opt.param_groups[0]["lr"], 6), secs=round(time.time() - t0, 1),
                           tokens_per_sec=round(n_tok / max(time.time() - tick, 1e-9)),
                           row_fill=round(sum(filled) / len(filled), 3))
                if world > 1:
                    rec["processes_in_sync"] = same
                emit(rec)
            losses, filled, n_tok, tick = [], [], 0, time.time()
        if a.save_every and rank == 0 and (step + 1) % a.save_every == 0 and step + 1 < a.steps:
            save_all(step + 1)
            emit(dict(event="save", step=step + 1))
    if rank == 0:
        save_all(a.steps)
        if a.save_every:                                  # every save logged, the last too (keep_best.py reads them)
            emit(dict(event="save", step=a.steps))
    if world > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    return model


def _swarm_main(a):
    """Swarm SFT (--swarm N > 1): one process, one task per row, the base vocabulary."""
    from ..hub import build_model
    from ..model import ExeaLM, count_params
    from .pretrain import lr_at, make_optimizer, pick_device, save
    from ..data.tokenizer import load
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 or a.accum != 1 or a.pack or a.seq:
        raise ValueError("swarm SFT runs on one process, without --accum, --pack or --seq")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = pick_device(a.device)
    tok = load("tokenizer" if a.tokenizer == "auto" else a.tokenizer)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck)
    if not isinstance(model, ExeaLM) or not any("AG" in layer for layer in model.architecture()):
        raise ValueError("swarm SFT requires an ExeaLM checkpoint with an AG board circuit")
    if tok.get_vocab_size() != model.cfg.vocab_size:
        raise ValueError(f"the tokenizer has {tok.get_vocab_size()} tokens but the checkpoint was trained with "
                         f"{model.cfg.vocab_size}")
    for t in ("<|im_start|>", "<|im_end|>", "<|pad|>", *ROLE.values()):
        if tok.token_to_id(t) is None:
            raise ValueError(f"the tokenizer has no {t} token (train it with exealm.data.tokenizer)")
    pad = tok.token_to_id("<|pad|>")
    model = model.to(dev).train()
    mem = MemoryContext(swarm_size=a.swarm)

    def load_examples(path):
        rows, skipped = load_conversations(path, a.swarm, a.answer_agent)
        examples = encode_swarms(rows, tok, a.max_len, a.answer_agent)
        return examples, skipped, len(rows) - len(examples)

    train, skipped, dropped = load_examples(a.data)
    if a.val:
        val, _, _ = load_examples(a.val)
    else:
        n_val = max(1, int(len(train) * a.val_frac))
        train, val = train[:-n_val], train[-n_val:]
    if not train or not val:
        raise ValueError("no usable train or validation examples: the answering agent needs an assistant turn "
                         "inside the first --max_len tokens")

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(rec):
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    emit(dict(event="start", model="tonn", params=count_params(model), device=str(dev), swarms=len(train),
              val_swarms=len(val), swarm_size=a.swarm, answer_agent=a.answer_agent, skipped_lines=skipped,
              dropped_after_cut=dropped, val_loss=round(evaluate(model, val, a.batch, pad, dev, mem), 4)))
    opt = make_optimizer(model, a.lr, a.wd)
    warmup = a.warmup if a.warmup is not None else max(1, min(500, a.steps // 20))
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else None
    stream = batches(train, a.batch, rng, pad, swarm=a.swarm)
    losses, t0 = [], time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, warmup, a.decay_frac)
        ids, mask = next(stream)
        with torch.autocast(**amp) if amp else torch.enable_grad():
            loss = sft_loss(model, ids.to(dev), mask.to(dev), mem)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            v = evaluate(model, val, a.batch, pad, dev, mem)
            emit(dict(event="eval", step=step + 1, train_loss=round(sum(losses) / len(losses), 4),
                      val_loss=round(v, 4), val_bits_per_token=round(v / math.log(2), 4),
                      lr=round(opt.param_groups[0]["lr"], 6), secs=round(time.time() - t0, 1)))
            losses = []
    save(os.path.join(a.out, "model.pt"), model, opt, a.steps, model.cfg, "tonn")
    return model


if __name__ == "__main__":
    main()
