"""Stage D scaffolding: RL with verifiable rewards (unit tests, exact answers, F1), as GRPO or rejection sampling.

A design-level skeleton: every piece runs and is tested on tiny models (tests/test_rl.py), nothing here has been run
at scale. It extends exealm/train/grpo.py (whose rewards, advantage and loss it reuses) with what docs/post_training.md
section 2.4 lists as missing:

    sampling        the stream decoder (exealm/infer.py): a task's prompt is read once and forked into the group, and
                    each new token costs one window, not the whole context
    tool rollouts   tasks with "tools" are rolled out by the agent loop (exealm/agent): the model may search the
                    library or run Python mid-answer; only the tokens it sampled are trained on, tool results are read
    rewards         "tests" (the share of asserts passed, in the sandbox), "code", "exact", "math", "f1"
    equal groups    a group whose rewards are all equal has zero advantage everywhere: it is skipped (--skip_equal 1);
                    --mixed_groups N draws further tasks until N groups have mixed rewards (at most --max_prompts)
    micro-batches   the loss passes go --micro rows at a time, weighted so the step equals one pass over all rows
    beta 0          no frozen reference copy is kept (half the memory at 3B)
    long rows       log-probs are read in windows of --window with the state carried, as the samples were drawn
    --mode rs       rejection sampling instead of GRPO: keep the samples whose reward is at least --rs_min and take
                    an SFT step on them (the loss of exealm/train/sft.py); the simplest baseline for GRPO
    --amp bf16      bfloat16 autocast for sampling, evals and the update, on an Apple GPU too (on by default for CUDA
                    only); the update's old log-probs are read in bfloat16 too, so the ratio starts at 1
    --save_best 1   at every eval write model.pt, and model_best.pt when the held-out reward is the best yet
                    (higher than the starting model's); per-card rewards are logged for convention tasks

    python -m exealm.train.rl --ckpt runs/sft_exealm_500m --data data/sft/conventions_rl.jsonl.gz --steps 300 \\
        --prompts 8 --group 8 --max_new_tokens 512 --allow_code_exec --out runs/rl_conventions_500m

Tasks: one per line, {"messages": [...], "answer": "...", "reward": "tests" | "code" | "exact" | "math" | "f1"},
optionally "tools": ["search", "python"] (with --library and --scratch). exealm/data/conventions.py writes tasks whose
card disagrees with the statement and whose tests check the statement's convention: the reward itself teaches the
model to follow the task over a retrieved entry.

Missing for 3B and 9B: sharding (FSDP), sampling in parallel with training, a vLLM-class decoder for long answers,
and a check that the sandbox's throughput keeps up with a step's group of code runs.
"""
import argparse
import contextlib
import copy
import gzip
import json
import os
import shutil
import time

import numpy as np
import torch

from ..chat_format import generation_prompt, render
from ..infer import StreamSession, window_logprobs, window_loss
from .grpo import CODE_REWARDS, REWARDS, group_advantages, grpo_loss


def load_tasks(path):
    """[{"messages", "answer", "reward", "tools"}]; unreadable lines are skipped and counted."""
    out, skipped = [], 0
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                msgs = r["messages"] if "messages" in r else [dict(role="user", content=r["prompt"])]
                ok = isinstance(r["answer"], str) and r.get("reward", "math") in REWARDS and msgs
            except (KeyError, TypeError, ValueError):
                ok = False
            if ok:
                out.append(dict(messages=msgs, answer=r["answer"], reward=r.get("reward", "math"),
                                tools=r.get("tools") or [], card=r.get("card")))
            else:
                skipped += 1
    return out, skipped


def sample(model, tok, task, group, window=512, max_new_tokens=256, temperature=1.0, top_k=None, generator=None):
    """`group` answers to one task with no tools: [(ids, mask, text)], mask 1 on the sampled tokens (and the
    <|im_end|> the model chose to end with). The prompt is read once and forked."""
    end = tok.token_to_id("<|im_end|>")
    prompt = render(task["messages"], tok)[0] + generation_prompt(tok)
    s = StreamSession(model, window).feed(prompt).fork(group)
    new = s.generate(max_new_tokens, temperature, top_k, stop=[end], generator=generator)
    out = []
    for c in new:
        scored = c + [end] if len(c) < max_new_tokens else c
        out.append((prompt + scored, [0] * len(prompt) + [1] * len(scored), tok.decode(c)))
    return out


def rollout(model, tok, task, group, tools, window=512, max_new_tokens=256, temperature=1.0, top_k=None,
            max_steps=4, seed=0):
    """`group` multi-turn answers with tools: [(ids, mask, final text)]. Each runs the agent loop; ids are every token
    the model read, mask marks the ones it sampled."""
    from ..agent import Agent, ModelBackend
    out = []
    for g in range(group):
        backend = ModelBackend(model, tok, window, max_new_tokens, temperature, top_k, seed=seed + g)
        res = Agent(backend, [t for t in tools if t.name in task["tools"]], system="", max_steps=max_steps).run(
            "", messages=list(task["messages"]))
        out.append((list(backend.session.ids[0]), list(backend.sampled), res["answer"] or ""))
    return out


def score(task, text):
    return float(REWARDS[task["reward"]](text, task["answer"]))


def _pad(rows, pad):
    width = max(len(i) for i, _ in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.long)
    for r, (i, m) in enumerate(rows):
        ids[r, :len(i)] = torch.tensor(i)
        mask[r, :len(m)] = torch.tensor(m)
    return ids, mask


def grpo_update(model, opt, rows, rewards, group, pad, ref=None, window=0, micro=0, epochs=1, clip_ratio=0.2,
                beta=0.0, clip=1.0, skip_equal=True, amp=None):
    """One GRPO update on sampled rows (grouped consecutively, `group` per task) and their rewards. Returns stats.
    Groups with equal rewards are dropped first (skip_equal); if none is left, nothing changes."""
    dev = next(model.parameters()).device
    r = torch.tensor(rewards, dtype=torch.float32).view(-1, group)
    keep = (r.max(1).values > r.min(1).values) if skip_equal else torch.ones(len(r), dtype=torch.bool)
    stats = dict(groups=len(r), groups_used=int(keep.sum()), reward=round(float(r.mean()), 4))
    if not keep.any():
        stats["loss"] = None
        return stats
    adv = group_advantages(r[keep].view(-1), group)
    used = [row for k, row in enumerate(rows) if keep[k // group]]
    ids, mask = _pad(used, pad)
    ids, mask, adv = ids.to(dev), mask.to(dev)[:, 1:], adv.to(dev)
    n = len(used)
    step = micro or n
    with torch.no_grad(), (torch.autocast(**amp) if amp else contextlib.nullcontext()):   # as the loss below reads them
        was = model.training
        model.eval()
        old = torch.cat([window_logprobs(model, ids[i:i + step], window) for i in range(0, n, step)])
        refp = torch.cat([window_logprobs(ref, ids[i:i + step], window) for i in range(0, n, step)]) \
            if (ref is not None and beta > 0) else old
        model.train(was)
    total = 0.0
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        for i in range(0, n, step):
            sl = slice(i, i + step)
            with torch.autocast(**amp) if amp else torch.enable_grad():
                lp = window_logprobs(model, ids[sl], window)
                loss = grpo_loss(lp, old[sl], refp[sl], adv[sl], mask[sl], clip_ratio, beta if ref is not None else 0)
            (loss * (len(ids[sl]) / n)).backward()
            total += float(loss.detach()) * len(ids[sl]) / n
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    stats["loss"] = round(total / epochs, 5)
    return stats


def rs_update(model, opt, rows, rewards, pad, min_reward=1.0, window=0, micro=0, clip=1.0, amp=None):
    """Rejection sampling: one SFT step on the rows whose reward is at least min_reward (the sampled tokens are the
    targets). Returns stats; with nothing kept, nothing changes."""
    dev = next(model.parameters()).device
    kept = [row for row, rw in zip(rows, rewards) if rw >= min_reward]
    stats = dict(samples=len(rows), kept=len(kept), reward=round(float(np.mean(rewards)), 4) if rewards else 0.0)
    if not kept:
        stats["loss"] = None
        return stats
    ids, mask = _pad(kept, pad)
    ids, mask = ids.to(dev), mask.to(dev)
    targets = max(1, int(mask[:, 1:].sum()))
    step = micro or len(kept)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, len(kept), step):
        with torch.autocast(**amp) if amp else torch.enable_grad():
            s, _ = window_loss(model, ids[i:i + step], mask[i:i + step], window)
        (s / targets).backward()
        total += float(s.detach()) / targets
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    stats["loss"] = round(total, 5)
    return stats


def task_order(rng, n, prompts, limit):
    """Up to `limit` distinct task indices below n. The first `prompts` are one draw, as without --mixed_groups; the
    random generator is used again only if a further one is asked for."""
    first = rng.choice(n, size=min(prompts, n), replace=False)
    yield from first
    if limit > prompts:
        yield from rng.permutation(np.setdiff1d(np.arange(n), first))[:limit - prompts]


def by_card(tasks, rewards):
    """Mean reward per convention card ("conflict", "agree", "none") for tasks that carry one, else {}."""
    out = {}
    for t, r in zip(tasks, rewards):
        if t.get("card"):
            out.setdefault(t["card"], []).append(r)
    return {k: round(float(np.mean(v)), 4) for k, v in sorted(out.items())}


@torch.no_grad()
def evaluate(model, tok, tasks, window, max_new_tokens, cards=None):
    """Mean reward of the greedy answer to each task (no tools). With a dict `cards`, also fills it with the mean per
    convention card."""
    rewards = [score(t, sample(model, tok, t, 1, window, max_new_tokens, temperature=0)[0][2]) for t in tasks]
    if cards is not None:
        cards.update(by_card(tasks, rewards))
    return float(np.mean(rewards))


def main(argv=None):
    from ..chat import load_chat_model
    from ..model import ExeaLM, count_params
    from .pretrain import make_optimizer, pick_device, save
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="a chat checkpoint (after exealm.train.sft)")
    ap.add_argument("--tokenizer", default="auto")
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--mode", default="grpo", choices=["grpo", "rs"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--mixed_groups", type=int, default=0,
                    help="grpo: after --prompts tasks, draw further ones until this many groups have mixed rewards "
                         "(0: never draw further); a high target makes the update larger, so set --micro")
    ap.add_argument("--max_prompts", type=int, default=32, help="most tasks a step may draw with --mixed_groups")
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro", type=int, default=0, help="rows per loss pass (0: all at once)")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--clip_ratio", type=float, default=0.2)
    ap.add_argument("--beta", type=float, default=0.0, help="KL weight; 0 keeps no reference copy")
    ap.add_argument("--skip_equal", type=int, default=1)
    ap.add_argument("--rs_min", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--library", default=None, help="for tasks with the search tool")
    ap.add_argument("--scratch", default=None, help="for tasks with the python and file tools")
    ap.add_argument("--max_steps", type=int, default=4, help="assistant turns per tool rollout")
    ap.add_argument("--allow_code_exec", action="store_true")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--save_best", type=int, default=0,
                    help="1: at every eval write model.pt, and copy it to model_best.pt when the held-out reward beats "
                         "every earlier one, the starting model's included (best.json says which step)")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "none"],
                    help="bfloat16 autocast for sampling, evals and the update: auto turns it on for CUDA; bf16 also "
                         "on Apple GPUs (MPS)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/rl")
    a = ap.parse_args(argv)
    if a.mixed_groups and a.mode == "rs":
        raise ValueError("--mixed_groups is for --mode grpo: rs trains on every sample that passes, mixed group or not")
    if a.mixed_groups and (a.group < 2 or not a.skip_equal):
        raise ValueError("--mixed_groups needs --group of at least 2 (one sample is never mixed) and --skip_equal 1 "
                         "(or the further equal groups dilute the loss)")
    if a.mixed_groups and a.max_prompts < max(a.prompts, a.mixed_groups):
        raise ValueError("--max_prompts must be at least --prompts and --mixed_groups")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = pick_device(a.device)
    model, tok = load_chat_model(a.ckpt, a.tokenizer, dev)
    tasks, skipped = load_tasks(a.data)
    if any(t["reward"] in CODE_REWARDS or "python" in t["tools"] for t in tasks) and not a.allow_code_exec:
        raise ValueError("these tasks run model-written code: pass --allow_code_exec (it runs in the sandbox)")
    if a.val:
        train, val = tasks, load_tasks(a.val)[0]
    else:
        n_val = max(1, int(len(tasks) * a.val_frac))
        train, val = tasks[:-n_val], tasks[-n_val:]
    tools = []
    if any(t["tools"] for t in train):
        from ..agent import open_library
        from ..agent.tools import default_tools
        tools = default_tools(a.scratch, open_library(a.library, tok) if a.library else None)
    ref = None
    if a.mode == "grpo" and a.beta > 0:
        ref = copy.deepcopy(model).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
    model.train()
    pad = tok.token_to_id("<|pad|>")
    opt = make_optimizer(model, a.lr, 0.0)
    use_amp = a.amp == "bf16" or (a.amp == "auto" and dev.type == "cuda")
    amp = dict(device_type=dev.type, dtype=torch.bfloat16) if use_amp else None
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(rec):
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    kind = "tonn" if isinstance(model, ExeaLM) else "llama"

    def amp_ctx():
        return torch.autocast(**amp) if amp else contextlib.nullcontext()

    cards = {}
    with amp_ctx():
        best = round(evaluate(model, tok, val, a.window, a.max_new_tokens, cards), 4)
    emit(dict(event="start", mode=a.mode, model=kind, params=count_params(model), tasks=len(train), val_tasks=len(val),
              skipped_lines=skipped, amp=bool(amp), val_reward=best, **({"val_by_card": cards} if cards else {})))

    def save_all(step, val_reward):
        """model.pt at every eval; model_best.pt when the held-out reward beats every earlier one (ties keep the
        earlier, so a run that never improves leaves no model_best.pt: the starting checkpoint is the best)."""
        nonlocal best
        save(os.path.join(a.out, "model.pt"), model, None, step, model.cfg, kind)
        tok.save(os.path.join(a.out, "tokenizer.json"))
        if val_reward > best:
            best = val_reward
            tmp = os.path.join(a.out, "model_best.tmp")
            shutil.copyfile(os.path.join(a.out, "model.pt"), tmp)
            os.replace(tmp, os.path.join(a.out, "model_best.pt"))
            shutil.copyfile(os.path.join(a.out, "tokenizer.json"), os.path.join(a.out, "tokenizer_best.json"))
            json.dump(dict(step=step, val_reward=val_reward), open(os.path.join(a.out, "best.json"), "w"))
            return True
        return False

    t0 = time.time()
    for step in range(a.steps):
        rows, rewards, drawn, mixed = [], [], [], 0
        for i, k in enumerate(task_order(rng, len(train), a.prompts, a.max_prompts if a.mixed_groups else a.prompts)):
            task = train[int(k)]
            with amp_ctx():
                got = rollout(model, tok, task, a.group, tools, a.window, a.max_new_tokens, a.temperature,
                              a.top_k or None, a.max_steps, seed=a.seed + step) if task["tools"] else \
                    sample(model, tok, task, a.group, a.window, a.max_new_tokens, a.temperature, a.top_k or None, gen)
            for ids, mask, text in got:
                rows.append((ids, mask))
                rewards.append(score(task, text))
                drawn.append(task)
            mixed += max(rewards[-a.group:]) > min(rewards[-a.group:])
            if i + 1 >= a.prompts and mixed >= a.mixed_groups:
                break
        t_sample = time.time()
        if a.mode == "grpo":
            st = grpo_update(model, opt, rows, rewards, a.group, pad, ref, a.window, a.micro, a.epochs,
                             a.clip_ratio, a.beta, a.clip, bool(a.skip_equal), amp)
        else:
            st = rs_update(model, opt, rows, rewards, pad, a.rs_min, a.window, a.micro, a.clip, amp)
        rec = dict(event="step", step=step + 1, secs=round(time.time() - t0, 1),
                   update_secs=round(time.time() - t_sample, 1), **st)
        if by_card(drawn, rewards):
            rec["reward_by_card"] = by_card(drawn, rewards)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            cards = {}
            with amp_ctx():
                rec["val_reward"] = round(evaluate(model, tok, val, a.window, a.max_new_tokens, cards), 4)
            if cards:
                rec["val_by_card"] = cards
            if a.save_best:
                rec["best"] = save_all(step + 1, rec["val_reward"])
        emit(rec)
    if not a.save_best:
        save(os.path.join(a.out, "model.pt"), model, None, a.steps, model.cfg, kind)
        tok.save(os.path.join(a.out, "tokenizer.json"))
    return model


if __name__ == "__main__":
    main()
