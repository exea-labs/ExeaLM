"""A first check of a chat checkpoint after SFT: does it write working code, follow the task over a retrieved card, and
answer library questions? Greedy answers from the stream decoder (exealm/infer.py), scored with the RL rewards.

    conventions   fresh convention-conflict tasks (exealm/data/conventions.py, a seed no training set used): the
                  share whose tests pass, run in the sandbox, by card: conflict (the card states the rival
                  convention), agree, none. The lesson of README sections 44 and 45 is "conflict close to none".
                  The same 12 families as training, so this shows the families were learned.
    held-out families   the same for 6 families no training set uses (HELDOUT_FAMILIES): does following the task
                  over the card carry over to conventions the model has never seen?
    RL families   with --rl_families: the same for the 14 families RL trains on (RL_FAMILIES), on fresh tasks
    library       held-out topics of library v2's written tier (never trained on): token F1 of the first line of the
                  answer against the reference, with the entry in a tool turn before the question and without it

    python experiments/post/chat_eval.py --ckpt runs/sft_v1_exealm_500m --entries entries.jsonl \\
        --out results/studio/chat_eval_500m.json

--entries: library v2's written entries (`v2/written/entries.jsonl` of exea-labs/exealm-library); only "heldout"
rows are read. Without it the library part is skipped. Writes per-item rows with --rows_out (they hold the model's
answers; keep them out of the repo).
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))


def greedy(model, tok, messages, window, max_new_tokens):
    from exealm.chat_format import generation_prompt, render
    from exealm.infer import StreamSession
    s = StreamSession(model, window).feed(render(messages, tok)[0] + generation_prompt(tok))
    ids = s.generate(max_new_tokens, temperature=0, stop=[tok.token_to_id("<|im_end|>")])[0]
    return tok.decode(ids)


PARTS = dict(trained="conventions", heldout="conventions_heldout", rl="conventions_rl")


def conventions(model, tok, n, seed, window, max_new_tokens, rows, which="trained"):
    from exealm.agent.tools import system_prompt
    from exealm.data import conventions as conv
    from exealm.train.grpo import reward_tests
    rng = random.Random(seed)
    fams = conv.SETS[which]
    by = {}
    for i in range(n):
        t = conv.make_task(rng, fams[i % len(fams)].name)
        text = greedy(model, tok, conv.to_messages(t, system_prompt([])), window, max_new_tokens)
        r = reward_tests(text, t["tests"], partial=False)
        named = "follow the task" in text.lower() or "the task asks" in text.lower()
        by.setdefault(t["card"], []).append((r, named))
        rows.append(dict(part=PARTS[which], family=t["family"], card=t["card"], passed=r, named_conflict=named,
                         answer=text))
    return {k: dict(tasks=len(v), passed=round(sum(r for r, _ in v) / len(v), 4),
                    named_conflict=round(sum(n for _, n in v) / len(v), 4)) for k, v in sorted(by.items())}


def library(model, tok, path, n, seed, window, max_new_tokens, rows):
    from exealm.agent.tools import system_prompt
    from exealm.train.grpo import reward_f1
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") == "heldout":
                items += [(r["topic"], r["entry"], p["q"], p["a"]) for p in r.get("qa") or [] if p.get("q") and p.get("a")]
    random.Random(seed).shuffle(items)
    sys_ = system_prompt([])
    out = {"with_entry": [], "closed_book": []}
    for topic, entry, q, a in items[:n]:
        card = f"<|retrieved|>[1] {topic}\n{entry}\n"
        for arm, msgs in (("with_entry", [dict(role="system", content=sys_), dict(role="tool", content=card),
                                          dict(role="user", content=q)]),
                          ("closed_book", [dict(role="system", content=sys_), dict(role="user", content=q)])):
            text = greedy(model, tok, msgs, window, max_new_tokens)
            f1 = reward_f1(text, a)
            out[arm].append(f1)
            rows.append(dict(part="library", arm=arm, topic=topic, f1=f1, answer=text))
    return {k: dict(questions=len(v), f1=round(sum(v) / max(1, len(v)), 4)) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="auto")
    ap.add_argument("--entries", default=None)
    ap.add_argument("--conventions", type=int, default=240, help="tasks (spread evenly over the 12 families)")
    ap.add_argument("--heldout_families", type=int, default=120,
                    help="tasks from the 6 convention families no training set uses (0: skip)")
    ap.add_argument("--rl_families", type=int, default=0,
                    help="tasks from the 14 families RL trains on (seed 1234, not the RL data's seeds; 0: skip)")
    ap.add_argument("--library", type=int, default=200, help="held-out questions")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows_out", default=None)
    a = ap.parse_args(argv)
    from exealm.chat import load_chat_model
    from exealm.train.pretrain import pick_device
    model, tok = load_chat_model(a.ckpt, a.tokenizer, pick_device(a.device))
    t0, rows = time.time(), []
    res = dict(ckpt=a.ckpt, seed=a.seed, window=a.window, max_new_tokens=a.max_new_tokens)
    if a.conventions:
        res["conventions"] = conventions(model, tok, a.conventions, a.seed, a.window, a.max_new_tokens, rows)
        print(json.dumps(res["conventions"]), flush=True)
    if a.heldout_families:
        res["conventions_heldout_families"] = conventions(model, tok, a.heldout_families, a.seed, a.window,
                                                          a.max_new_tokens, rows, "heldout")
        print(json.dumps(res["conventions_heldout_families"]), flush=True)
    if a.rl_families:
        res["conventions_rl_families"] = conventions(model, tok, a.rl_families, a.seed, a.window, a.max_new_tokens,
                                                     rows, "rl")
        print(json.dumps(res["conventions_rl_families"]), flush=True)
    if a.entries and a.library:
        res["library"] = library(model, tok, a.entries, a.library, a.seed, a.window, 64, rows)
        print(json.dumps(res["library"]), flush=True)
    res["secs"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if a.rows_out:
        with open(a.rows_out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
