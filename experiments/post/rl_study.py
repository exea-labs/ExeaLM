"""Which of two causes explains the held-out answers RL loses: no KL term, or TONN's running scales moving during RL?
A crossed design from one SFT checkpoint: --beta 0, 0.04, 0.4 times --freeze_scales 0, 1 times two seeds, everything
else equal (docs/chat_and_agents.md section 12 says how to read it, and why the 0.5B is a weak place to ask).

    python -m exealm.data.conventions --families rl --reward code --n 4000 --out data/post/conventions_rl_v1
    python -m exealm.data.conventions --families rl --reward code --n 112 --seed 101 \\
        --out data/post/conventions_rl_v1_val
    python experiments/post/rl_study.py run --ckpt runs/sft_v1_exealm_500m \\
        --data data/post/conventions_rl_v1/rl.jsonl.gz --val data/post/conventions_rl_v1_val/rl.jsonl.gz \\
        --out runs/rl_study_500m            # prints the commands; add --go to run them
    python experiments/post/rl_study.py compare --out runs/rl_study_500m

swap needs no training, so do it first where both checkpoints exist: it writes --ckpt with only the running scales of
--scales_from, for chat_eval.py to score.

    python experiments/post/rl_study.py swap --ckpt runs/sft/model_best.pt --scales_from runs/rl/model_best.pt \\
        --out runs/sft_with_rl_scales

run --go evaluates the start, then trains and evaluates one arm after another. Run it again to resume: an arm whose
log reached the last step is not trained again and one with an eval is not evaluated again; an arm stopped
mid-training starts over. Use one terminal: a second run --go on the same folder restarts the arm the first is on.
Each arm is judged at its last step, not at its best one, so that no arm gets to choose. The two arms with the 3B
run's settings (beta 0, moving scales) come first: if they lose nothing, there is nothing to explain, so stop there.

compare pairs every arm with the start task by task. chat_eval.py draws its tasks from the seed alone, so row i of a
part is the same task for every model; the draw is replayed here to check that and to tell prompts apart. A greedy
answer depends only on the prompt, and the tasks repeat prompts with new test inputs (the 120 held-out tasks have 33
prompts), so lost prompts are counted beside lost tasks. The rows hold the models' answers: keep them out of the repo.
compare.json has counts only.
"""
import argparse
import glob
import json
import os
import random
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]
from chat_eval import PARTS  # noqa: E402

BETAS, FREEZE, SEEDS = [0.0, 0.04, 0.4], [0, 1], [0, 1]
# the 3B run's settings (section 11); --micro is not recorded there, and with moving scales it matters (section 12)
RL_ARGS = "--steps 200 --prompts 8 --group 8 --micro 8 --lr 2e-6 --max_new_tokens 256 --window 512 --amp bf16 " \
          "--eval_every 50"
EVAL_ARGS = "--conventions 240 --heldout_families 120 --rl_families 140"


def arm_name(beta, freeze, seed):
    return f"b{beta}_f{freeze}_s{seed}"


def rl_command(a, beta, freeze, seed):
    return [sys.executable, "-m", "exealm.train.rl", "--ckpt", a.ckpt, "--data", a.data, "--val", a.val,
            "--allow_code_exec", *shlex.split(RL_ARGS), *shlex.split(a.rl_args), "--beta", str(beta),
            "--freeze_scales", str(freeze), "--seed", str(seed),
            "--out", os.path.join(a.out, arm_name(beta, freeze, seed))]


def eval_command(a, ckpt, folder):
    return [sys.executable, os.path.join(HERE, "chat_eval.py"), "--ckpt", ckpt, *shlex.split(EVAL_ARGS),
            *shlex.split(a.eval_args), "--out", os.path.join(folder, "eval.json"),
            "--rows_out", os.path.join(folder, "eval_rows.jsonl")]


def finished(folder, steps):
    """The trainer's log reached the last step and its files are saved (it writes tokenizer.json after model.pt)."""
    log = os.path.join(folder, "log.jsonl")
    if not os.path.exists(log) or not os.path.exists(os.path.join(folder, "tokenizer.json")):
        return False
    with open(log) as f:
        lines = f.read().splitlines()
    return bool(lines) and json.loads(lines[-1]).get("step") == steps


def swap(a):
    """Write --ckpt with the running scales of --scales_from, and its tokenizer, to a new folder."""
    import torch
    out = os.path.join(a.out, "model.pt")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: give the swapped checkpoint a new --out")
    ck, other = (torch.load(p, map_location="cpu", weights_only=False) for p in (a.ckpt, a.scales_from))
    scales = {k: other["model"][k] for k in ck["model"] if k.endswith(".scale")}
    os.makedirs(a.out, exist_ok=True)
    torch.save(dict(ck, model={**ck["model"], **scales}), out)
    shutil.copyfile(os.path.join(os.path.dirname(a.ckpt), "tokenizer.json"), os.path.join(a.out, "tokenizer.json"))
    print(f"{out}: the weights of {a.ckpt}, {len(scales)} scale buffers of {a.scales_from}")


def run(a):
    start = os.path.join(a.out, "start")
    arms = [(b, f, s) for b in a.betas for f in a.freeze for s in a.seeds]
    if not a.go:
        print(shlex.join(eval_command(a, a.ckpt, start)))
        for arm in arms:
            folder = os.path.join(a.out, arm_name(*arm))
            print(shlex.join(rl_command(a, *arm)))
            print(shlex.join(eval_command(a, folder, folder)))
        return
    weights = [p for p in (a.ckpt, os.path.join(a.ckpt, "model.pt"), os.path.join(a.ckpt, "model.safetensors"))
               if os.path.isfile(p)]
    settings = dict(ckpt=a.ckpt, ckpt_size_and_time=[[os.path.getsize(p), os.path.getmtime(p)] for p in weights],
                    data=a.data, val=a.val, rl_args=f"{RL_ARGS} {a.rl_args}".strip(),
                    eval_args=f"{EVAL_ARGS} {a.eval_args}".strip())
    path = os.path.join(a.out, "study.json")
    if os.path.exists(path):
        with open(path) as f:
            if json.load(f) != settings:
                raise SystemExit(f"{path} was started with other settings: give this study another --out")
    elif os.path.exists(start) or glob.glob(os.path.join(a.out, "b*_f*_s*")):
        raise SystemExit(f"{a.out} has runs but no study.json, so their settings are unknown: give another --out")
    steps = argparse.ArgumentParser()
    steps.add_argument("--steps", type=int)
    steps = steps.parse_known_args(shlex.split(settings["rl_args"]))[0].steps
    os.makedirs(a.out, exist_ok=True)
    with open(path, "w") as f:
        json.dump(settings, f, indent=1)
    env = dict(os.environ, PYTHONPATH=ROOT)

    def evaluate(ckpt, folder):
        if not os.path.exists(os.path.join(folder, "eval_rows.jsonl")):      # written last
            os.makedirs(folder, exist_ok=True)
            subprocess.run(eval_command(a, ckpt, folder), env=env, check=True)

    evaluate(a.ckpt, start)
    for arm in arms:
        folder = os.path.join(a.out, arm_name(*arm))
        if not finished(folder, steps):
            log = os.path.join(folder, "log.jsonl")
            if os.path.exists(log):                                          # of a stopped run; the trainer appends
                os.remove(log)
            subprocess.run(rl_command(a, *arm), env=env, check=True)
        evaluate(folder, folder)


def draw(which, n, seed):
    """The n tasks chat_eval.py's conventions() asks for the set `which`."""
    from exealm.data import conventions as conv
    rng, fams = random.Random(seed), conv.SETS[which]
    return [conv.make_task(rng, fams[i % len(fams)].name) for i in range(n)]


def load_eval(folder):
    """The convention rows of one eval, in task order, without the answers: [{"set", "family", "side", "card",
    "passed"}]. The side comes from replaying the draw, which must give the rows' families and cards."""
    with open(os.path.join(folder, "eval.json")) as f:
        seed = json.load(f)["seed"]
    with open(os.path.join(folder, "eval_rows.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    out = []
    for which, part in PARTS.items():
        mine = [r for r in rows if r["part"] == part]
        for r, t in zip(mine, draw(which, len(mine), seed)):
            if (r["family"], r["card"]) != (t["family"], t["card"]):
                raise ValueError(f"{folder}: the {part} rows are not the tasks seed {seed} draws")
            out.append(dict(set=which, family=r["family"], side=t["task_side"], card=r["card"], passed=r["passed"]))
    return out


def changes(start, arm):
    """Per set: tasks, those the start passed, those lost (passed before, fails now) and gained, over all and per
    family and card; and how many distinct prompts the start's passes, the losses and the gains come from."""
    def key(r):
        return r["set"], r["family"], r["side"], r["card"]
    if [key(r) for r in start] != [key(r) for r in arm]:
        raise ValueError("the two evals ran different tasks")
    out, prompts = {}, {}
    for s, r in zip(start, arm):
        d = out.setdefault(s["set"], dict(tasks=0, start=0, lost=0, gained=0, cells={}))
        cell = d["cells"].setdefault(f"{s['family']}/{s['card']}", dict(tasks=0, start=0, lost=0, gained=0))
        seen = prompts.setdefault(s["set"], dict(start=set(), lost=set(), gained=set()))
        before, after = s["passed"] == 1, r["passed"] == 1
        for name, hit in (("start", before), ("lost", before and not after), ("gained", after and not before)):
            d[name] += hit
            cell[name] += hit
            if hit:
                seen[name].add(key(s))
        d["tasks"] += 1
        cell["tasks"] += 1
    for which, seen in prompts.items():
        out[which].update({f"{name}_prompts": len(v) for name, v in seen.items()})
    return out


def compare(a):
    start, arms = load_eval(os.path.join(a.out, "start")), []
    wanted = [(b, f, s) for b in a.betas for f in a.freeze for s in a.seeds]
    for beta, freeze, seed in wanted:
        folder = os.path.join(a.out, arm_name(beta, freeze, seed))
        if not os.path.exists(os.path.join(folder, "eval_rows.jsonl")):
            continue
        with open(os.path.join(folder, "log.jsonl")) as f:
            updates = sum(1 for line in f if json.loads(line).get("groups_used"))
        arms.append(dict(beta=beta, freeze_scales=freeze, seed=seed, updates=updates,
                         changes=changes(start, load_eval(folder))))
    base = changes(start, start)
    for which, b in base.items():
        print(f"\n{which} families: the start passes {b['start']} of {b['tasks']} tasks, on {b['start_prompts']} "
              "prompts")
        print(f"{'beta':>6} {'freeze':>6} {'seed':>4} {'updates':>7} {'lost':>5} {'gained':>6} {'lost prompts':>12} "
              f"{'gained prompts':>14}")
        for r in arms:
            c = r["changes"][which]
            print(f"{r['beta']:>6} {r['freeze_scales']:>6} {r['seed']:>4} {r['updates']:>7} {c['lost']:>5} "
                  f"{c['gained']:>6} {c['lost_prompts']:>12} {c['gained_prompts']:>14}")
        print("  by family/card, lost-gained per arm in the order above:")
        for name, cell in sorted(b["cells"].items()):
            pairs = [(r["changes"][which]["cells"][name]["lost"], r["changes"][which]["cells"][name]["gained"])
                     for r in arms]
            if any(map(any, pairs)):
                print(f"  {name:<24} start {cell['start']:>2} of {cell['tasks']:>2}:  "
                      + "  ".join(f"{lost}-{gained}" for lost, gained in pairs))
    if len(arms) < len(wanted):
        print(f"\n{len(wanted) - len(arms)} of {len(wanted)} arms are missing")
    with open(os.path.join(a.out, "compare.json"), "w") as f:
        json.dump(dict(start=base, arms=arms), f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, help="the study's folder: start/ and one folder per arm")
        p.add_argument("--betas", type=float, nargs="+", default=BETAS)
        p.add_argument("--freeze", type=int, nargs="+", default=FREEZE)
        p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
        if name == "run":
            p.add_argument("--ckpt", required=True, help="the SFT checkpoint every arm starts from")
            p.add_argument("--data", required=True)
            p.add_argument("--val", required=True)
            p.add_argument("--rl_args", default="", help=f"added after, so over, the trainer's settings: {RL_ARGS}")
            p.add_argument("--eval_args", default="", help=f"the same for chat_eval.py: {EVAL_ARGS}")
            p.add_argument("--go", action="store_true", help="run the commands instead of printing them")
    p = sub.add_parser("swap")
    p.add_argument("--ckpt", required=True, help="the .pt file that gives the weights, its tokenizer.json beside it")
    p.add_argument("--scales_from", required=True, help="the .pt file that gives the running scales")
    p.add_argument("--out", required=True, help="a new folder for the swapped checkpoint")
    a = ap.parse_args(argv)
    dict(run=run, compare=compare, swap=swap)[a.command](a)


if __name__ == "__main__":
    main()
