"""experiments/post/rl_study.py: the answers lost and gained on hand-made rows, the check that two evals drew the same
tasks, the twelve arms, resuming, and the whole path (train, evaluate, compare) on a tiny random model."""
import inspect
import json
import os
import sys

import pytest
import torch

pytest.importorskip("tokenizers")
import _tiny  # noqa: E402
from exealm.chat import load_chat_model  # noqa: E402
from exealm.chat_format import chat_tokenizer  # noqa: E402
from exealm.data import conventions as conv  # noqa: E402
from exealm.train import rl  # noqa: E402
from exealm.train.pretrain import save  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "post"))
import rl_study  # noqa: E402


def row(family, side, card, passed, part="heldout"):
    return dict(set=part, family=family, side=side, card=card, passed=float(passed))


def write_eval(folder, passed, seed=7):
    """An eval as chat_eval.py leaves it: `passed` {set: [0 or 1 per task]}, on the tasks that seed draws."""
    os.makedirs(folder, exist_ok=True)
    rows = []
    for which, marks in passed.items():
        for t, p in zip(rl_study.draw(which, len(marks), seed), marks):
            rows.append(dict(part=rl_study.PARTS[which], family=t["family"], card=t["card"], passed=float(p),
                             named_conflict=False, answer="secret"))
    (folder / "eval.json").write_text(json.dumps(dict(seed=seed)))
    (folder / "eval_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_lost_and_gained_by_family_card_and_prompt():
    tasks = [("circle_area", "radius", "agree"), ("circle_area", "radius", "agree"),
             ("circle_area", "diameter", "agree"), ("decay", "half-life", "conflict"),
             ("decay", "half-life", "conflict"), ("decay", "half-life", "none")]
    start = [row(*t, p) for t, p in zip(tasks, [1, 1, 1, 0, 0, 1])] + [row("mean", "geometric", "none", 0, "rl")]
    arm = [row(*t, p) for t, p in zip(tasks, [0, 0, 1, 1, 0, 1])] + [row("mean", "geometric", "none", 1, "rl")]
    got = rl_study.changes(start, arm)
    held = got["heldout"]
    assert (held["tasks"], held["start"], held["lost"], held["gained"]) == (6, 4, 2, 1)
    # two lost tasks with one prompt text are one lost prompt, of the three the start answered
    assert (held["start_prompts"], held["lost_prompts"], held["gained_prompts"]) == (3, 1, 1)
    assert held["cells"]["circle_area/agree"] == dict(tasks=3, start=3, lost=2, gained=0)
    assert held["cells"]["decay/conflict"] == dict(tasks=2, start=0, lost=0, gained=1)
    assert held["cells"]["decay/none"] == dict(tasks=1, start=1, lost=0, gained=0)
    assert (got["rl"]["start"], got["rl"]["lost"], got["rl"]["gained"]) == (0, 0, 1)
    assert "trained" not in got
    with pytest.raises(ValueError, match="different tasks"):
        rl_study.changes(start, arm[:-1])


def test_rows_are_checked_against_the_task_draw(tmp_path):
    write_eval(tmp_path / "a", dict(heldout=[1] * 12))
    rows = rl_study.load_eval(tmp_path / "a")
    assert [r["side"] for r in rows] == [t["task_side"] for t in rl_study.draw("heldout", 12, 7)]
    (tmp_path / "a" / "eval.json").write_text(json.dumps(dict(seed=8)))      # not the seed those rows came from
    with pytest.raises(ValueError, match="seed 8"):
        rl_study.load_eval(tmp_path / "a")


def test_compare_keeps_seeds_apart_and_no_answers(tmp_path, capsys):
    write_eval(tmp_path / "start", dict(heldout=[1, 1, 1, 0, 0, 0], rl=[0, 1]))
    for seed, marks in ((0, [0, 0, 1, 0, 0, 0]), (1, [1, 1, 1, 1, 0, 0])):
        folder = tmp_path / rl_study.arm_name(0.0, 0, seed)
        write_eval(folder, dict(heldout=marks, rl=[1, 1]))
        log = [json.dumps(dict(event="step", groups_used=g)) + "\n" for g in (2, 0, 1)]
        (folder / "log.jsonl").write_text("".join(log))
    rl_study.main(["compare", "--out", str(tmp_path)])
    out = json.load(open(tmp_path / "compare.json"))
    assert [(a["seed"], a["changes"]["heldout"]["lost"], a["changes"]["heldout"]["gained"], a["updates"])
            for a in out["arms"]] == [(0, 2, 0, 2), (1, 0, 1, 2)]
    text = capsys.readouterr().out
    assert "secret" not in text + json.dumps(out)
    assert "10 of 12 arms are missing" in text


def argv(out, *more):
    return ["run", "--ckpt", "sft", "--data", "train.gz", "--val", "val.gz", "--out", str(out), *more]


def test_prints_twelve_arms_that_differ_only_in_beta_scales_and_seed(tmp_path, capsys):
    rl_study.main(argv(tmp_path / "s"))
    lines = [line.split() for line in capsys.readouterr().out.splitlines() if "exealm.train.rl" in line]
    flags = [{k: c[c.index(k) + 1] for k in ("--beta", "--freeze_scales", "--seed", "--out")} for c in lines]
    assert len({tuple(f.values())[:3] for f in flags}) == len({f["--out"] for f in flags}) == 12
    # the arms that repeat the 3B run's settings come first: they show whether there is any loss to explain
    first = [(f["--beta"], f["--freeze_scales"], f["--seed"]) for f in flags[:2]]
    assert first == [("0.0", "0", "0"), ("0.0", "0", "1")]
    rest = [[w for i, w in enumerate(c) if c[i - 1] not in flags[0]] for c in lines]
    assert all(r == rest[0] for r in rest)
    assert not (tmp_path / "s").exists()                                     # printing writes nothing


@pytest.fixture
def stub(monkeypatch):
    """The trainer and the eval replaced: (what ran, [the (kind, folder) to stop at]). As with --save_best 1, a stopped
    trainer leaves a checkpoint and a tokenizer, and a log that ends before the last step."""
    ran, fail = [], [None]

    def fake(cmd, **kw):
        kind, folder = ("train", cmd[cmd.index("--out") + 1]) if "exealm.train.rl" in cmd else \
            ("eval", os.path.dirname(cmd[cmd.index("--out") + 1]))
        name = os.path.basename(folder)
        os.makedirs(folder, exist_ok=True)
        if kind == "train":
            assert not os.path.exists(os.path.join(folder, "log.jsonl"))     # the trainer appends to its log
            last = 50 if fail[0] == (kind, name) else 200
            with open(os.path.join(folder, "log.jsonl"), "w") as f:
                f.write(json.dumps(dict(event="start")) + "\n" + json.dumps(dict(event="step", step=last)) + "\n")
            for f in ("model.pt", "tokenizer.json"):
                open(os.path.join(folder, f), "w").close()
        if fail[0] == (kind, name):
            raise KeyboardInterrupt
        ran.append((kind, name))
        if kind == "eval":
            for f in ("eval.json", "eval_rows.jsonl"):
                open(os.path.join(folder, f), "w").close()

    monkeypatch.setattr(rl_study.subprocess, "run", fake)
    return ran, fail


def test_resumes_finished_arms_and_refuses_other_settings(tmp_path, stub):
    ran, fail = stub
    go = argv(tmp_path, "--go", "--betas", "0", "--seeds", "0")
    fail[0] = ("train", "b0.0_f1_s0")
    with pytest.raises(KeyboardInterrupt):
        rl_study.main(go)
    assert ran == [("eval", "start"), ("train", "b0.0_f0_s0"), ("eval", "b0.0_f0_s0")]
    ran.clear()
    fail[0] = None
    rl_study.main(go)
    assert ran == [("train", "b0.0_f1_s0"), ("eval", "b0.0_f1_s0")]
    ran.clear()
    rl_study.main(argv(tmp_path, "--go", "--betas", "0", "--seeds", "0", "1"))       # more arms join the same study
    assert [k for k in ran if k[0] == "train"] == [("train", "b0.0_f0_s1"), ("train", "b0.0_f1_s1")]
    with pytest.raises(SystemExit, match="other settings"):
        rl_study.main(go + ["--rl_args", "--steps 3"])


def test_refuses_runs_whose_settings_are_unknown_and_a_changed_checkpoint(tmp_path, stub):
    for name in ("start", "b0.4_f1_s0"):                    # made by hand from the printed commands
        (tmp_path / name / name).mkdir(parents=True)
        with pytest.raises(SystemExit, match="no study.json"):
            rl_study.main(argv(tmp_path / name, "--go"))
        assert not (tmp_path / name / "study.json").exists()
    ckpt = tmp_path / "sft.pt"
    ckpt.write_text("one")
    go = argv(tmp_path / "study", "--go", "--ckpt", str(ckpt), "--betas", "0", "--seeds", "0")
    rl_study.main(go)
    ckpt.write_text("another")
    with pytest.raises(SystemExit, match="other settings"):
        rl_study.main(go)
    assert ("train", "b0.0_f0_s0") in stub[0]


def test_swap_takes_only_the_scales_and_overwrites_nothing(tmp_path):
    tok = chat_tokenizer(_tiny.tokenizer(tmp_path))
    for name, seed in (("sft", 0), ("rl", 1)):
        m = _tiny.model(tok.get_vocab_size(), seed=seed)
        save(str(tmp_path / name / "model.pt"), m, None, 0, m.cfg, "tonn")
        tok.save(str(tmp_path / name / "tokenizer.json"))
    cmd = ["swap", "--ckpt", str(tmp_path / "sft" / "model.pt"), "--scales_from", str(tmp_path / "rl" / "model.pt"),
           "--out"]
    rl_study.main(cmd + [str(tmp_path / "swapped")])
    sft, other, got = (load_chat_model(str(tmp_path / d))[0].state_dict() for d in ("sft", "rl", "swapped"))
    scales = {k for k in sft if k.endswith(".scale")}
    assert scales and not any(torch.equal(sft[k], other[k]) for k in scales)
    assert all(torch.equal(got[k], (other if k in scales else sft)[k]) for k in sft)
    with pytest.raises(SystemExit, match="exists"):
        rl_study.main(cmd + [str(tmp_path / "sft")])


@pytest.mark.skipif("--freeze_scales" not in inspect.getsource(rl), reason="rl.py has no --freeze_scales yet")
def test_end_to_end_on_a_tiny_model(tmp_path):
    tok = chat_tokenizer(_tiny.tokenizer(tmp_path))
    m = _tiny.model(tok.get_vocab_size())
    save(str(tmp_path / "sft" / "model.pt"), m, None, 0, m.cfg, "tonn")
    tok.save(str(tmp_path / "sft" / "tokenizer.json"))
    # any word of the vocabulary earns something, so a random model's rewards differ and updates happen
    words = " || ".join(tok.decode([i]).strip() for i in range(tok.get_vocab_size()))
    tasks = [dict(messages=[dict(role="user", content=w)], answer=words, reward="f1") for w in _tiny.WORDS]
    (tmp_path / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks))
    out = tmp_path / "study"
    rl_study.main(["run", "--go", "--ckpt", str(tmp_path / "sft"), "--data", str(tmp_path / "tasks.jsonl"), "--val",
                   str(tmp_path / "tasks.jsonl"), "--out", str(out), "--betas", "0.04", "--freeze", "1", "--seeds", "0",
                   "--rl_args",
                   "--steps 2 --prompts 2 --group 3 --max_new_tokens 4 --window 16 --amp none --device cpu",
                   "--eval_args", "--conventions 4 --heldout_families 6 --rl_families 4 --max_new_tokens 4 --window 64 "
                   "--device cpu"])
    rl_study.main(["compare", "--out", str(out)])
    arm, = json.load(open(out / "compare.json"))["arms"]
    assert (arm["beta"], arm["freeze_scales"], arm["seed"]) == (0.04, 1, 0) and arm["updates"] > 0
    assert {k: v["tasks"] for k, v in arm["changes"].items()} == dict(trained=4, heldout=6, rl=4)
