"""Stage D scaffolding: rewards from unit tests and answers, sampling from the stream decoder, GRPO and rejection
sampling updates, rollouts with tools, and the loop end to end on a tiny model."""
import json

import numpy as np
import pytest
import torch

pytest.importorskip("tokenizers")
import _tiny  # noqa: E402
from exealm.agent import SearchTool, TextLibrary  # noqa: E402
from exealm.agent.sandbox import available  # noqa: E402
from exealm.chat_format import chat_tokenizer  # noqa: E402
from exealm.infer import window_logprobs  # noqa: E402
from exealm.train import rl  # noqa: E402
from exealm.train.grpo import reward_f1, reward_tests, split_tests  # noqa: E402
from exealm.train.pretrain import make_optimizer, save  # noqa: E402

TESTS = "import math\nassert f(1) == 2\nassert f(2) == (\n    4)\nassert f(3) == 7\n"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("rl")
    tok = chat_tokenizer(_tiny.tokenizer(d))
    return d, tok, _tiny.model(tok.get_vocab_size())


def test_split_tests_and_f1():
    setup, checks = split_tests(TESTS)
    assert setup == "import math" and len(checks) == 3 and "4)" in checks[1]
    assert reward_f1("The gated delta rule.\nmore text", "gated delta rule || other") == 1.0
    assert 0 < reward_f1("a gated rule", "gated delta rule") < 1 and reward_f1("", "x") == 0.0


@pytest.mark.skipif(available() is None, reason="no sandbox")
def test_reward_tests_counts_each_assert_in_the_sandbox():
    assert reward_tests("```python\ndef f(x):\n    return 2 * x\n```", TESTS) == pytest.approx(2 / 3)
    assert reward_tests("def f(x):\n    return 2 * x", TESTS, partial=False) == 0.0
    assert reward_tests("def f(x):\n    return {1: 2, 2: 4, 3: 7}[x]", TESTS, partial=False) == 1.0
    assert reward_tests("while True:\n    pass", TESTS, timeout=1.0) == 0.0
    assert reward_tests("import urllib.request\nurllib.request.urlopen('http://example.com', timeout=3)\n"
                        "def f(x):\n    return 2 * x", TESTS) == 0.0


def test_samples_mark_only_the_answer(setup):
    _, tok, m = setup
    task = dict(messages=[dict(role="user", content="red")], answer="apple", reward="exact", tools=[])
    rows = rl.sample(m, tok, task, 4, window=16, max_new_tokens=5)
    end = tok.token_to_id("<|im_end|>")
    for ids, mask, text in rows:
        assert len(ids) == len(mask) and 1 <= sum(mask) <= 5 + 1
        new = [i for i, k in zip(ids, mask) if k]
        assert tok.decode([i for i in new if i != end]) == text
        assert mask[:len(ids) - sum(mask)] == [0] * (len(ids) - sum(mask))


def test_grpo_update_raises_the_better_answer_and_skips_equal_groups(setup):
    _, tok, m0 = setup
    m = _tiny.model(tok.get_vocab_size())
    pad = tok.token_to_id("<|pad|>")
    task = dict(messages=[dict(role="user", content="red")], answer="apple", reward="exact", tools=[])
    rows = [(i, k) for i, k, _ in rl.sample(m, tok, task, 4, window=16, max_new_tokens=5, temperature=1.0)]
    ids, mask = rl._pad(rows, pad)

    def lp(row):
        with torch.no_grad():
            return float((window_logprobs(m, ids[row:row + 1], 8) * mask[row:row + 1, 1:]).sum())

    before = [lp(r) for r in range(4)]
    opt = make_optimizer(m, 3e-3, 0.0)
    st = rl.grpo_update(m, opt, rows, [1.0, 0.0, 0.0, 0.0], 4, pad, window=8, micro=2, epochs=2)
    assert st["groups_used"] == 1 and st["loss"] is not None
    assert lp(0) > before[0] and lp(1) < before[1]
    w = [p.detach().clone() for p in m.parameters()]
    st = rl.grpo_update(m, opt, rows, [1.0] * 4, 4, pad)
    assert st["groups_used"] == 0 and all(torch.equal(a, b) for a, b in zip(w, m.parameters()))
    st = rl.rs_update(m, opt, rows, [1.0, 0.0, 0.5, 0.0], pad, min_reward=1.0, window=8)
    assert st["kept"] == 1 and lp(0) > before[0]


def test_tool_rollouts_train_only_on_sampled_tokens(setup):
    _, tok, m = setup
    lib = TextLibrary([dict(title="Apples", text="red apple")])
    task = dict(messages=[dict(role="user", content="red")], answer="apple", reward="exact", tools=["search"])
    out = rl.rollout(m, tok, task, 2, [SearchTool(lib)], window=16, max_new_tokens=4, max_steps=2)
    for ids, mask, _ in out:
        assert len(ids) == len(mask) and 0 < sum(mask) < len(ids)


def test_rl_loop_end_to_end(setup, tmp_path):
    d, tok, m = setup
    save(str(tmp_path / "model.pt"), m, None, 0, m.cfg, "tonn")
    tok.save(str(tmp_path / "tokenizer.json"))
    tasks = [dict(messages=[dict(role="user", content=w)], answer=r, reward="exact") for w, r in _tiny.REPLY.items()]
    (tmp_path / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks * 3))
    for mode in ("grpo", "rs"):
        out = tmp_path / mode
        rl.main(["--ckpt", str(tmp_path), "--data", str(tmp_path / "tasks.jsonl"), "--mode", mode, "--steps", "2",
                 "--prompts", "2", "--group", "3", "--max_new_tokens", "4", "--window", "16", "--rs_min", "0",
                 "--eval_every", "2", "--device", "cpu", "--out", str(out)])
        log = [json.loads(line) for line in open(out / "log.jsonl")]
        assert log[0]["event"] == "start" and log[-1]["step"] == 2 and "val_reward" in log[-1]
    with pytest.raises(ValueError, match="allow_code_exec"):
        (tmp_path / "code.jsonl").write_text(json.dumps(dict(prompt="f", answer="assert f()", reward="tests")))
        rl.main(["--ckpt", str(tmp_path), "--data", str(tmp_path / "code.jsonl"), "--steps", "1", "--device", "cpu",
                 "--out", str(tmp_path / "x")])


def test_save_best_bf16_and_rewards_by_card(setup, tmp_path):
    d, tok, m = setup
    save(str(tmp_path / "model.pt"), m, None, 0, m.cfg, "tonn")
    tok.save(str(tmp_path / "tokenizer.json"))
    tasks = [dict(messages=[dict(role="user", content=w)], answer=r, reward="exact", card=c)
             for (w, r), c in zip(_tiny.REPLY.items(), ["conflict", "agree", "none"] * 9)]
    (tmp_path / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks * 3))
    out = tmp_path / "run"
    rl.main(["--ckpt", str(tmp_path), "--data", str(tmp_path / "tasks.jsonl"), "--steps", "2", "--prompts", "2",
             "--group", "3", "--max_new_tokens", "4", "--window", "16", "--eval_every", "1", "--save_best", "1",
             "--amp", "bf16", "--lr", "1e-3", "--device", "cpu", "--out", str(out)])
    log = [json.loads(line) for line in open(out / "log.jsonl")]
    assert log[0]["amp"] is True and set(log[0]["val_by_card"]) <= {"conflict", "agree", "none"}
    steps = [r for r in log if r["event"] == "step"]
    assert len(steps) == 2 and all("best" in r and "val_by_card" in r and "reward_by_card" in r for r in steps)
    assert (out / "model.pt").exists() and (out / "tokenizer.json").exists()
    # model_best.pt only when a step's held-out reward beat every earlier one, the start's included
    start, vals = log[0]["val_reward"], [r["val_reward"] for r in steps]
    improved = any(v > max([start] + vals[:i]) for i, v in enumerate(vals))
    assert (out / "model_best.pt").exists() == improved == any(r["best"] for r in steps)
    if improved:
        assert json.load(open(out / "best.json"))["val_reward"] == max(vals)
    assert rl.by_card([dict(card="a"), dict(card="a"), dict(card="b"), dict()], [1.0, 0.0, 1.0, 1.0]) == \
        dict(a=0.5, b=1.0)


@pytest.fixture
def draw_run(setup, tmp_path, monkeypatch):
    """run(kinds, *flags) -> (tasks drawn at each step, step records). Task i is of kinds[i]: "mixed" (one sample of
    two passes), "right" or "wrong" (both samples alike), with the sampler replaced by these fixed answers."""
    _, tok, m = setup
    save(str(tmp_path / "model.pt"), m, None, 0, m.cfg, "tonn")
    tok.save(str(tmp_path / "tokenizer.json"))
    texts = dict(mixed=["yes", "no"], right=["yes", "yes"], wrong=["no", "no"])

    def run(kinds, *flags):
        drawn = []

        def sample(model, tok, task, group, *args, **kw):
            name = task["messages"][0]["content"]
            if group == 1:  # the greedy evals
                return [([1, 2, 3], [0, 1, 1], "no")]
            drawn.append(int(name))
            return [([1, 2, 3 + g], [0, 1, 1], text) for g, text in enumerate(texts[kinds[int(name)]])]

        monkeypatch.setattr(rl, "sample", sample)
        rows = [json.dumps(dict(prompt=str(i), answer="yes", reward="exact")) for i in range(len(kinds))]
        (tmp_path / "tasks.jsonl").write_text("\n".join(rows))
        (tmp_path / "val.jsonl").write_text(rows[0])
        out = tmp_path / f"run{len(list(tmp_path.glob('run*')))}"
        rl.main(["--ckpt", str(tmp_path), "--data", str(tmp_path / "tasks.jsonl"), "--val", str(tmp_path / "val.jsonl"),
                 "--group", "2", "--device", "cpu", "--out", str(out), *flags])
        steps = [r for r in map(json.loads, open(out / "log.jsonl")) if r["event"] == "step"]
        per_step, i = [], 0
        for r in steps:
            per_step.append(drawn[i:i + r["groups"]])
            i += r["groups"]
        assert i == len(drawn)  # the logged counts account for every task drawn
        return per_step, steps
    return run


def test_mixed_groups_draws_until_the_target(draw_run):
    kinds = ["mixed", "right", "wrong", "wrong"] * 10
    per_step, log = draw_run(kinds, "--steps", "6", "--prompts", "4", "--mixed_groups", "3", "--max_prompts", "40")
    for ks, r in zip(per_step, log):
        mixed = [kinds[k] == "mixed" for k in ks]
        assert len(set(ks)) == len(ks) >= 4
        assert r["groups_used"] == sum(mixed) >= 3 and r["loss"] is not None
        assert len(ks) == 4 or (sum(mixed) == 3 and mixed[-1])  # no further than the task that reached the target
        # the reward covers the groups that were drawn and not trained on
        worth = dict(mixed=0.5, right=1.0, wrong=0.0)
        assert r["reward"] == pytest.approx(np.mean([worth[kinds[k]] for k in ks]), abs=1e-4)
    assert any(len(ks) > 4 for ks in per_step)


def test_mixed_groups_stops_at_the_cap_and_at_the_end_of_the_tasks(draw_run):
    flags = ["--steps", "2", "--prompts", "2", "--mixed_groups", "1", "--max_prompts", "5"]
    for n, want in ((12, 5), (3, 3)):
        per_step, log = draw_run(["right", "wrong", "wrong"] * (n // 3), *flags)
        assert [len(set(ks)) for ks in per_step] == [want, want]
        assert all(r["groups"] == want and r["groups_used"] == 0 and r["loss"] is None for r in log)


def test_default_draws_as_before(draw_run):
    kinds = ["wrong"] * 29 + ["mixed"]
    per_step, log = draw_run(kinds, "--steps", "5", "--prompts", "4", "--seed", "3")
    rng = np.random.default_rng(3)
    assert per_step == [rng.choice(30, size=4, replace=False).tolist() for _ in range(5)]
    assert any(r["groups_used"] == 0 for r in log)


def test_mixed_groups_refuses_what_it_cannot_do(draw_run):
    with pytest.raises(ValueError, match="grpo"):
        draw_run(["mixed"] * 4, "--mode", "rs", "--mixed_groups", "1")
    with pytest.raises(ValueError, match="skip_equal"):
        draw_run(["mixed"] * 4, "--skip_equal", "0", "--mixed_groups", "1")
    with pytest.raises(ValueError, match="--group"):
        draw_run(["mixed"] * 4, "--group", "1", "--mixed_groups", "1")
    with pytest.raises(ValueError, match="max_prompts"):
        draw_run(["mixed"] * 4, "--prompts", "8", "--mixed_groups", "1", "--max_prompts", "4")
