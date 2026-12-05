"""The SFT data builder: adapters, the license and URL on every row, excluded sources, entries before the question,
the mix and its split; and the convention-conflict tasks."""
import gzip
import json
import random

import pytest

from exealm.agent import TextLibrary
from exealm.agent.sandbox import available, run_python
from exealm.data import conventions as conv
from exealm.data.sft_build import SOURCES, Builder, attach_entries, is_heldout, main, mix

ROWS_PAIR = [dict(instruction="Sort a list.", response="```python\nsorted(xs)\n```"),
             dict(instruction="", response="x"), dict(instruction="Add.", response="a + b")]


def test_every_source_names_its_license_url_and_status():
    for name, s in SOURCES.items():
        assert s["license"] and s["repo"] and s["status"] in ("use", "filter", "decide", "excluded"), name
        assert s["adapter"] in ("pair", "messages", "sharegpt", "oasst", "commit", "library", "qasper"), name


def test_pair_rows_carry_license_and_url():
    rows, rep = Builder("self-oss-instruct").convert(ROWS_PAIR, system="S")
    assert rep["kept"] == 2 and rep["dropped"] == {"empty question or answer": 1}
    for r in rows:
        assert r["license"] == "odc-by" and r["url"] == "https://huggingface.co/datasets/" + SOURCES[
            "self-oss-instruct"]["repo"]
        assert r["source"] == SOURCES["self-oss-instruct"]["repo"] and r["revision"] and r["id"].startswith("self-oss")
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]


def test_mixture_subsets_from_closed_apis_are_dropped_and_duplicates_too():
    msgs = [dict(role="user", content="hi"), dict(role="assistant", content="hello")]
    rows = [dict(messages=msgs, source="ai2-adapt-dev/flan_v2"), dict(messages=msgs, source="ai2-adapt-dev/flan_v2"),
            dict(messages=msgs, source="allenai/WildChat-GPT-4"), dict(messages=[dict(role="user", content="q"),
                                                                            dict(role="assistant", content="a")],
                                                                       source="ai2-adapt-dev/personahub_code")]
    out, rep = Builder("tulu3-sft").convert(rows)
    assert len(out) == 1 and out[0]["row_source"] == "ai2-adapt-dev/flan_v2"
    assert rep["dropped"] == {"duplicate": 1, "excluded subset": 2}


def test_excluded_sources_refuse_to_build():
    with pytest.raises(ValueError, match="excluded"):
        Builder("magicoder-oss").convert(ROWS_PAIR)
    with pytest.raises(SystemExit, match="decision"):
        main(["build", "smoltalk", "--out", "/nonexistent"])


def test_oasst_threads_follow_the_best_reply():
    rows = [dict(message_id="r", parent_id=None, role="prompter", text="Q1", lang="en", message_tree_id="t"),
            dict(message_id="a1", parent_id="r", role="assistant", text="worse", rank=1),
            dict(message_id="a0", parent_id="r", role="assistant", text="best", rank=0),
            dict(message_id="q2", parent_id="a0", role="prompter", text="Q2"),
            dict(message_id="b0", parent_id="q2", role="assistant", text="second answer", rank=0),
            dict(message_id="lonely", parent_id=None, role="prompter", text="no answer")]
    out, rep = Builder("oasst2").convert(rows)
    assert len(out) == 1 and [m["content"] for m in out[0]["messages"]] == ["Q1", "best", "Q2", "second answer"]
    assert out[0]["lang"] == "en" and out[0]["license"] == "apache-2.0"


def test_library_and_qasper_put_evidence_before_the_question():
    entry = dict(topic="BM25", split="train", entry="BM25 ranks documents.", qa=[dict(q="What ranks?", a="BM25."),
                                                                                  dict(q="How?", a="By terms.")])
    out, _ = Builder("library-v2").convert([entry, dict(entry, split="heldout", topic="X")])
    assert len(out) == 2 and all(r["topic"] == "BM25" for r in out)
    assert [m["role"] for m in out[0]["messages"]] == ["tool", "user", "assistant"]
    assert out[1]["messages"][1]["tool_call"] == dict(name="search", arguments=dict(query="How?"))
    paper = dict(id="p1", title="A paper", qas=dict(question=["What data?"], answers=[dict(answer=[dict(
        unanswerable=False, extractive_spans=["SQuAD"], yes_no=None, free_form_answer="", evidence=["We use SQuAD."])])]))
    out, _ = Builder("qasper-train").convert([paper])
    assert out[0]["messages"][0]["content"].startswith("<|retrieved|>[1] A paper\nWe use SQuAD.")
    assert out[0]["messages"][-1]["content"] == "SQuAD" and out[0]["paper"] == "p1"


def test_attach_entries_before_or_after_and_wrong_ones():
    lib = TextLibrary([dict(id=i, title=f"T{i}", text=w) for i, w in enumerate(["apple red", "sky blue",
                                                                                 "leaf green"])])
    rows = [dict(messages=[dict(role="user", content=w), dict(role="assistant", content="x")]) for w in
            ["red apple", "blue sky", "green leaf", "red", "blue", "green"] * 5]
    attach_entries(rows, lib, k=1, frac=1.0, wrong_frac=0.3, seed=0)
    kinds = [r.get("entries_kind") for r in rows]
    assert set(kinds) == {"searched", "wrong"} and all(r["messages"][0]["role"] == "tool" for r in rows)
    right = [r for r in rows if r["entries_kind"] == "searched" and r["messages"][1]["content"] == "red apple"]
    assert right and all("apple red" in r["messages"][0]["content"] for r in right)
    after = [dict(messages=[dict(role="user", content="red"), dict(role="assistant", content="x")])]
    attach_entries(after, lib, frac=1.0, wrong_frac=0.0, place="after")
    assert [m["role"] for m in after[0]["messages"]] == ["user", "tool", "assistant"]


def test_mix_splits_by_topic_and_reports_licenses(tmp_path):
    rows = [dict(messages=[dict(role="user", content=str(i)), dict(role="assistant", content="a")], topic=f"t{i % 50}",
                 source="s", license="cc-by-sa-3.0", url="u", id=str(i)) for i in range(400)]
    path = tmp_path / "a.jsonl.gz"
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    s = mix([(str(path), 1.0)], str(tmp_path / "mix"), heldout_frac=0.2)
    held = [json.loads(line) for line in gzip.open(tmp_path / "mix" / "heldout.jsonl.gz", "rt")]
    train = [json.loads(line) for line in gzip.open(tmp_path / "mix" / "train.jsonl.gz", "rt")]
    assert s["train"] + s["heldout"] == 400 and held and train
    assert not {r["topic"] for r in held} & {r["topic"] for r in train}
    assert all(is_heldout(r["topic"], 0.2) for r in held) and s["share_alike_sources"] == ["s"]


def test_convention_tasks_render_and_name_the_conflict():
    from exealm.agent.tools import FOLLOW_THE_TASK
    sft, rl = conv.rows(60, seed=3)
    cards = {r["card"] for r in sft}
    assert cards == {"conflict", "agree", "none"}
    for s, r in zip(sft, rl):
        assert s["license"] == conv.LICENSE and s["url"] == conv.URL and r["reward"] == "tests"
        assert FOLLOW_THE_TASK in s["messages"][0]["content"]
        roles = [m["role"] for m in s["messages"]]
        assert roles == (["system", "user", "assistant"] if s["card"] == "none" else
                         ["system", "tool", "user", "assistant"])
        assert ("follow the task" in s["messages"][-1]["content"]) == (s["card"] == "conflict")
        assert r["messages"] == s["messages"][:-1]


@pytest.mark.skipif(available() is None, reason="no sandbox")
def test_convention_tests_pass_the_task_and_fail_the_rival(tmp_path):
    rng = random.Random(7)
    for fam in conv.FAMILIES + conv.HELDOUT_FAMILIES + conv.RL_FAMILIES:
        for _ in range(3):
            t = conv.make_task(rng, fam.name)
            assert run_python(t["solution"] + "\n" + t["tests"], str(tmp_path))["status"] == "ok", fam.name
            assert run_python(t["rival_solution"] + "\n" + t["tests"], str(tmp_path))["status"] == "error", fam.name


def test_rl_families_are_apart_from_the_sft_and_heldout_sets():
    names = {k: {f.name for f in v} for k, v in conv.SETS.items()}
    assert len(names["rl"]) == 14 and len(names["heldout"]) == 6 and len(names["trained"]) == 12
    assert not (names["rl"] & names["heldout"]) and not (names["rl"] & names["trained"])
    sft, rl = conv.rows(200, seed=5, reward="code", families=conv.RL_FAMILIES)
    assert {r["family"] for r in rl} == names["rl"] and all(r["reward"] == "code" for r in rl)
    assert {r["card"] for r in rl} == {"conflict", "agree", "none"}
    # the statement names the task's convention; a conflicting card never repeats the statement's sentence
    for s, r in zip(sft, rl):
        if r["card"] == "conflict":
            card, task = r["messages"][1]["content"], r["messages"][2]["content"]
            assert task.split("\n")[0] not in card


def test_conventions_cli_writes_the_rl_set(tmp_path):
    conv.main(["--families", "rl", "--reward", "code", "--n", "30", "--out", str(tmp_path)])
    rl = [json.loads(line) for line in gzip.open(tmp_path / "rl.jsonl.gz", "rt")]
    assert len(rl) == 30 and all(r["reward"] == "code" and r["family"] in conv.BY_NAME for r in rl)
    assert not {r["family"] for r in rl} & {f.name for f in conv.FAMILIES + conv.HELDOUT_FAMILIES}
