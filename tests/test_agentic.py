"""exealm/agent/coding.py and experiments/agentic/coding_data.py: Heliod's four tools in a workspace that stays inside
its folder, the strict command check, the conversation the model reads (cut results, the task reminder), Heliod's
OpenAI-style messages read back into steps, the teacher's replies and tasks parsed, tasks checked and graded by their
tests, and the rollout, SFT and evaluation stages with stand-in models."""
import gzip
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "agentic"))
import coding_data as D  # noqa: E402
from exealm.agent import coding as K  # noqa: E402
from exealm.chat_format import check_messages  # noqa: E402

PY = os.path.dirname(sys.executable)
ADD = "def add(a, b):\n    raise NotImplementedError\n"
TEST = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
TASK = dict(title="Add two numbers", task="Implement add(a, b) in calc.py so tests/test_calc.py passes.",
            files={"calc.py": ADD, "tests/test_calc.py": TEST, "conftest.py": ""},
            hidden_tests={"tests/test_hidden.py": "from calc import add\n\n\ndef test_neg():\n    assert add(-1, 1) == 0\n"},
            solution={"calc.py": "def add(a, b):\n    return a + b\n"})


def test_workspace_tools_and_their_results(tmp_path):
    ws = K.Workspace(tmp_path, PY)
    assert ws.run(dict(name="write", arguments=dict(path="a/b.py", content="x = 1\ny = 2\n"))) == \
        "Successfully wrote 12 bytes to a/b.py"
    assert ws.run(dict(name="read", arguments=dict(path="a/b.py"))) == "x = 1\ny = 2\n"
    assert ws.run(dict(name="read", arguments=dict(path="a/b.py", offset=2, limit=1))) == \
        "y = 2\n\n[Showing lines 2-2 of 3. Use offset=3 to continue.]"
    assert ws.run(dict(name="edit", arguments=dict(path="a/b.py", edits=[dict(oldText="y = 2", newText="y = 3")]))) \
        == "Successfully replaced 1 block(s) in a/b.py."
    assert "y = 3" in (tmp_path / "a" / "b.py").read_text()
    assert ws.run(dict(name="edit", arguments=dict(path="a/b.py", edits=[dict(oldText="z", newText="w")]))) \
        .startswith("Could not find edits[0]")
    assert ws.run(dict(name="bash", arguments=dict(command="python -c 'print(6 * 7)'"))) == "42"
    out = ws.run(dict(name="bash", arguments=dict(command="python -c 'import sys; print(1); sys.exit(3)'")))
    assert out == "1\n\nCommand exited with code 3"
    assert ws.run(dict(name="bash", arguments=dict(command="python -c 'import time; time.sleep(5)'",
                                                   timeout=1))).rstrip().endswith("seconds")
    assert ws.run(dict(name="fly", arguments={})).startswith("error: unknown tool")


def test_workspace_stays_in_its_folder(tmp_path):
    ws = K.Workspace(tmp_path / "w", PY)
    (tmp_path / "secret.txt").write_text("no")
    for call in (dict(name="read", arguments=dict(path="../secret.txt")),
                 dict(name="read", arguments=dict(path=str(tmp_path / "secret.txt"))),
                 dict(name="write", arguments=dict(path="../x.txt", content="x"))):
        assert "outside the project folder" in ws.run(call)
    assert not (tmp_path / "x.txt").exists()
    for cmd, why in (("cat ../secret.txt", "inside the project"), ("cat /etc/passwd", "inside the project"),
                     ("ls ~", "inside the project"), ("curl http://x", "not allowed"), ("echo $(whoami)", "substitution"),
                     ("python -c 1 && wget x", "not allowed"), ("/bin/rm -rf x", "not allowed")):
        assert why in ws.run(dict(name="bash", arguments=dict(command=cmd))), cmd
    assert K.check_command("python -m pytest -q 2>&1 | tail -5") is None
    assert K.check_command("ls && cat tests/test_a.py > /dev/null") is None
    loose = K.Workspace(tmp_path / "w", PY, strict=False)
    assert "Command exited" not in loose.run(dict(name="bash", arguments=dict(command="echo $((1 + 1))")))


def test_the_model_reads_cut_results_and_a_task_reminder():
    steps = [dict(content="Let me look.", tool_call=dict(name="bash", arguments=dict(command="ls")),
                  result="x" * 5000),
             dict(content="", tool_call=dict(name="read", arguments=dict(path="a.py")), result="y" * 5000)]
    msgs = K.to_model_messages("Fix the bug in a.py " * 40, steps, final="Fixed it.")
    check_messages(msgs)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert msgs[0]["content"] == K.SYSTEM and all(f"- {n}:" in K.SYSTEM for n in K.NAMES)
    bash, read = msgs[3]["content"], msgs[5]["content"]
    assert bash.startswith("[... earlier output cut]\n" + "x" * 10) and read.startswith("y" * K.READ_CHARS + "\n[...")
    tail = "\n\n[task] " + K.short_task("Fix the bug in a.py " * 40)
    assert bash.endswith(tail) and read.endswith(tail) and len(K.short_task("w " * 400)) <= K.TASK_CHARS + 4
    assert msgs[-1] == dict(role="assistant", content="Fixed it.")


def test_heliod_messages_become_the_same_steps():
    oa = [dict(role="system", content="Heliod's long prompt " * 300),
          dict(role="user", content=[dict(type="text", text="Make the tests pass.")]),
          dict(role="assistant", content="Looking.", tool_calls=[
              dict(id="c1", type="function", function=dict(name="bash", arguments='{"command": "ls"}')),
              dict(id="c2", type="function", function=dict(name="read", arguments='{"path": "x"}'))]),
          dict(role="tool", tool_call_id="c1", content="calc.py\ntests"),
          dict(role="tool", tool_call_id="c2", content="ignored: only the first call is kept"),
          dict(role="assistant", content=None, tool_calls=[
              dict(id="c3", type="function", function=dict(name="edit", arguments={"path": "calc.py", "edits": []}))]),
          dict(role="tool", tool_call_id="c3", content=[dict(type="text", text="Successfully replaced 1 block(s).")]),
          dict(role="user", content=[dict(type="text", text="Batch reminder: put the next edits in one call.")])]
    task, steps = K.from_openai(oa)
    assert task == "Make the tests pass." and len(steps) == 2
    assert steps[0] == dict(content="Looking.", tool_call=dict(name="bash", arguments=dict(command="ls")),
                            result="calc.py\ntests")
    assert steps[1]["tool_call"]["name"] == "edit" and steps[1]["result"] == "Successfully replaced 1 block(s)."
    msgs = K.to_model_messages(task, steps)
    assert "Heliod's long prompt" not in json.dumps(msgs) and msgs[-1]["role"] == "tool"
    tools = K.openai_tools()
    assert [t["function"]["name"] for t in tools] == K.NAMES
    assert tools[2]["function"]["parameters"]["properties"]["edits"]["items"]["required"] == ["oldText", "newText"]


def test_teacher_replies_and_tasks_parse():
    text = 'I will list files.\n<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'
    assert D.parse_teacher(text) == ("I will list files.", dict(name="bash", arguments=dict(command="ls")), None)
    assert D.parse_teacher("All done: add works.") == ("All done: add works.", None, None)
    assert D.parse_teacher("<tool_call>{oops}</tool_call>")[2] == "the tool call is not JSON"
    assert D.parse_teacher('<tool_call>{"name": "read", "arguments": "{\\"path\\": \\"a\\"}"}</tool_call>')[1] == \
        dict(name="read", arguments=dict(path="a"))
    good = "```json\n" + json.dumps(TASK) + "\n```"
    assert D.parse_task(good)["title"] == "Add two numbers"
    assert D.parse_task("```json\n" + json.dumps(dict(TASK, solution={"tests/test_calc.py": "x"})) + "\n```") is None
    assert D.parse_task("```json\n" + json.dumps(dict(TASK, files={"../calc.py": ADD})) + "\n```") is None
    assert D.parse_task("no json here") is None


def test_tasks_are_checked_and_runs_graded_by_their_tests(tmp_path):
    ok, why, _ = D.check_task(TASK, PY, str(tmp_path))
    assert ok and why is None
    assert D.check_task(dict(TASK, solution={"calc.py": ADD}), PY, str(tmp_path))[1] == "the reference fails"
    done = dict(TASK, files=dict(TASK["files"], **TASK["solution"]), hidden_tests={})
    assert D.check_task(done, PY, str(tmp_path))[1] == "the tests pass on the starting files"
    root = tmp_path / "run"
    root.mkdir()
    D.write_files(root, TASK["files"])
    D.write_files(root, TASK["solution"])
    (root / "tests" / "test_calc.py").write_text("def test_cheat():\n    assert True\n")   # restored before grading
    passed, _ = D.grade(str(root), TASK, PY)
    assert passed
    (root / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    assert not D.grade(str(root), TASK, PY)[0]


class Scripted:
    """A stand-in teacher: lists files, writes the solution, runs the tests, then answers."""

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def chat(self, convs, temperature=0.7, max_tokens=2048, tools=None):
        self.calls += 1
        out = []
        for c in convs:
            n = sum(m["role"] == "assistant" for m in c)
            out.append([
                '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>',
                'Writing it.<tool_call>{"name": "write", "arguments": {"path": "calc.py", "content": '
                '"def add(a, b):\\n    return a + b\\n"}}</tool_call>',
                '<tool_call>{"name": "bash", "arguments": {"command": "python -m pytest -q"}}</tool_call>',
                "I implemented add in calc.py; the tests pass."][min(n, 3)])
        return out


def test_rollout_sft_and_eval_with_stand_ins(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.jsonl"
    rows = [dict(TASK, id=f"t{i}", kind="implement", heldout=i == 0, title=f"Add {i}") for i in range(3)]
    tasks.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(D, "Teacher", Scripted)
    runs = tmp_path / "runs.jsonl"
    D.main(["rollout", "--teacher", "stand-in", "--tasks", str(tasks), "--split", "all", "--python_bin", PY,
            "--scratch", str(tmp_path / "s"), "--workers", "2", "--out", str(runs)])
    got = [json.loads(x) for x in open(runs)]
    assert len(got) == 3 and all(r["passed"] and r["finished"] for r in got)
    assert [s["tool_call"]["name"] for s in got[0]["steps"]] == ["bash", "write", "bash"]
    assert "passed" in got[0]["steps"][2]["result"]
    rep = json.load(open(str(runs) + ".report.json"))
    assert rep["passed"] == 1.0 and rep["valid_calls"] == 1.0 and rep["steps_mean"] == 3.0

    chat = tmp_path / "chat.jsonl.gz"
    with gzip.open(chat, "wt") as f:
        for i in range(10):
            f.write(json.dumps(dict(messages=[dict(role="user", content=f"hi {i}"),
                                              dict(role="assistant", content="hello")])) + "\n")
    out = tmp_path / "sft"
    D.main(["sft", "--runs", str(runs), "--chat", str(chat), "--chat_ratio", "1", "--repeat", "2",
            "--out", str(out)])
    rep = json.load(open(out / "report.json"))
    assert rep["passing_runs"] == 2 and rep["val"] == 1 and rep["train_conversations"] == 1 and rep["chat_rows"] == 1
    train = D.read_jsonl(str(out / "train.jsonl.gz"))
    assert len(train) == 3                                            # 1 coding conversation twice, 1 chat row
    coding = [r for r in train if r.get("source") == "agentic-coding"][0]
    check_messages(coding["messages"])
    assert coding["messages"][0]["content"] == K.SYSTEM and coding["messages"][-1]["content"].startswith("I implemented")
    assert coding["messages"][3]["content"].endswith("[task] " + K.short_task(TASK["task"]))

    import exealm.agent.backends as B
    import exealm.chat as CH

    class Backend:
        def __init__(self, *args, **kwargs):
            self.script = Scripted()

        def reply(self, messages):
            assert messages[0]["content"] == K.SYSTEM
            text = self.script.chat([[m for m in messages]])[0]
            content, call, err = D.parse_teacher(text)
            return dict(role="assistant", content=content, tool_call=call), err

    monkeypatch.setattr(CH, "load_chat_model", lambda ckpt, tok, dev: (None, None))
    monkeypatch.setattr(B, "ModelBackend", Backend)
    ev = tmp_path / "eval.jsonl"
    D.main(["eval", "--ckpt", "runs/stand-in", "--tasks", str(tasks), "--python_bin", PY, "--scratch",
            str(tmp_path / "e"), "--out", str(ev)])
    got = [json.loads(x) for x in open(ev)]
    assert len(got) == 1 and got[0]["passed"] and got[0]["model"] == "stand-in"


@pytest.mark.parametrize("cmd", ["python -m pytest -q", "ls -la tests", "grep -n def calc.py | head -3"])
def test_ordinary_commands_pass_the_check(cmd):
    assert K.check_command(cmd) is None


def test_hidden_tests_get_the_visible_imports_or_join_the_visible_file():
    t = D.normalize_task(dict(TASK, hidden_tests={"tests/test_more.py": "def test_neg():\n    assert add(-1, 1) == 0\n",
                                                  "tests/test_calc.py": "def test_zero():\n    assert add(0, 0) == 0\n"}))
    assert t["hidden_tests"]["tests/test_more.py"].startswith("from calc import add\n\ndef test_neg")
    joined = t["hidden_tests"]["tests/test_calc.py"]
    assert joined.startswith(TEST.rstrip("\n")) and joined.endswith("def test_zero():\n    assert add(0, 0) == 0\n")


def test_a_failing_task_is_repaired_once(tmp_path, monkeypatch):
    broken = dict(TASK, solution={"calc.py": "def add(a, b):\n    return a * b\n"})      # the reference is wrong

    class Writer:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, convs, temperature=0.7, max_tokens=2048, tools=None):
            out = []
            for c in convs:
                if len(c) == 1:
                    out.append("```json\n" + json.dumps(broken) + "\n```")
                else:
                    assert "With your solution, the tests failed." in c[-1]["content"] and "assert" in c[-1]["content"]
                    out.append("```json\n" + json.dumps(dict(TASK, title="Renamed")) + "\n```")
            return out

    monkeypatch.setattr(D, "Teacher", Writer)
    out = tmp_path / "tasks.jsonl"
    D.main(["tasks", "--teacher", "stand-in", "--n", "1", "--python_bin", PY, "--scratch", str(tmp_path),
            "--workers", "2", "--out", str(out)])
    rep = json.load(open(str(out) + ".report.json"))
    assert rep["kept"] == 1 and rep["repaired"] == 1 and rep["dropped"] == {}
    assert D.read_jsonl(str(out))[0]["title"] == "Add two numbers"                     # the title is kept
    D.main(["tasks", "--teacher", "stand-in", "--n", "1", "--repair", "0", "--python_bin", PY, "--scratch",
            str(tmp_path), "--workers", "2", "--out", str(out)])
    assert json.load(open(str(out) + ".report.json"))["dropped"] == {"the reference fails": 1}


def test_a_real_test_step_is_added_to_runs_that_never_tested(tmp_path):
    import random
    run = dict(id="t0", k=0, steps=[dict(content="", tool_call=dict(name="read", arguments=dict(path="calc.py")),
                                        result=ADD),
                                   dict(content="", tool_call=dict(name="write", arguments=dict(
                                       path="calc.py", content="def add(a, b):\n    return a + b\n")), result="ok")])
    got = D.with_test_step(run, TASK, PY, str(tmp_path), random.Random(0))
    assert got["test_step"] == "added" and len(got["steps"]) == 3
    last = got["steps"][-1]
    assert last["tool_call"] == dict(name="bash", arguments=dict(command="python -m pytest -q"))
    assert "1 passed" in last["result"] and last["content"] in D.TEST_LINES
    assert D.with_test_step(got, TASK, PY, str(tmp_path), random.Random(0)) is got            # already tested
    wrong = dict(run, steps=run["steps"][:1])                                               # never fixed the code
    assert D.with_test_step(wrong, TASK, PY, str(tmp_path), random.Random(0)) is None

