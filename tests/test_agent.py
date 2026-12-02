"""The agent harness: the sandbox, the file tools' boundary, the library search, the loop with a stand-in model and
with a tiny real one, and the transcript."""
import json
import os
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("tokenizers")
import _tiny  # noqa: E402
from exealm.agent import (Agent, ModelBackend, ScriptedBackend, SearchTool, TextLibrary, Transcript,  # noqa: E402
                          default_tools, run_python, search_then_answer)
from exealm.agent.library import open_library, words  # noqa: E402
from exealm.agent.sandbox import SandboxUnavailable, available  # noqa: E402
from exealm.agent.tools import ListFiles, ReadFile, WriteFile, inside  # noqa: E402
from exealm.chat_format import chat_tokenizer  # noqa: E402

needs_sandbox = pytest.mark.skipif(available() is None, reason="no sandbox (sandbox-exec, bwrap, apptainer, unshare)")

ENTRIES = [dict(id=1, title="Gated DeltaNet", text="The gated delta rule decays the state with a learned gate."),
           dict(id=2, title="BM25", text="BM25 ranks documents by term frequency and inverse document frequency."),
           dict(id=3, title="RoPE", text="Rotary position embeddings rotate queries and keys by position."),
           dict(id=4, title="富士山", text="富士山は日本で一番高い山です。")]


@needs_sandbox
def test_sandbox_runs_code_with_a_time_limit_and_no_network(tmp_path):
    r = run_python("print(6 * 7)\nopen('out.txt', 'w').write('x')", str(tmp_path))
    assert r["status"] == "ok" and r["stdout"] == "42\n" and (tmp_path / "out.txt").exists()
    r = run_python("while True:\n    pass", str(tmp_path), timeout=1.5)
    assert r["status"] == "timeout" and r["secs"] < 10
    r = run_python("import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=3)", str(tmp_path))
    assert r["status"] == "error" and "OSError" in r["stderr"] or "PermissionError" in r["stderr"]
    r = run_python("import _socket\ns = _socket.socket()\ns.settimeout(3)\ns.connect(('1.1.1.1', 53))", str(tmp_path))
    assert r["status"] == "error"                                   # the OS sandbox, not only the Python guard
    r = run_python("raise ValueError('boom')", str(tmp_path))
    assert r["status"] == "error" and "ValueError: boom" in r["stderr"] and "main.py" in r["stderr"]


@needs_sandbox
@pytest.mark.skipif(available() not in ("sandbox-exec", "bwrap"), reason="file isolation needs sandbox-exec or bwrap")
def test_sandbox_writes_only_in_its_folder(tmp_path):
    work, outside = tmp_path / "work", tmp_path / "outside.txt"
    r = run_python(f"open({str(outside)!r}, 'w').write('x')", str(work))
    assert r["status"] == "error" and not outside.exists()
    home = os.path.expanduser("~")
    r = run_python(f"import os\nprint(len(os.listdir({home!r})))", str(work))
    # sandbox-exec refuses to read the home folder; bwrap shows an empty folder in its place
    hidden = r["status"] == "error" or (r["stdout"].strip() == "0" and len(os.listdir(home)) > 0)
    assert hidden or sys.prefix.startswith(home)


def test_unsandboxed_is_refused_unless_asked(tmp_path, monkeypatch):
    import exealm.agent.sandbox as sb
    monkeypatch.setattr(sb, "available", lambda python=None: None)
    with pytest.raises(SandboxUnavailable):
        sb.run_python("print(1)", str(tmp_path))
    assert sb.run_python("print(1)", str(tmp_path), allow_unsandboxed=True)["sandbox"] == "none"


def test_file_tools_stay_in_the_scratch_folder(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    try:
        os.symlink(tmp_path / "secret.txt", scratch / "link.txt")
    except OSError:                                                    # Windows without the privilege
        pass
    w, r, ls = WriteFile(str(scratch)), ReadFile(str(scratch)), ListFiles(str(scratch))
    assert w.run(dict(path="a/b.txt", content="hello")).startswith("wrote 5 bytes")
    assert r.run(dict(path="a/b.txt")) == "hello"
    assert "a/b.txt" in ls.run({})
    bads = ["../secret.txt", str(tmp_path / "secret.txt"), "a/../../secret.txt"]
    bads += ["link.txt"] if (scratch / "link.txt").is_symlink() else []
    for bad in bads:
        assert r.run(dict(path=bad)).startswith("error:")
        assert w.run(dict(path=bad, content="x")).startswith("error:")
    assert (tmp_path / "secret.txt").read_text() == "secret"
    with pytest.raises(ValueError):
        inside(str(scratch), "")


def test_text_library_finds_the_entry_and_reads_japanese():
    lib = TextLibrary(ENTRIES)
    assert lib.search("how does the gated delta rule forget?", 2)[0]["title"] == "Gated DeltaNet"
    assert lib.search("rank documents by term frequency")[0]["id"] == 2
    assert lib.search("日本で一番高い山")[0]["title"] == "富士山"
    assert lib.search("zzzz") == []
    assert "富士" in words("富士山です")


def test_token_library_searches_the_studys_index(tmp_path):
    tok = _tiny.tokenizer(tmp_path)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "library"))
    import index as ix
    from exealm.data.loader import TokenShards
    lib = tmp_path / "lib"
    lib.mkdir()
    texts = ["Apples\nred apple red apple", "Sky\nblue sky blue sky", "Leaf\ngreen leaf"]
    eot = tok.token_to_id("<|endoftext|>")
    toks, offs = [], []
    for t in texts:
        offs.append(len(toks))
        toks += tok.encode(t).ids + [eot]
    np.array(toks, dtype=np.uint16).tofile(lib / "tokens.bin")
    np.save(lib / "offsets.npy", np.array(offs, dtype=np.int64))
    (lib / "meta.json").write_text(json.dumps(dict(dtype="uint16", vocab_size=tok.get_vocab_size(),
                                                   n_tokens=len(toks), n_docs=len(offs))))
    ptr, doc, w, df = ix.build(TokenShards(str(lib)))
    ix.save(str(tmp_path / "idx"), ptr, doc, w, df, dict(library=str(lib), n_docs=len(offs), base=0))
    search = open_library(str(tmp_path / "idx"), tok, max_df=1.0)
    hit = search.search("blue sky", 2)[0]
    assert hit["title"] == "Sky" and "blue sky" in hit["text"]


def test_loop_with_a_stand_in_searches_then_answers(tmp_path):
    path = tmp_path / "t.jsonl"
    agent = Agent(ScriptedBackend([search_then_answer, search_then_answer]), [SearchTool(TextLibrary(ENTRIES))],
                  transcript=str(path))
    out = agent.run("How does the gated delta rule forget?")
    agent.transcript.close()
    assert out["stopped"] == "answer" and out["steps"] == 2 and "Gated DeltaNet" in out["answer"]
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert "<|retrieved|>[1] Gated DeltaNet" in out["messages"][3]["content"]
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["event"] for e in events] == ["start", "assistant", "tool", "assistant", "end"]
    assert events[1]["tool_call"]["name"] == "search" and events[2]["ok"] and events[-1]["answer"] == out["answer"]
    assert "search" in events[0]["messages"][0]["content"]          # the system prompt lists the tools


def test_loop_reports_unknown_tools_bad_calls_and_stops_at_max_steps():
    replies = [dict(tool_call=dict(name="nope", arguments={})), dict(content="x", tool_call=None, error="bad JSON"),
               dict(tool_call=dict(name="search", arguments={}))]
    agent = Agent(ScriptedBackend(replies), [SearchTool(TextLibrary(ENTRIES))], max_steps=3)
    out = agent.run("q")
    assert out["stopped"] == "max_steps" and out["answer"] is None
    tools = [m["content"] for m in out["messages"] if m["role"] == "tool"]
    assert "no tool 'nope'" in tools[0] and "bad JSON" in tools[1] and "non-empty" in tools[2]


def test_always_retrieve_puts_entries_before_the_question():
    agent = Agent(ScriptedBackend(["done"]), [SearchTool(TextLibrary(ENTRIES))], retrieve="always")
    out = agent.run("BM25 term frequency")
    assert [m["role"] for m in out["messages"]] == ["system", "tool", "user", "assistant"]
    assert "BM25" in out["messages"][1]["content"]


@needs_sandbox
def test_python_and_file_tools_through_the_loop(tmp_path):
    tools = default_tools(str(tmp_path / "scratch"))
    replies = [dict(tool_call=dict(name="write_file", arguments=dict(path="f.py", content="print(sum(range(10)))"))),
               dict(tool_call=dict(name="python", arguments=dict(code="exec(open('f.py').read())"))),
               lambda msgs: "The sum is " + msgs[-1]["content"].split("stdout:\n")[1].strip()]
    out = Agent(ScriptedBackend(replies), tools).run("Sum 0..9 with a script.")
    assert out["answer"] == "The sum is 45"


def test_model_backend_reads_only_new_turns_and_marks_its_tokens(tmp_path):
    tok = chat_tokenizer(_tiny.tokenizer(tmp_path))
    m = _tiny.model(tok.get_vocab_size())
    b = ModelBackend(m, tok, window=16, max_new_tokens=6, temperature=1.0, seed=0)
    msgs = [dict(role="user", content="red")]
    msg, err = b.reply(msgs)
    assert msg["role"] == "assistant" and len(b.sampled) == len(b.session)
    session = b.session
    msgs = msgs + [msg, dict(role="user", content="blue")]
    read = session.read
    b.reply(msgs)
    assert b.session is session                       # the same stream, continued
    assert session.read - read < 16 * 8               # not the whole conversation again for every token
    assert sum(b.sampled) >= 2 and len(b.sampled) == len(b.session)
    end = tok.token_to_id("<|im_end|>")
    assert b.session.ids[0][-1] == end
    b.reply([dict(role="user", content="green")])     # a different conversation: a new session
    assert b.session is not session
    with torch.no_grad():
        out = Agent(b, [SearchTool(TextLibrary(ENTRIES))], max_steps=2, transcript=Transcript()).run("red")
    assert out["stopped"] in ("answer", "max_steps")


def test_agent_cli_runs_the_stand_in(tmp_path, capsys):
    from exealm.agent.__main__ import main
    lib = tmp_path / "lib.jsonl"
    lib.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ENTRIES), encoding="utf-8")
    out = main(["--stand_in", "--library", str(lib), "--task", "rotary position embeddings",
                "--transcript", str(tmp_path / "t.jsonl")])
    assert "RoPE" in out["answer"] and json.loads(capsys.readouterr().out.strip())["stopped"] == "answer"
