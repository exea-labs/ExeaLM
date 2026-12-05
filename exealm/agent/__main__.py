"""Run the agent on one task from the command line.

    python -m exealm.agent --ckpt runs/sft_exealm_3b --library data/library/entries.jsonl \\
        --scratch runs/agent/scratch --transcript runs/agent/transcript.jsonl \\
        --task "Write fib(n) to fib.py, test it on n = 10, and report the result."
    python -m exealm.agent --stand_in --library tests/fixtures/... --task "..."     # no weights: search, then answer

The python tool needs a sandbox on this machine (exealm/agent/sandbox.py); without one it is left out.
"""
import argparse
import json
import sys

from .backends import ModelBackend, ScriptedBackend, search_then_answer
from .library import open_library
from .loop import Agent
from .sandbox import available
from .tools import default_tools


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="hf:<run>, a run folder, a .pt file (exealm.hub.load_ckpt)")
    ap.add_argument("--tokenizer", default="auto", help="'auto' (the checkpoint's own), or a path")
    ap.add_argument("--stand_in", action="store_true", help="no model: search for the task, answer with the first hit")
    ap.add_argument("--task", required=True)
    ap.add_argument("--library", default=None, help="entries .jsonl(.gz) or an index folder (exealm/agent/library.py)")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--retrieve", default="tool", choices=["tool", "always"],
                    help="always: search for the task first and put the entries before it")
    ap.add_argument("--scratch", default=None, help="the folder the file and python tools work in")
    ap.add_argument("--timeout", type=float, default=20.0, help="seconds for each python call")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--transcript", default=None)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):    # Windows consoles default to a legacy code page
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not a.stand_in and not a.ckpt:
        ap.error("give --ckpt, or --stand_in to run without a model")
    tok = model = None
    if not a.stand_in:
        from ..chat import load_chat_model
        model, tok = load_chat_model(a.ckpt, a.tokenizer, a.device)
    library = open_library(a.library, tok) if a.library else None
    scratch = a.scratch
    if scratch and available() is None:
        print("no sandbox on this machine: the python tool is left out", file=sys.stderr)
    tools = default_tools(scratch, library, a.topk, a.timeout)
    if scratch and available() is None:
        tools = [t for t in tools if t.name != "python"]
    backend = ScriptedBackend([search_then_answer] * a.max_steps) if a.stand_in else \
        ModelBackend(model, tok, a.window, a.max_new_tokens, a.temperature, a.top_k, a.seed)
    agent = Agent(backend, tools, max_steps=a.max_steps, transcript=a.transcript,
                  retrieve="always" if (a.retrieve == "always" and library is not None) else None)
    out = agent.run(a.task)
    agent.transcript.close()
    print(json.dumps(dict(answer=out["answer"], stopped=out["stopped"], steps=out["steps"], secs=out["secs"]),
                     ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
