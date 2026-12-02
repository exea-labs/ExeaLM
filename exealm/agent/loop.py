"""The agent loop: the model writes, calls a tool, reads its result, and writes again, until it answers.

    agent = Agent(backend, tools, transcript="runs/agent/transcript.jsonl")
    out = agent.run("Fit y = a exp(b x) to the data in data.csv and report a and b.")
    out["answer"], out["stopped"], out["steps"]

One step is one assistant turn. A turn with a tool call gets the tool's result in a tool turn; a call to a tool that
does not exist, or that does not parse, gets an error message instead, and the model goes on. The loop ends at the
first turn without a tool call (stopped "answer") or after max_steps turns (stopped "max_steps").

retrieve="always" searches the library for the task before the model starts and puts the entries in a tool turn
before the question, the layout of RAG post-training (experiments/post/rag_post.sh) and of SFT rows built with
--entries before (exealm/data/sft_build.py). The model can still call search itself.

The transcript is JSON lines, one event per line, written as they happen (flushed), so a run that dies leaves what it
did: "start" (task, tools, backend, settings), "assistant" (each turn, its tool call and parse error, seconds),
"tool" (name, arguments, result, seconds), "end" (stopped, answer, steps, seconds).
"""
import json
import os
import time

from .tools import system_prompt


class Transcript:
    def __init__(self, path=None):
        self.path = path
        self.events = []
        self.f = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")

    def write(self, event, **fields):
        rec = dict(event=event, time=round(time.time(), 3), **fields)
        self.events.append(rec)
        if self.f:
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()
        return rec

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


class Agent:
    def __init__(self, backend, tools=(), system=None, max_steps=8, transcript=None, retrieve=None,
                 max_result_chars=8000):
        self.backend = backend
        self.tools = {t.name: t for t in tools}
        self.system = system if system is not None else system_prompt(list(self.tools.values()))
        self.max_steps, self.max_result_chars = max_steps, max_result_chars
        self.retrieve = retrieve
        if retrieve == "always" and "search" not in self.tools:
            raise ValueError("retrieve='always' needs a search tool")
        self.transcript = transcript if isinstance(transcript, Transcript) else Transcript(transcript)

    def start(self, task, history=()):
        """The conversation the model starts from: system, (entries), the task."""
        messages = [dict(role="system", content=self.system)] if self.system else []
        messages += list(history)
        if self.retrieve == "always":
            messages.append(dict(role="tool", content=self.tools["search"].run(dict(query=task))))
        messages.append(dict(role="user", content=task))
        return messages

    def call(self, name, arguments):
        tool = self.tools.get(name)
        if tool is None:
            return False, f"error: there is no tool {name!r}; the tools are {sorted(self.tools)}"
        try:
            out = tool.run(arguments)
        except Exception as e:                               # a tool's bug must not end the run
            return False, f"error: {type(e).__name__}: {e}"
        out = str(out)
        if len(out) > self.max_result_chars:
            out = out[:self.max_result_chars] + "\n... (cut)"
        return not out.startswith("error:"), out

    def run(self, task, messages=None):
        """Run until an answer or max_steps. Returns {"answer", "stopped", "steps", "messages", "secs"}."""
        t0 = time.time()
        messages = list(messages) if messages is not None else self.start(task)
        self.transcript.write("start", task=task, tools=[t.spec() for t in self.tools.values()],
                              backend=getattr(self.backend, "name", type(self.backend).__name__),
                              max_steps=self.max_steps, retrieve=self.retrieve, messages=messages)
        answer, stopped, step = None, "max_steps", 0
        for step in range(1, self.max_steps + 1):
            t1 = time.time()
            msg, err = self.backend.reply(messages)
            messages.append(msg)
            call = msg.get("tool_call")
            self.transcript.write("assistant", step=step, content=msg["content"], tool_call=call, error=err,
                                  secs=round(time.time() - t1, 3))
            if err is not None:
                messages.append(dict(role="tool", content=f"error: {err}"))
                self.transcript.write("tool", step=step, name=None, arguments=None, result=messages[-1]["content"],
                                      ok=False, secs=0.0)
                continue
            if call is None:
                answer, stopped = msg["content"], "answer"
                break
            t1 = time.time()
            ok, result = self.call(call["name"], call.get("arguments", {}))
            messages.append(dict(role="tool", name=call["name"], content=result))
            self.transcript.write("tool", step=step, name=call["name"], arguments=call.get("arguments", {}),
                                  result=result, ok=ok, secs=round(time.time() - t1, 3))
        out = dict(answer=answer, stopped=stopped, steps=step, messages=messages, secs=round(time.time() - t0, 3))
        self.transcript.write("end", stopped=stopped, answer=answer, steps=step, secs=out["secs"])
        return out
