"""What writes the assistant's turns: a checkpoint (ModelBackend) or a stand-in for tests (ScriptedBackend).

A backend has one method, reply(messages) -> (message, error): the next assistant message for the conversation so
far, and an error string when the model wrote a tool call that does not parse (the message then has
"tool_call": None and the loop tells the model).

ModelBackend keeps one StreamSession (exealm/infer.py) per conversation: each reply feeds only the messages added since
the last one (its own last turn is already in the state, exactly as it was sampled), so a long conversation costs one
window per new token, not its whole length. If the conversation it is given is not a continuation of the one it holds,
it starts a new session. `sampled` marks which of the session's tokens the model chose, so an RL rollout over
several turns can train on exactly those (exealm/train/rl.py).
"""
import torch

from ..chat_format import generation_prompt, parse_reply, render, tool_call_text
from ..infer import StreamSession


def _same(a, b):
    keys = ("role", "content", "tool_call")
    return [{k: m.get(k) for k in keys} for m in a] == [{k: m.get(k) for k in keys} for m in b]


class ModelBackend:
    def __init__(self, model, tok, window=512, max_new_tokens=512, temperature=0.7, top_k=40, seed=0):
        self.model, self.tok, self.window = model, tok, window
        self.gen = dict(max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
        self.generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
        self.end = tok.token_to_id("<|im_end|>")
        self.stops = [t for t in (self.end, tok.token_to_id("<|endoftext|>")) if t is not None]
        self.reset()

    def reset(self):
        self.session = StreamSession(self.model, self.window)
        self.seen = []                                       # the messages whose tokens are in the session
        self.sampled = []                                    # per token of the session: 1 if the model sampled it

    def _feed(self, ids, sampled=0):
        self.session.feed(ids)
        self.sampled += [sampled] * len(ids)

    @property
    def name(self):
        return f"model:{type(self.model).__name__}:{sum(p.numel() for p in self.model.parameters())}"

    def reply(self, messages):
        if len(messages) < len(self.seen) or not _same(messages[:len(self.seen)], self.seen):
            self.reset()
        new = messages[len(self.seen):]
        if new:
            self._feed(render(new, self.tok)[0])
        self._feed(generation_prompt(self.tok))
        before = len(self.session)
        ids = self.session.generate(stop=self.stops, generator=self.generator, **self.gen)[0]
        self.sampled += [1] * (len(self.session) - before)   # its tokens and the stop token it chose
        if self.session.ids[0][-1] != self.end:              # cut by the length limit or <|endoftext|>: close the turn
            self._feed([self.end])
        msg, err = parse_reply(ids, self.tok)
        self.seen = list(messages) + [msg]
        return msg, err


class ScriptedBackend:
    """A stand-in model that says what it is told, for testing the loop without weights. replies: a list whose items
    are a string (a final answer), a message dict (e.g. {"role": "assistant", "content": "", "tool_call": {...}}), or
    a function of the conversation returning either. After the last item it answers "(no more replies)"."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []                                      # the conversations it was shown

    def reply(self, messages):
        self.calls.append([dict(m) for m in messages])
        r = self.replies.pop(0) if self.replies else "(no more replies)"
        if callable(r):
            r = r(messages)
        if isinstance(r, str):
            return dict(role="assistant", content=r), None
        msg = dict(r, role="assistant")
        msg.setdefault("content", "")
        if msg.get("tool_call") is not None:
            tool_call_text(msg["tool_call"])                # must serialize like a real call
        return msg, msg.pop("error", None)


def search_then_answer(messages):
    """A stand-in policy for ScriptedBackend: search for the user's question first, then answer with the title of the
    first entry the search returned."""
    if messages[-1]["role"] != "tool":
        question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        return dict(content="", tool_call=dict(name="search", arguments=dict(query=question)))
    first = messages[-1]["content"].split("\n", 1)[0]
    return "From the library: " + first.split("] ", 1)[-1]
