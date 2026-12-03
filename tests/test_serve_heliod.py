"""exealm/serve_heliod.py: the OpenAI-style endpoint a coding harness drives. Tool calls come back as "tool_calls",
streamed or not; the model reads the conversation as training rendered it (no harness prompt); a continued
conversation goes to the backend that holds it; bad requests are 400s."""
import json
import urllib.request

import pytest

from exealm.agent.coding import SYSTEM
from exealm.serve_heliod import CodingService, serve


class Stand:
    """A stand-in backend: calls bash ls, then read, then answers. Records what it was shown."""

    made = 0

    def __init__(self):
        Stand.made += 1
        self.shown, self.seen = [], []

    def reply(self, messages):
        self.shown.append(messages)
        n = sum(m["role"] == "tool" for m in messages)
        msg = [dict(role="assistant", content="Listing.", tool_call=dict(name="bash", arguments=dict(command="ls"))),
               dict(role="assistant", content="", tool_call=dict(name="read", arguments=dict(path="a.py"))),
               dict(role="assistant", content="Done: a.py looks right.", tool_call=None)][min(n, 2)]
        self.seen = list(messages) + [msg]
        return msg, None


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.headers.get("Content-Type"), r.read().decode()


@pytest.fixture
def server():
    Stand.made = 0
    service = CodingService(Stand, "exealm-test")
    httpd = serve(service, port=0)
    yield service, httpd.server_address[1]
    httpd.shutdown()


HELIOD = [dict(role="system", content="You are Heliod. " * 200), dict(role="user", content="Check a.py.")]
TOOLS = [dict(type="function", function=dict(name=n, parameters={})) for n in ("read", "bash", "edit", "write")]


def test_a_tool_call_then_a_continued_conversation_then_an_answer(server):
    service, port = server
    _, out = post(port, dict(model="exealm-test", messages=HELIOD, tools=TOOLS))
    r = json.loads(out)
    msg = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "tool_calls" and msg["content"] == "Listing."
    tc = msg["tool_calls"][0]
    assert tc["type"] == "function" and tc["function"]["name"] == "bash"
    assert json.loads(tc["function"]["arguments"]) == dict(command="ls")
    shown = service.pool[0].shown[0]
    assert shown[0]["content"] == SYSTEM and shown[1] == dict(role="user", content="Check a.py.")
    assert "Heliod" not in json.dumps(shown)                              # the harness prompt is not read
    conv = HELIOD + [msg, dict(role="tool", tool_call_id=tc["id"], content="a.py")]
    _, out = post(port, dict(messages=conv, tools=TOOLS))
    msg2 = json.loads(out)["choices"][0]["message"]
    assert msg2["tool_calls"][0]["function"]["name"] == "read" and Stand.made == 1   # the same backend continued
    assert service.pool[0].shown[1][-1]["content"].startswith("a.py\n\n[task] Check a.py.")
    conv += [msg2, dict(role="tool", tool_call_id=msg2["tool_calls"][0]["id"], content="x = 1")]
    _, out = post(port, dict(messages=conv, tools=TOOLS))
    r = json.loads(out)
    assert r["choices"][0]["finish_reason"] == "stop" and "tool_calls" not in r["choices"][0]["message"]
    assert r["choices"][0]["message"]["content"] == "Done: a.py looks right." and r["usage"]["total_tokens"] >= 0


def test_streaming_sends_the_turn_as_chunks(server):
    _, port = server
    ctype, out = post(port, dict(messages=HELIOD, tools=TOOLS, stream=True, stream_options=dict(include_usage=True)))
    assert ctype == "text/event-stream"
    lines = [x[len("data: "):] for x in out.split("\n\n") if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    ev = [json.loads(x) for x in lines[:-1]]
    assert ev[0]["choices"][0]["delta"] == dict(role="assistant", content="Listing.")
    call = ev[1]["choices"][0]["delta"]["tool_calls"][0]
    assert call["index"] == 0 and call["function"]["name"] == "bash" and call["id"].startswith("call_")
    assert ev[2]["choices"][0]["finish_reason"] == "tool_calls" and ev[3]["choices"] == [] and "usage" in ev[3]
    assert all(e["object"] == "chat.completion.chunk" for e in ev)


def test_models_health_and_bad_requests(server):
    _, port = server
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
        assert json.loads(r.read())["data"][0]["id"] == "exealm-test"
    for body in (dict(messages=[]), dict(messages=[dict(role="system", content="only a system prompt")])):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(port, body)
        assert e.value.code == 400


class Looper:
    """A stand-in that repeats its last call when greedy and reads tests/test_x.py when sampling."""

    def __init__(self):
        self.gen = dict(temperature=0, top_k=None)
        self.seen, self.draws = [], []

    def reply(self, messages):
        self.draws.append(self.gen["temperature"])
        path = "tests/test_x.py" if self.gen["temperature"] > 0 else "tests/test_main.py"
        msg = dict(role="assistant", content="", tool_call=dict(name="read", arguments=dict(path=path)))
        self.seen = list(messages) + [msg]
        return msg, None


def test_a_call_that_just_failed_is_drawn_again_with_sampling():
    from exealm.serve_heliod import failed_calls
    service = CodingService(Looper, "t")
    first = service.complete(dict(messages=[dict(role="user", content="Fix it.")]))
    call = first["choices"][0]["message"]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == dict(path="tests/test_main.py")
    conv = [dict(role="user", content="Fix it."), first["choices"][0]["message"],
            dict(role="tool", tool_call_id=call["id"], content="ENOENT: no such file or directory")]
    again = service.complete(dict(messages=conv))
    args = json.loads(again["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert args == dict(path="tests/test_x.py")                        # not the failed call again
    b = service.pool[-1]
    assert b.draws[-2:] == [0, 0.8] and b.gen == dict(temperature=0, top_k=None)   # greedy restored
    ok = [dict(tool_call=dict(name="read", arguments=dict(path="a")), result="x = 1")]
    assert failed_calls(ok) == [] and failed_calls(ok + [dict(tool_call=dict(name="bash", arguments={}),
                                                              result="Command exited with code 1")])

