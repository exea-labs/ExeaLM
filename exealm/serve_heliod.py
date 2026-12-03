"""An OpenAI-compatible endpoint for coding harnesses that run the tools themselves (Heliod, and other pi-based or
OpenAI-style agents): the model returns tool calls, the harness runs them and sends the results back.

    python -m exealm.serve_heliod --ckpt runs/agentic_exealm_3b --port 8008 --device mps

POST /v1/chat/completions takes the OpenAI chat call ({"model", "messages", "tools", "stream", ...}) and returns one
assistant turn: text, and at most one tool call in "tool_calls" (finish_reason "tool_calls"), or a final answer
(finish_reason "stop"). With "stream": true the same turn comes as server-sent events, ending with a usage chunk and
"data: [DONE]". GET /v1/models lists the one model; GET /health says what is loaded.

The model never reads the harness's own system prompt or tool schemas. exealm.agent.coding.from_openai reads the
conversation into the task and its steps, and to_model_messages renders them exactly as the training conversations
were rendered (experiments/agentic/coding_data.py): the short system prompt with Heliod's four tools (read, bash, edit,
write), the task, the steps, each tool result cut and followed by a reminder of the task. A request that continues
the conversation the server read last reads only the new turns.

Listens on 127.0.0.1 unless told otherwise; there is no authentication, so keep it on a trusted machine (reach it
from another one through an SSH tunnel).
"""
import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent.coding import NAMES, from_openai, to_model_messages

FAILED = ("error", "Error", "No such file", "ENOENT", "not found", "Could not find", "Command exited with code",
          "timed out")


def failed_calls(steps, last=4):
    """The tool calls among the last few steps whose results look like failures."""
    return [st["tool_call"] for st in steps[-last:]
            if st.get("tool_call") is not None and any(m in (st.get("result") or "") for m in FAILED)]


class CodingService:
    """The model behind the endpoint. backend_factory() makes a fresh backend (exealm.agent.backends.ModelBackend, or
    a stand-in with reply(messages) -> (message, error)); a few are kept, each holding one conversation."""

    def __init__(self, backend_factory, model_id="exealm-3b", sessions=4, max_new_tokens=1024, retries=3,
                 retry_temperature=0.8):
        self.factory, self.model_id, self.size = backend_factory, model_id, sessions
        self.max_new_tokens, self.retries, self.retry_temperature = max_new_tokens, retries, retry_temperature
        self.pool = []                                       # backends, the most recently used last
        self.lock = threading.Lock()

    def _backend(self, msgs):
        for i, b in enumerate(self.pool):
            seen = getattr(b, "seen", None)
            if seen and len(seen) <= len(msgs) and all(
                    {k: x.get(k) for k in ("role", "content", "tool_call")} ==
                    {k: y.get(k) for k in ("role", "content", "tool_call")} for x, y in zip(seen, msgs)):
                return self.pool.pop(i)
        if len(self.pool) >= self.size:
            self.pool.pop(0)
        return self.factory()

    def turn(self, body):
        """(content, tool call or None, tokens read, tokens written) for one request."""
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("\"messages\" must be a non-empty list")
        task, steps = from_openai(messages)
        if not task:
            raise ValueError("no user message")
        msgs = to_model_messages(task, steps)
        if msgs[-1]["role"] == "assistant":                 # a final answer was the last turn: nothing to continue
            msgs = msgs[:-1]
        with self.lock:
            b = self._backend(msgs)
            limit = body.get("max_completion_tokens") or body.get("max_tokens")
            if hasattr(b, "gen") and limit:
                b.gen["max_new_tokens"] = min(int(limit), self.max_new_tokens)
            before = len(getattr(b, "session", ()) or ())
            msg, err = b.reply(msgs)
            bad = failed_calls(steps)                      # greedy decoding repeats a call that just failed:
            tries = 0                                      # draw that turn again with some randomness
            while msg.get("tool_call") is not None and msg["tool_call"] in bad and tries < self.retries \
                    and hasattr(b, "gen"):
                saved = dict(b.gen)
                b.gen.update(temperature=self.retry_temperature, top_k=40)
                msg, err = b.reply(msgs)
                b.gen.clear()
                b.gen.update(saved)
                tries += 1
            after = len(getattr(b, "session", ()) or ())
            self.pool.append(b)
        call = msg.get("tool_call")
        if err or (call is not None and call.get("name") not in NAMES):
            call = None                                      # an unusable call ends the turn as text
        return msg.get("content", ""), call, max(0, after - before), len((msg.get("content") or "").split())

    def complete(self, body):
        t0 = time.time()
        content, call, read, wrote = self.turn(body)
        cid = "call_" + uuid.uuid4().hex[:12]
        message = dict(role="assistant", content=content or None)
        if call is not None:
            message["tool_calls"] = [dict(id=cid, type="function", function=dict(
                name=call["name"], arguments=json.dumps(call.get("arguments", {}), ensure_ascii=False)))]
        return dict(id="chatcmpl-" + uuid.uuid4().hex[:12], object="chat.completion", created=int(t0),
                    model=self.model_id, choices=[dict(index=0, message=message,
                                                       finish_reason="tool_calls" if call else "stop")],
                    usage=dict(prompt_tokens=read, completion_tokens=wrote, total_tokens=read + wrote),
                    secs=round(time.time() - t0, 3))

    def chunks(self, body):
        """The same turn as chat.completion.chunk objects, for "stream": true."""
        full = self.complete(body)
        msg, base = full["choices"][0]["message"], dict(id=full["id"], object="chat.completion.chunk",
                                                       created=full["created"], model=full["model"])
        yield dict(base, choices=[dict(index=0, delta=dict(role="assistant", content=msg["content"] or ""),
                                       finish_reason=None)])
        for i, tc in enumerate(msg.get("tool_calls") or []):
            yield dict(base, choices=[dict(index=0, delta=dict(tool_calls=[dict(index=i, **tc)]), finish_reason=None)])
        yield dict(base, choices=[dict(index=0, delta={}, finish_reason=full["choices"][0]["finish_reason"])])
        yield dict(base, choices=[], usage=full["usage"])


def make_handler(service, info):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.rstrip("/")
            if path == "/health":
                return self._send(200, dict(ok=True, **info))
            if path in ("/v1/models", "/models"):
                return self._send(200, dict(object="list", data=[dict(id=service.model_id, object="model",
                                                                      owned_by="exea-labs")]))
            self._send(404, dict(error="not found"))

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._send(404, dict(error="not found"))
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 16 << 20:
                    return self._send(413, dict(error="request too large"))
                body = json.loads(self.rfile.read(n) or b"{}")
                if not body.get("stream"):
                    return self._send(200, service.complete(body))
                events = list(service.chunks(body))           # the whole turn first, so an error is still a 400
                data = b"".join(b"data: " + json.dumps(e, ensure_ascii=False).encode("utf-8") + b"\n\n"
                                for e in events) + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (ValueError, KeyError, TypeError) as e:
                self._send(400, dict(error=dict(message=str(e), type="invalid_request_error")))

        def log_message(self, fmt, *args):
            pass

    return Handler


def serve(service, host="127.0.0.1", port=8008, info=None):
    """Start the server in a background thread; returns it (server.server_address has the port)."""
    httpd = ThreadingHTTPServer((host, port), make_handler(service, info or {}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="a coding-agent fine-tune (experiments/agentic), any load_ckpt name")
    ap.add_argument("--tokenizer", default="auto")
    ap.add_argument("--model_id", default="exealm-3b-coder", help="the name the harness selects")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0, help="0: greedy, as the evaluation")
    ap.add_argument("--top_k", type=int, default=0)
    a = ap.parse_args(argv)
    from .agent.backends import ModelBackend
    from .chat import load_chat_model
    model, tok = load_chat_model(a.ckpt, a.tokenizer, a.device)
    service = CodingService(lambda: ModelBackend(model, tok, a.window, a.max_new_tokens, a.temperature,
                                                 a.top_k or None), a.model_id, max_new_tokens=a.max_new_tokens)
    httpd = serve(service, a.host, a.port, dict(ckpt=a.ckpt, model=a.model_id, device=a.device))
    print(f"serving {a.ckpt} as {a.model_id} on http://{a.host}:{httpd.server_address[1]}/v1", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
