"""A small HTTP server for a chat checkpoint: the OpenAI-style chat completions call, one request at a time.

    python -m exealm.serve --ckpt runs/sft_exealm_3b --library entries.jsonl --port 8008
    curl -s localhost:8008/v1/chat/completions -d '{"messages": [{"role": "user", "content": "What is BM25?"}]}'

POST /v1/chat/completions takes {"messages": [...], "max_tokens", "temperature", "top_k", "tools": bool} and returns
{"choices": [{"message": {...}, "finish_reason"}], "usage": {...}, "steps": [...]}. With a library and "tools" true (the
default), the model may search it, as in `python -m exealm.chat --retrieve tool`; the calls and results it made are
in "steps", and the message is its final answer. GET /health says what is loaded.

Conversations are read as streams (exealm/infer.py). The server keeps the sessions of its last --sessions
conversations: a request that continues one of them (the same messages, then new ones) reads only the new messages.
It listens on 127.0.0.1 unless told otherwise; there is no authentication, so keep it on a trusted machine.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .chat_format import check_messages


class ChatService:
    """The model, its tools and a few cached sessions. backend_factory() makes a fresh backend (ModelBackend or a
    stand-in); a backend holding a conversation that the request continues is reused."""

    def __init__(self, backend_factory, tools=(), system=None, max_steps=4, sessions=4):
        from .agent.tools import system_prompt
        self.factory, self.tools = backend_factory, list(tools)
        self.system = system if system is not None else (system_prompt(self.tools) if self.tools else None)
        self.max_steps, self.size = max_steps, sessions
        self.cache = []                                      # [(backend, its conversation)], the newest last
        self.lock = threading.Lock()

    def _backend(self, messages):
        for i, (b, seen) in enumerate(self.cache):
            if len(seen) <= len(messages) and all(
                    {k: x.get(k) for k in ("role", "content", "tool_call")} ==
                    {k: y.get(k) for k in ("role", "content", "tool_call")} for x, y in zip(seen, messages)):
                return self.cache.pop(i)[0]
        if len(self.cache) >= self.size:
            self.cache.pop(0)
        return self.factory()

    def complete(self, body):
        from .agent import Agent
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise ValueError("\"messages\" must be a list")
        messages = [dict(m) for m in messages]
        check_messages(messages)
        if self.system and messages[0]["role"] != "system":
            messages = [dict(role="system", content=self.system)] + messages
        with self.lock:
            backend = self._backend(messages)
            if hasattr(backend, "gen"):
                for key, name in (("max_tokens", "max_new_tokens"), ("temperature", "temperature"), ("top_k", "top_k")):
                    if key in body:
                        backend.gen[name] = body[key]
            tools = self.tools if body.get("tools", True) else []
            agent = Agent(backend, tools, system="", max_steps=self.max_steps if tools else 1)
            t0 = time.time()
            n_read = getattr(getattr(backend, "session", None), "read", 0)
            out = agent.run(messages[-1]["content"] if messages[-1]["role"] == "user" else "", messages=messages)
            self.cache.append((backend, out["messages"]))
        new = out["messages"][len(messages):]
        final = new[-1] if out["stopped"] == "answer" else dict(role="assistant", content=out["answer"] or "")
        read = getattr(getattr(backend, "session", None), "read", 0) - n_read
        return dict(object="chat.completion", created=int(t0), choices=[dict(
            index=0, message=dict(role="assistant", content=final["content"]),
            finish_reason="stop" if out["stopped"] == "answer" else "max_steps")],
            steps=new[:-1] if out["stopped"] == "answer" else new, usage=dict(tokens_read=read),
            secs=round(time.time() - t0, 3))


def make_handler(service, info):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                return self._send(200, dict(ok=True, **info))
            self._send(404, dict(error="not found"))

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, dict(error="not found"))
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 4 << 20:
                    return self._send(413, dict(error="request too large"))
                body = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, service.complete(body))
            except (ValueError, KeyError, TypeError) as e:
                self._send(400, dict(error=str(e)))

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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="auto")
    ap.add_argument("--library", default=None)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=4)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    from .agent import ModelBackend, open_library
    from .agent.tools import SearchTool
    from .chat import load_chat_model
    from .train.pretrain import pick_device
    model, tok = load_chat_model(a.ckpt, a.tokenizer, pick_device(a.device))
    library = open_library(a.library, tok) if a.library else None
    tools = [SearchTool(library, a.topk)] if library is not None else []
    service = ChatService(lambda: ModelBackend(model, tok, a.window, a.max_new_tokens, a.temperature, a.top_k),
                          tools, max_steps=a.max_steps, sessions=a.sessions)
    httpd = serve(service, a.host, a.port, dict(ckpt=a.ckpt, library=a.library, window=a.window))
    print(f"serving {a.ckpt} on http://{a.host}:{httpd.server_address[1]}/v1/chat/completions", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
