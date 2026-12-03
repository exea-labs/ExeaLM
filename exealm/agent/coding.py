"""A coding agent's tools in Heliod's shapes, a workspace that runs them inside one folder, and the rendering that the
training data and the server share.

Heliod (Avneh's terminal coding agent, built on the pi agent libraries) gives a model four tools: read, bash, edit
and write, with pi's argument names (read: path, offset, limit; bash: command, timeout; edit: path and a list of
{oldText, newText}; write: path, content). Heliod's own system prompt and the tools' JSON schemas run to thousands of
tokens. ExeaLM reads text as 512-token windows and keeps little from two windows back (results/expanse/README.md,
section 27), so the model never sees that prompt. It sees:

    the short system prompt below, with each tool on one line
    the task
    its own turns, each ending in at most one tool call
    each tool result, cut (the start of a file, the end of a command's output), then a one-line reminder of the task

to_model_messages builds that conversation from a task and its steps. The training data (experiments/agentic) and the
server's Heliod mode (exealm/serve.py --client_tools) both call it, so the model is served exactly what it was
trained on.

Workspace runs the tools for the data and the evaluation, inside one folder: paths that resolve outside it are
refused, and with strict=True a shell command must be built from a short list of programs, with no absolute paths,
"..", "~" or command substitution. That is a guard against mistakes, not a sandbox: the Python a command runs can do
anything its user can. On Expanse, where the operating system's sandboxes are unavailable (no user namespaces), the
folders live on the compute node's local disk and HOME points into them.
"""
import json
import os
import re
import shlex
import signal
import subprocess
import time

TOOLS = [
    dict(name="read", description="Read a text file.",
         arguments={"path": "the file", "offset": "first line to show, from 1 (optional)",
                    "limit": "how many lines (optional)"}),
    dict(name="bash", description="Run a shell command in the project folder and see its output.",
         arguments={"command": "the command"}),
    dict(name="edit", description="Replace exact text in a file.",
         arguments={"path": "the file",
                    "edits": "a list of {\"oldText\": text that appears once in the file, \"newText\": what replaces it}"}),
    dict(name="write", description="Write a whole file, replacing it if it exists.",
         arguments={"path": "the file", "content": "the file's text"}),
]
NAMES = [t["name"] for t in TOOLS]

SYSTEM = "\n".join([
    "You are a coding agent working in a project folder. Look at the files, run commands and tests, and change the code "
    "until the task is done.",
    "Call one tool per turn: end the turn with {\"name\": ..., \"arguments\": {...}}. Its result comes in the next turn.",
    "Tools:"] + [f"- {t['name']}: {t['description']} Arguments: {json.dumps(t['arguments'], ensure_ascii=False)}"
                 for t in TOOLS] + [
    "Run the tests before you finish. When the task is done, say in one or two sentences what you changed, with no "
    "tool call."])

READ_CHARS, BASH_CHARS, OTHER_CHARS, TASK_CHARS = 2400, 1600, 600, 300


def openai_tools():
    """The tools as an OpenAI-style "tools" list with pi's JSON schemas (what the teacher model is given)."""
    s = lambda d: dict(type="string", description=d)                        # noqa: E731
    n = lambda d: dict(type="number", description=d)                        # noqa: E731
    params = dict(
        read=dict(type="object", properties=dict(path=s("Path to the file to read"), offset=n(
            "Line number to start reading from (1-indexed)"), limit=n("Maximum number of lines to read")),
            required=["path"]),
        bash=dict(type="object", properties=dict(command=s("Shell command to execute"), timeout=n(
            "Timeout in seconds (optional)")), required=["command"]),
        edit=dict(type="object", properties=dict(path=s("Path to the file to edit"), edits=dict(
            type="array", description="One or more targeted replacements, each matched against the original file",
            items=dict(type="object", properties=dict(oldText=s("Exact text, unique in the file"),
                                                      newText=s("Replacement text")),
                       required=["oldText", "newText"]))), required=["path", "edits"]),
        write=dict(type="object", properties=dict(path=s("Path to the file to write"), content=s(
            "Content to write to the file")), required=["path", "content"]))
    return [dict(type="function", function=dict(name=t["name"], description=t["description"],
                                                parameters=params[t["name"]])) for t in TOOLS]


# ------------------------------------------------------------------------------------------------------- rendering
def cut_result(name, text):
    """A tool result as the model reads it: the start of a file (READ_CHARS), the end of a command's output, where
    errors and test summaries are (BASH_CHARS), anything else short (OTHER_CHARS)."""
    text = text if isinstance(text, str) else str(text)
    if name == "bash":
        return text if len(text) <= BASH_CHARS else "[... earlier output cut]\n" + text[-BASH_CHARS:]
    limit = READ_CHARS if name == "read" else OTHER_CHARS
    return text if len(text) <= limit else text[:limit] + "\n[... rest cut]"


def short_task(task):
    t = " ".join(task.split())
    return t if len(t) <= TASK_CHARS else t[:TASK_CHARS].rsplit(" ", 1)[0] + " ..."


def to_model_messages(task, steps, final=None, system=SYSTEM):
    """The conversation the model reads: the system prompt, the task, then for each step {content, tool_call, result}
    the assistant turn and the tool turn (the result cut, then the task reminder), then the final answer if given."""
    msgs = [dict(role="system", content=system), dict(role="user", content=task)]
    reminder = "\n\n[task] " + short_task(task)
    for st in steps:
        msgs.append(dict(role="assistant", content=st.get("content", ""), tool_call=st.get("tool_call")))
        if st.get("tool_call") is not None:
            name = st["tool_call"].get("name", "")
            msgs.append(dict(role="tool", content=cut_result(name, st.get("result", "")) + reminder))
    if final is not None:
        msgs.append(dict(role="assistant", content=final))
    return msgs


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):                    # OpenAI content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


HARNESS_NUDGES = ("Batch reminder:",)


def from_openai(messages):
    """(task, steps) from an OpenAI-style conversation as Heliod sends it: the task is the first user message (later
    user messages are added to it), each assistant tool call pairs with its tool result. Only the first tool call of
    an assistant message is kept; the model makes one per turn."""
    task, steps, pending = None, [], {}
    for m in messages:
        role = m.get("role")
        if role == "user":
            text = _text(m.get("content"))
            if task is not None and text.lstrip().startswith(HARNESS_NUDGES):
                continue                             # Heliod's own reminders about its other tools
            task = text if task is None else task + "\n\n" + text
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            call, cid = None, None
            if calls:
                f = calls[0].get("function", {})
                args = f.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"_raw": args}
                call, cid = dict(name=f.get("name", ""), arguments=args if isinstance(args, dict) else {}), \
                    calls[0].get("id")
            st = dict(content=_text(m.get("content")), tool_call=call, result="")
            steps.append(st)
            if cid is not None:
                pending[cid] = st
        elif role == "tool":
            cid = m.get("tool_call_id")
            st = pending.pop(cid, None) if cid is not None else (steps[-1] if steps else None)
            if st is not None:                       # a result for a call that was not kept is left out
                st["result"] = _text(m.get("content"))
    return task or "", [st for st in steps if st["tool_call"] is not None or st["content"]]


# ------------------------------------------------------------------------------------------------------- workspace
ALLOWED = {"python", "python3", "pytest", "ls", "cat", "head", "tail", "grep", "wc", "echo", "mkdir", "touch", "sed",
           "find", "diff", "pwd", "sort", "uniq", "cut", "tr", "cp", "mv", "rm", "true", "printf", "cd", "test", "nl"}


OPS = {"&&", "||", ";", "|", "&", ";;", "|&"}
REDIRECTS = {">", ">>", "<", ">&", "&>", "<<", ">|", "&>>", "<&"}


def check_command(command):
    """None if a command may run in strict mode, else why not. The command is split into words with the shell's
    quoting (so a ";" inside quotes is not a separator), then into simple commands at && || ; | &."""
    if not isinstance(command, str) or not command.strip():
        return "empty command"
    if "`" in command or "$(" in command or "${" in command:
        return "command substitution is not allowed here"
    try:
        lex = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError as e:
        return f"cannot parse the command: {e}"
    segments, cur = [], []
    for t in tokens:
        if t in OPS:
            segments.append(cur)
            cur = []
        else:
            cur.append(t)
    segments.append(cur)
    for words in segments:
        words = [w for w in words if w not in REDIRECTS and not re.fullmatch(r"\d", w)]
        if not words:
            continue
        if "/" in words[0] or words[0] not in ALLOWED:
            return f"{words[0]!r} is not allowed here; allowed: {', '.join(sorted(ALLOWED))}"
        for w in words[1:]:
            if w.startswith("~") or ".." in w.split("/") or (w.startswith("/") and w != "/dev/null"):
                return f"paths must stay inside the project folder: {w!r}"
    return None


class Workspace:
    """The four tools, run in folder `root`. python_bin: a folder put first on PATH (the Python the tests run with).
    run(call) -> the result text. Paths may be relative to root or absolute inside it."""

    def __init__(self, root, python_bin=None, timeout=30, strict=True, max_file=2 << 20):
        self.root, self.timeout, self.strict, self.max_file = os.path.realpath(root), timeout, strict, max_file
        self.python_bin = python_bin
        os.makedirs(os.path.join(self.root, ".tmp"), exist_ok=True)

    def path(self, p):
        if not isinstance(p, str) or not p or "\x00" in p:
            raise ValueError("a path is a non-empty string")
        full = os.path.realpath(p if os.path.isabs(p) else os.path.join(self.root, p))
        if full != self.root and os.path.commonpath([self.root, full]) != self.root:
            raise ValueError(f"{p} is outside the project folder")
        return full

    def run(self, call):
        name, args = (call or {}).get("name"), (call or {}).get("arguments") or {}
        if name not in NAMES:
            return f"error: unknown tool {name!r}; the tools are {', '.join(NAMES)}"
        try:
            return getattr(self, "_" + name)(args)
        except (OSError, ValueError, TypeError, KeyError) as e:
            return f"error: {e}"

    def _read(self, a):
        p = self.path(a.get("path"))
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = f.read(self.max_file).split("\n")
        start = max(1, int(a.get("offset") or 1))
        limit = int(a.get("limit") or 2000)
        part = lines[start - 1:start - 1 + limit]
        text = "\n".join(part)
        end = start - 1 + len(part)
        if end < len(lines):
            text += f"\n\n[Showing lines {start}-{end} of {len(lines)}. Use offset={end + 1} to continue.]"
        return text

    def _write(self, a):
        content = a.get("content")
        if not isinstance(content, str):
            return "error: write needs \"content\" text"
        if len(content.encode("utf-8")) > self.max_file:
            return "error: the file is too large"
        p = self.path(a.get("path"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(self.path(p), "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} bytes to {a.get('path')}"

    def _edit(self, a):
        p = self.path(a.get("path"))
        edits = a.get("edits")
        if edits is None and "oldText" in a:
            edits = [dict(oldText=a["oldText"], newText=a.get("newText", ""))]
        if not isinstance(edits, list) or not edits:
            return "error: edit needs \"edits\": [{\"oldText\": ..., \"newText\": ...}]"
        with open(p, encoding="utf-8") as f:
            text = f.read()
        spans = []
        for i, e in enumerate(edits):
            old, new = e.get("oldText"), e.get("newText", "")
            if not isinstance(old, str) or not old or not isinstance(new, str):
                return f"error: edits[{i}] needs \"oldText\" and \"newText\" text"
            k = text.count(old)
            if k == 0:
                return (f"Could not find edits[{i}] in {a.get('path')}. The oldText must match exactly including all "
                        "whitespace and newlines.")
            if k > 1:
                return f"Found {k} occurrences of edits[{i}] in {a.get('path')}. The oldText must be unique."
            s = text.index(old)
            spans.append((s, s + len(old), new))
        spans.sort()
        if any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
            return "error: the edits overlap; merge them into one"
        for s, e, new in reversed(spans):
            text = text[:s] + new + text[e:]
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return f"Successfully replaced {len(spans)} block(s) in {a.get('path')}."

    def _bash(self, a):
        command = a.get("command")
        if self.strict:
            why = check_command(command)
            if why:
                return f"error: {why}"
        timeout = min(float(a.get("timeout") or self.timeout), self.timeout)
        env = dict(PATH=":".join(x for x in (self.python_bin, "/usr/bin", "/bin") if x), HOME=self.root,
                   TMPDIR=os.path.join(self.root, ".tmp"), LANG="C.UTF-8", LC_ALL="C.UTF-8",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

        def limits():
            os.setsid()
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 5, int(timeout) + 5))
                resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
                if os.uname().sysname == "Linux":
                    resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))
            except (ImportError, ValueError, OSError):
                pass

        t0 = time.time()
        proc = subprocess.Popen(["bash", "-c", command], cwd=self.root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=limits)
        try:
            out, _ = proc.communicate(timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            out, _ = proc.communicate()
            return (out or b"").decode("utf-8", "replace")[-BASH_CHARS:] + \
                f"\n\nCommand timed out after {round(time.time() - t0)} seconds"
        text = (out or b"").decode("utf-8", "replace").rstrip()
        if code:
            text = (text + "\n\n" if text else "") + f"Command exited with code {code}"
        return text or "(no output)"
