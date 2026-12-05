"""The tools an agent may call: library search, Python in the sandbox, and files in one scratch folder.

A tool has a name, a one-line description, the arguments it takes (name: description) and run(arguments) -> str.
Whatever it returns goes back to the model as the content of a tool turn. A tool that fails returns "error: ..."
rather than raising, so the model can read what went wrong and try again.

The file tools only touch paths inside their scratch folder: a path is resolved (symbolic links included) and refused
if it lands outside, so neither "../" nor a link the model's own code made can reach the rest of the disk.
"""
import json
import os

from ..chat_format import format_entries
from .sandbox import run_python


class Tool:
    name = ""
    description = ""
    arguments = {}

    def run(self, arguments):
        raise NotImplementedError

    def spec(self):
        return dict(name=self.name, description=self.description, arguments=self.arguments)


class SearchTool(Tool):
    name = "search"
    description = "Search the library of research and code entries. Returns the best entries, the best first."
    arguments = {"query": "what to look for, in a few words or a question"}

    def __init__(self, library, k=3, max_chars=4000):
        self.library, self.k, self.max_chars = library, k, max_chars
        self.last = []                                       # the last search's entries, for the transcript

    def run(self, arguments):
        q = arguments.get("query")
        if not isinstance(q, str) or not q.strip():
            return "error: search needs a non-empty \"query\""
        self.last = self.library.search(q, self.k)
        return format_entries(self.last, self.max_chars)


class PythonTool(Tool):
    name = "python"
    description = ("Run a Python script in a sandbox (no network, files only in the scratch folder, a time limit). "
                   "Returns its exit status, standard output and standard error.")
    arguments = {"code": "the script"}

    def __init__(self, scratch, timeout=20.0, max_output=4000, allow_unsandboxed=False):
        self.scratch, self.timeout, self.max_output = scratch, timeout, max_output
        self.allow_unsandboxed = allow_unsandboxed

    def run(self, arguments):
        code = arguments.get("code")
        if not isinstance(code, str):
            return "error: python needs a \"code\" string"
        r = run_python(code, self.scratch, timeout=self.timeout, max_output=self.max_output,
                       allow_unsandboxed=self.allow_unsandboxed)
        out = f"status: {r['status']} (exit code {r['returncode']}, {r['secs']} s)\n"
        if r["stdout"]:
            out += "stdout:\n" + r["stdout"].rstrip() + "\n"
        if r["stderr"]:
            out += "stderr:\n" + r["stderr"].rstrip() + "\n"
        return out


def inside(scratch, path):
    """The real path of `path` inside the scratch folder, or ValueError if it resolves outside it."""
    root = os.path.realpath(scratch)
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError("a path is a non-empty string")
    full = os.path.realpath(os.path.join(root, path))
    if full != root and os.path.commonpath([root, full]) != root:
        raise ValueError(f"{path!r} is outside the scratch folder")
    return full


class ReadFile(Tool):
    name = "read_file"
    description = "Read a text file in the scratch folder."
    arguments = {"path": "the file's path, relative to the scratch folder"}

    def __init__(self, scratch, max_chars=8000):
        self.scratch, self.max_chars = scratch, max_chars

    def run(self, arguments):
        try:
            p = inside(self.scratch, arguments.get("path"))
            with open(p, encoding="utf-8", errors="replace") as f:
                text = f.read(self.max_chars + 1)
        except (OSError, ValueError) as e:
            return f"error: {e}"
        return text if len(text) <= self.max_chars else text[:self.max_chars] + "\n... (cut)"


class WriteFile(Tool):
    name = "write_file"
    description = "Write a text file in the scratch folder, replacing it if it exists."
    arguments = {"path": "the file's path, relative to the scratch folder", "content": "the text to write"}

    def __init__(self, scratch, max_bytes=1 << 20):
        self.scratch, self.max_bytes = scratch, max_bytes

    def run(self, arguments):
        content = arguments.get("content")
        if not isinstance(content, str):
            return "error: write_file needs \"content\" text"
        data = content.encode("utf-8")
        if len(data) > self.max_bytes:
            return f"error: {len(data)} bytes is more than the {self.max_bytes} allowed"
        try:
            p = inside(self.scratch, arguments.get("path"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            p = inside(self.scratch, p)                      # again, now that its folders exist
            with open(p, "wb") as f:
                f.write(data)
        except (OSError, ValueError) as e:
            return f"error: {e}"
        return f"wrote {len(data)} bytes to {os.path.relpath(p, os.path.realpath(self.scratch)).replace(os.sep, '/')}"


class ListFiles(Tool):
    name = "list_files"
    description = "List the files in the scratch folder (or in a folder inside it), with their sizes."
    arguments = {"path": "optional: a folder inside the scratch folder"}

    def __init__(self, scratch, max_entries=200):
        self.scratch, self.max_entries = scratch, max_entries

    def run(self, arguments):
        try:
            top = inside(self.scratch, arguments.get("path") or ".")
            root = os.path.realpath(self.scratch)
            rows = []
            for d, dirs, files in os.walk(top):
                dirs.sort()
                for f in sorted(files):
                    p = os.path.join(d, f)
                    rel = os.path.relpath(p, root).replace(os.sep, "/")     # the same on Windows
                    rows.append(f"{rel}  {os.path.getsize(p)} bytes")
                    if len(rows) >= self.max_entries:
                        return "\n".join(rows + ["... (more)"])
        except (OSError, ValueError) as e:
            return f"error: {e}"
        return "\n".join(rows) if rows else "(empty)"


def default_tools(scratch=None, library=None, k=3, timeout=20.0, allow_unsandboxed=False):
    """search (with a library), python, read_file, write_file and list_files (with a scratch folder)."""
    tools = []
    if library is not None:
        tools.append(SearchTool(library, k))
    if scratch is not None:
        os.makedirs(scratch, exist_ok=True)
        tools += [PythonTool(scratch, timeout, allow_unsandboxed=allow_unsandboxed), ReadFile(scratch),
                  WriteFile(scratch), ListFiles(scratch)]
    return tools


FOLLOW_THE_TASK = ("Retrieved entries can be wrong, off topic, or written in a different convention (units, signs, "
                   "indexing, normalization, boundary conditions). When an entry disagrees with what the task states, "
                   "follow the task, and say so in one line.")


def system_prompt(tools, base="You answer research and coding questions."):
    """The system message that tells the model its tools and how to call them."""
    text = base + " " + FOLLOW_THE_TASK
    if not tools:
        return text
    lines = [text, "", "To use a tool, end your turn with a tool call, one per turn: "
             '{"name": ..., "arguments": {...}}. Its result comes back in the next turn. Tools:']
    for t in tools:
        lines.append(f"- {t.name}: {t.description} Arguments: {json.dumps(t.arguments, ensure_ascii=False)}")
    lines.append("When you have the answer, write it without a tool call.")
    return "\n".join(lines)
