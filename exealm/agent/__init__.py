"""An agent harness for ExeaLM: a tool-calling loop over the chat format (exealm/chat_format.py).

    sandbox.py    run model-written Python with a time limit, no network, writes in one folder
    library.py    the library search, as text BM25 (TextLibrary) or the study's token index (TokenLibrary)
    tools.py      search, python, read_file, write_file, list_files; the system prompt that lists them
    backends.py   ModelBackend (a checkpoint, read as a stream across turns) and ScriptedBackend (a stand-in)
    loop.py       Agent: the loop, and the JSON-lines transcript

    python -m exealm.agent --ckpt hf:<run> --library entries.jsonl --scratch runs/agent/scratch \\
        --transcript runs/agent/t.jsonl --task "..."

docs/chat_and_agents.md says what it does and what it does not do yet.
"""
from .backends import ModelBackend, ScriptedBackend, search_then_answer
from .library import TextLibrary, TokenLibrary, open_library
from .loop import Agent, Transcript
from .sandbox import SandboxUnavailable, run_python
from .tools import (ListFiles, PythonTool, ReadFile, SearchTool, Tool, WriteFile, default_tools, system_prompt)

__all__ = ["Agent", "ListFiles", "ModelBackend", "PythonTool", "ReadFile", "SandboxUnavailable", "ScriptedBackend",
           "SearchTool", "TextLibrary", "TokenLibrary", "Tool", "Transcript", "WriteFile", "default_tools",
           "open_library", "run_python", "search_then_answer", "system_prompt"]
