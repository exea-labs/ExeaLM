"""Run model-written Python in a sandboxed subprocess: a time limit, no network, writes only in one folder.

    from exealm.agent.sandbox import run_python
    r = run_python("print(2 + 2)", workdir="scratch", timeout=10)
    r["status"], r["stdout"]          # "ok", "4\\n"

The code runs as `python -I -B` (no environment variables, no user site-packages, no .pyc files) in its own process
group, which is killed when the time runs out, with the working directory `workdir` and an environment of a few fixed
variables. Around that, the operating system's own sandbox, the first available of:

    sandbox-exec   macOS (the Mac Studio, laptops): no network, writes only in workdir and the script's folder, the
                   user's home unreadable except the Python installation and workdir
    bwrap          Linux with bubblewrap: a new network namespace (no network), the file system read-only except
                   workdir and the script's folder, the home folder hidden, its own process numbers
    apptainer      Linux with Apptainer and EXEALM_SANDBOX_IMAGE set to an image with Python (Expanse, where user
                   namespaces may be off): --containall, no network, only workdir mounted
    unshare        Linux with unprivileged user namespaces: a new network namespace only (the file system is not
                   restricted: use it only in a throwaway container or VM)

If none is available, run_python raises SandboxUnavailable unless allow_unsandboxed=True. Inside every kind, the
script first replaces socket.socket with a class that refuses to open sockets: a second line of defence and a clear
error message, not a barrier on its own (code can reach the C module directly).

Limits on POSIX: CPU seconds (timeout + 1), file size written (max_file_mb), and on Linux address space (memory_mb);
macOS refuses address-space limits. Output is cut to max_output characters per stream.

This is the same subprocess-with-a-time-limit approach as experiments/synth/scicode.py's run_one, with the isolation
added. It is what exealm.agent's python tool and the RL rewards (exealm/train/grpo.py) run code with.
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

GUARD = r'''
import socket as _socket


class _NoNetwork(_socket.socket):
    def __init__(self, *args, **kwargs):
        raise OSError("network access is disabled in this sandbox")


def _no_network(*args, **kwargs):
    raise OSError("network access is disabled in this sandbox")


_socket.socket = _NoNetwork
_socket.create_connection = _no_network
_socket.socketpair = _no_network
del _socket, _NoNetwork, _no_network
import runpy as _runpy
import sys as _sys
_sys.argv = ["main.py"]
_runpy.run_path(SCRIPT, run_name="__main__")
'''


class SandboxUnavailable(RuntimeError):
    pass


def _works(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


_KIND = {}


def available(python=sys.executable):
    """The sandbox kind this machine supports (see the module docstring), or None. Checked once per Python."""
    if python in _KIND:
        return _KIND[python]
    kind = None
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        if _works(["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)", python, "-I", "-c", "0"]):
            kind = "sandbox-exec"
    elif sys.platform.startswith("linux"):
        if shutil.which("bwrap") and _works(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-net",
                                             "--die-with-parent", python, "-I", "-c", "0"]):
            kind = "bwrap"
        elif shutil.which("apptainer") and os.environ.get("EXEALM_SANDBOX_IMAGE"):
            kind = "apptainer"
        elif shutil.which("unshare") and _works(["unshare", "--user", "--map-root-user", "--net", python, "-I", "-c",
                                                 "0"]):
            kind = "unshare"
    _KIND[python] = kind
    return kind


def _links(path):
    """Every symbolic link met while resolving path, directories along the way included (a venv's python links to
    uv's or pyenv's, whose folder may itself be a link). Each must be readable for the interpreter to start."""
    out, todo, seen = set(), [os.path.abspath(path)], set()
    while todo:
        p = todo.pop()
        if p in seen or len(seen) > 64:
            continue
        seen.add(p)
        parts = p.split(os.sep)
        for i in range(2, len(parts) + 1):
            q = os.sep.join(parts[:i])
            if os.path.islink(q):
                out.add(q)
                target = os.path.normpath(os.path.join(os.path.dirname(q), os.readlink(q)))
                todo.append(os.path.join(target, *parts[i:]))
                break
    return out


def _seatbelt(workdir, scriptdir, python):
    """A sandbox-exec profile: no network, writes only in workdir and scriptdir, home unreadable but for Python and
    workdir. Later rules take precedence over earlier ones."""
    home = os.path.realpath(os.path.expanduser("~"))
    dirs = (sys.prefix, sys.base_prefix, os.path.dirname(os.path.dirname(os.path.realpath(python))), workdir, scriptdir)
    readable = {f(p) for p in dirs for f in (os.path.realpath, os.path.abspath)}
    links = set()
    for p in (python, sys.executable, sys.prefix, sys.base_prefix):
        links |= _links(p)
    q = lambda p: '"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return "\n".join([
        "(version 1)", "(allow default)", "(deny network*)",
        "(deny file-write*)",
        f"(allow file-write* (subpath {q(workdir)}) (subpath {q(scriptdir)}) (literal \"/dev/null\") "
        "(literal \"/dev/stdout\") (literal \"/dev/stderr\") (regex #\"^/dev/fd/\"))",
        f"(deny file-read* (subpath {q(home)}))",
        "(allow file-read* " + " ".join([f"(subpath {q(p)})" for p in sorted(readable)] +
                                        [f"(literal {q(p)})" for p in sorted(links)]) + ")",
    ])


def _command(kind, python, workdir, scriptdir, inner):
    """The argv that runs `python -I -B -c inner` inside the sandbox of this kind."""
    run = [python, "-I", "-B", "-c", inner]
    if kind == "sandbox-exec":
        return ["sandbox-exec", "-p", _seatbelt(workdir, scriptdir, python)] + run
    if kind == "bwrap":
        home = os.path.realpath(os.path.expanduser("~"))
        cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
        if not python.startswith(home + os.sep):                  # hide the home folder unless Python lives there
            cmd += ["--tmpfs", home]
        return cmd + ["--bind", workdir, workdir, "--bind", scriptdir, scriptdir, "--chdir", workdir, "--unshare-net",
                      "--unshare-pid", "--die-with-parent", "--new-session"] + run
    if kind == "apptainer":
        return ["apptainer", "exec", "--containall", "--no-home", "--net", "--network", "none", "--bind",
                f"{workdir},{scriptdir}", "--pwd", workdir, os.environ["EXEALM_SANDBOX_IMAGE"], "python3", "-I", "-B",
                "-c", inner]
    if kind == "unshare":
        return ["unshare", "--user", "--map-root-user", "--net"] + run
    return run


def _limits(cpu_secs, memory_mb, max_file_mb):
    def apply():
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_secs, cpu_secs))
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_mb << 20, max_file_mb << 20))
        if sys.platform.startswith("linux") and memory_mb:
            resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
    return apply


def _cut(text, n):
    return text if len(text) <= n else text[:n] + f"\n... ({len(text) - n} more characters cut)"


def run_python(code, workdir, timeout=10.0, memory_mb=2048, max_file_mb=64, max_output=20_000, python=None,
               kind="auto", allow_unsandboxed=False):
    """Run `code` as a script in workdir (created if missing). Returns a dict: status ("ok", "error" or "timeout"),
    returncode, stdout, stderr, secs, sandbox (the kind used, or "none")."""
    python = python or sys.executable
    os.makedirs(workdir, exist_ok=True)
    workdir = os.path.realpath(workdir)
    kind = available(python) if kind == "auto" else kind
    if kind is None and not allow_unsandboxed:
        raise SandboxUnavailable("no sandbox on this machine (sandbox-exec, bwrap, apptainer with "
                                 "EXEALM_SANDBOX_IMAGE, or unshare): refusing to run model-written code")
    with tempfile.TemporaryDirectory(prefix="exealm-run-") as scriptdir:
        scriptdir = os.path.realpath(scriptdir)
        script = os.path.join(scriptdir, "main.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(code)
        inner = f"SCRIPT = {script!r}\n" + GUARD
        cmd = _command(kind, python, workdir, scriptdir, inner)
        env = {"PATH": "/usr/bin:/bin", "HOME": workdir, "TMPDIR": workdir, "LANG": "C.UTF-8",
               "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1"}
        posix = os.name == "posix"
        if not posix:                                      # Windows (never sandboxed): Python needs these to start
            env.update({k: os.environ[k] for k in ("SYSTEMROOT", "PATH") if k in os.environ}, TEMP=workdir)
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=posix,
                             preexec_fn=_limits(int(timeout) + 1, memory_mb, max_file_mb) if posix else None)
        status = None
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
            try:
                os.killpg(p.pid, signal.SIGKILL) if posix else p.kill()
            except ProcessLookupError:
                pass
            out, err = p.communicate()
    if status is None:
        status = "ok" if p.returncode == 0 else "error"
    dec = lambda b: b.decode("utf-8", errors="replace")
    return dict(status=status, returncode=p.returncode, stdout=_cut(dec(out), max_output),
                stderr=_cut(dec(err), max_output), secs=round(time.time() - t0, 3), sandbox=kind or "none")
