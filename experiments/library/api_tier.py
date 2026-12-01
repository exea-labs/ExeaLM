"""The research-code tier: reference cards for the numpy, scipy and sympy functions research code calls, taken from
the libraries' own documentation, and the evidence each SciCode step gets from them.

Section 42's science tier, written by a model about methods, cost SciCode steps: an entry about a related method does
not tell the model what the step needs. This tier holds what a step's code is assembled from instead: the primary
functions, each card the function's full name, its signature, the summary, parameters and returns from its docstring
and its first example, at the versions SciCode's tests run (numpy 1.26.4, scipy 1.13.1, sympy 1.14). Nothing is
written by a model and nothing is about SciCode, so it cannot hold a step's answer.

A step's evidence is found by what it asks (its description and its function header), not by the problem's topic:

    deps    the cards for the names the problem imports from scipy or numpy (from scipy.linalg import expm), and
            nothing when it imports only modules: a step gets cards only for functions it was told it will use
    api     deps, then E5-large-v2's nearest cards to the step, within --chars characters
    draft   deps, then the cards for the numpy, scipy and sympy functions the model's own draft of the step calls
            (its code with no evidence, the none arm: draft and search), common ones such as np.array left out;
            nothing when the draft calls none

    python experiments/library/api_tier.py build --out $D/api_tier.jsonl            # numpy 1.26 / scipy 1.13 Python
    python experiments/library/api_tier.py decon --tier $D/api_tier.jsonl --scicode $D/scicode --out $D/api_clean.jsonl
    python experiments/library/api_tier.py evidence --tier $D/api_clean.jsonl --problems $D/scicode/problems_test.jsonl \\
        --out $D/scicode_test_evidence.jsonl
    python experiments/synth/scicode.py gen ... --evidence $D/scicode_test_evidence.jsonl --arms deps,api
"""
import argparse
import importlib
import inspect
import json
import os
import re
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "external"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

MODULES = ["numpy", "numpy.linalg", "numpy.fft", "numpy.random", "numpy.polynomial.polynomial",
           "numpy.polynomial.legendre", "numpy.polynomial.hermite", "numpy.polynomial.laguerre",
           "numpy.polynomial.chebyshev",
           "scipy.integrate", "scipy.linalg", "scipy.special", "scipy.optimize", "scipy.sparse", "scipy.sparse.linalg",
           "scipy.signal", "scipy.interpolate", "scipy.fft", "scipy.stats", "scipy.constants", "scipy.ndimage",
           "scipy.spatial", "scipy.spatial.distance", "scipy.spatial.transform", "scipy.cluster.hierarchy",
           "scipy.cluster.vq", "scipy.odr", "scipy.misc",
           "sympy", "math", "cmath", "itertools"]
SECTIONS = ("Parameters", "Returns", "Yields", "Raises", "Notes", "Examples", "See Also", "References", "Warnings",
            "Attributes", "Methods", "Other Parameters")
KEEP = ("Parameters", "Returns")


def sections(doc):
    """numpydoc sections of a docstring: {"summary": ..., "Parameters": ..., ...}."""
    lines = doc.split("\n")
    out, cur, buf = {}, "summary", []
    i = 0
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if ln.strip() in SECTIONS and set(nxt.strip()) <= {"-"} and nxt.strip():
            out[cur] = "\n".join(buf).strip()
            cur, buf = ln.strip(), []
            i += 2
            continue
        buf.append(ln)
        i += 1
    out[cur] = "\n".join(buf).strip()
    return out


def first_example(text, lines=12):
    """The first doctest block of an Examples section, up to `lines` lines."""
    out = []
    for ln in text.split("\n"):
        s = ln.strip()
        if s.startswith((">>>", "...")):
            out.append(s)
        elif out and not s:
            if len(out) >= 3:
                break
        elif out:
            out.append(s)
        if len(out) >= lines:
            break
    return "\n".join(out)


def trim(text, chars):
    return text if len(text) <= chars else text[:chars].rsplit("\n", 1)[0] + "\n..."


def card(name, obj, chars=1600):
    """A function's card: its full name and signature, the docstring's summary, parameters and returns, and its
    first example. None when it has no docstring."""
    doc = inspect.getdoc(obj) or ""
    if len(doc) < 40:
        return None
    sec = sections(doc)
    summ = sec.get("summary", "")
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = ""
        m = re.match(r"\s*\w+(\(.*?\))", summ)
        if m:
            sig = m.group(1)
    if sig and summ.startswith(name.split(".")[-1] + "("):
        summ = summ.split("\n", 1)[1].strip() if "\n" in summ else ""
    parts = [f"{name}{sig}", trim(summ, 500)]
    for k in KEEP:
        if sec.get(k):
            parts.append(f"{k}:\n" + trim(sec[k], 600))
    ex = first_example(sec.get("Examples", ""))
    if ex:
        parts.append("Example:\n" + ex)
    return trim("\n\n".join(p for p in parts if p), chars)


def cmd_build(a):
    import numpy
    import scipy
    warnings.filterwarnings("ignore")
    vers = dict(numpy=numpy.__version__, scipy=scipy.__version__)
    try:
        import sympy
        vers["sympy"] = sympy.__version__
    except ImportError:
        pass
    seen, cards = set(), []
    for mod in MODULES:
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        names = getattr(m, "__all__", None) or [n for n in dir(m) if not n.startswith("_")]
        for n in sorted(set(names)):
            if n.startswith("_"):
                continue
            try:
                obj = getattr(m, n)
            except Exception:
                continue
            if not (inspect.isfunction(obj) or inspect.isbuiltin(obj) or inspect.isclass(obj)
                    or type(obj).__name__ in ("ufunc", "_ArrayFunctionDispatcher", "fortran", "cython_function_or_method")
                    or callable(obj)):
                continue
            if inspect.ismodule(obj):
                continue
            key = id(obj)
            full = f"{mod}.{n}"
            if key in seen:
                continue
            seen.add(key)
            c = card(full, obj, a.chars)
            if c:
                cards.append(dict(name=full, module=mod, text=c))
    with open(a.out, "w", encoding="utf-8") as f:
        for c in cards:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    by = {}
    for c in cards:
        by[c["module"].split(".")[0]] = by.get(c["module"].split(".")[0], 0) + 1
    json.dump(dict(cards=len(cards), by_package=by, versions=vers, chars=a.chars),
              open(a.out + ".summary.json", "w"), indent=1)
    print(f"{len(cards)} cards {by} {vers} -> {a.out}")


def cmd_decon(a):
    """Drop cards sharing a 13-word window with any SciCode text (sci_tier.py's check)."""
    from sci_tier import scicode_texts, windows
    bad = set()
    for t in scicode_texts(a.scicode):
        bad |= windows(t, a.n)
    keep, drop = [], []
    for line in open(a.tier, encoding="utf-8"):
        c = json.loads(line)
        (drop if windows(c["text"], a.n) & bad else keep).append(c)
    with open(a.out, "w", encoding="utf-8") as f:
        for c in keep:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump(dict(kept=len(keep), dropped=[c["name"] for c in drop]), open(a.out + ".summary.json", "w"), indent=1)
    print(f"kept {len(keep)}, dropped {len(drop)}: {[c['name'] for c in drop][:20]}")


ALIAS = {"np": "numpy", "sp": "scipy", "la": "numpy.linalg", "si": "scipy.integrate"}


def imported_names(deps):
    """Full names of the functions a problem imports by name: `from scipy.linalg import expm, logm` gives
    scipy.linalg.expm and scipy.linalg.logm; `from scipy import integrate` gives nothing (a module)."""
    out = []
    for ln in deps.split("\n"):
        ln = ln.split("#")[0].strip()
        m = re.match(r"from\s+([\w.]+)\s+import\s+(.+)", ln)
        if not m or m.group(2).strip() == "*":
            continue
        mod = m.group(1)
        for part in m.group(2).split(","):
            n = part.strip().split(" as ")[0].strip()
            if n:
                out.append(f"{mod}.{n}")
    return out


COMMON = set("""array asarray zeros ones zeros_like ones_like empty empty_like full arange linspace sum prod sqrt exp log
sin cos tan abs absolute pi e mean max min maximum minimum dot shape reshape append concatenate stack vstack hstack
where round floor ceil sign real imag conj copy all any isclose allclose argmax argmin sort argsort cumsum diff
power square len range float int complex newaxis inf nan isnan isinf clip transpose matmul outer einsum
eye identity diag trace mod floor_divide meshgrid tile repeat ravel flatten squeeze expand_dims log10 log2
arctan arctan2 arcsin arccos sinh cosh tanh conjugate unique count_nonzero nonzero size ndim
random rand randn seed choice uniform normal integers default_rng""".split())


def aliases(deps):
    """{name used in code: full module or function name} from a problem's import lines."""
    out = dict(np="numpy", numpy="numpy", scipy="scipy")
    for ln in deps.split("\n"):
        ln = ln.split("#")[0].strip()
        m = re.match(r"import\s+([\w.]+)(?:\s+as\s+(\w+))?$", ln)
        if m:
            out[m.group(2) or m.group(1).split(".")[0]] = m.group(1) if m.group(2) else m.group(1).split(".")[0]
        m = re.match(r"from\s+([\w.]+)\s+import\s+(.+)", ln)
        if m and m.group(2).strip() != "*":
            for part in m.group(2).split(","):
                bits = part.strip().split(" as ")
                if bits[0].strip():
                    out[(bits[1] if len(bits) > 1 else bits[0]).strip()] = f"{m.group(1)}.{bits[0].strip()}"
    return out


def draft_calls(code, deps):
    """Full names of the library functions a draft calls, in order of first use: np.linalg.eigh( gives
    numpy.linalg.eigh; expm( after `from scipy.linalg import expm` gives scipy.linalg.expm."""
    al = aliases(deps)
    out = []
    for m in re.finditer(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(", code):
        parts = m.group(1).split(".")
        if parts[0] not in al:
            continue
        full = ".".join([al[parts[0]]] + parts[1:])
        if not full.startswith(("numpy", "scipy", "sympy")) or full.split(".")[-1] in COMMON:
            continue
        if full not in out:
            out.append(full)
    return out


def find_card(name, by_name):
    """A card by full name; numpy re-exports (numpy.linalg.norm also as numpy.norm) and scipy's top-level names are
    looked up by their last part within the same package."""
    if name in by_name:
        return by_name[name]
    last, pkg = name.split(".")[-1], name.split(".")[0]
    for n, c in by_name.items():
        if n.startswith(pkg + ".") and n.endswith("." + last) and len(n.split(".")) <= len(name.split(".")) + 1:
            return c
    return None


def step_query(problem, step):
    return (step["step_description_prompt"].strip() + "\n" + step["function_header"].strip())


def cmd_evidence(a):
    import torch
    from dense import Dense
    from exealm.train.pretrain import pick_device
    sys.path.insert(0, os.path.join(HERE, "..", "synth"))
    from scicode import SPECIAL
    tier = [json.loads(line) for line in open(a.tier, encoding="utf-8")]
    by_name = {c["name"]: c for c in tier}
    problems = [json.loads(line) for line in open(a.problems, encoding="utf-8")]
    steps = [(p, s) for p in problems for s in p["sub_steps"] if s["step_number"] not in SPECIAL]
    dev = pick_device(a.device)
    e5 = Dense(a.dense, dev)
    P = e5.embed([c["text"] for c in tier], bs=64)
    Q = e5.embed([step_query(p, s) for p, s in steps], query=True, bs=64)
    sims = Q @ P.T
    top = torch.topk(sims, a.top, dim=1)
    n_deps = n_draft = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for (p, s), idx, val in zip(steps, top.indices.tolist(), top.values.tolist()):
            deps = []
            for n in imported_names(p["required_dependencies"]):
                c = by_name.get(n)
                if c is None:                                   # numpy.fft.fft2 is listed under numpy.fft
                    c = next((x for x in tier if x["name"].endswith("." + n.split(".")[-1])
                              and x["name"].startswith(n.split(".")[0])), None)
                if c is not None and c not in deps:
                    deps.append(c)
            n_deps += bool(deps)
            arms = {}
            arms["deps"] = pack([c["text"] for c in deps], a.chars)
            near = [tier[i] for i in idx if tier[i] not in deps]
            arms["api"] = pack([c["text"] for c in deps + near], a.chars, k=a.k)
            called = []
            if a.drafts:
                fn = os.path.join(a.drafts, f"{s['step_number']}.py")
                code = open(fn, encoding="utf-8").read() if os.path.exists(fn) else ""
                called = [c for c in (find_card(n, by_name) for n in draft_calls(code, p["required_dependencies"]))
                          if c is not None]
                called = [c for i, c in enumerate(called) if c not in deps and c not in called[:i]]
                arms["draft"] = pack([c["text"] for c in deps + called], a.chars, k=a.k)
                n_draft += bool(arms["draft"])
            f.write(json.dumps(dict(id=s["step_number"], arms=arms, near=[c["name"] for c in near[:a.k]],
                                    sims=[round(v, 4) for v in val[:a.k]], deps=[c["name"] for c in deps],
                                    called=[c["name"] for c in called]), ensure_ascii=False) + "\n")
    print(f"{len(steps)} steps, {n_deps} with cards for imported names, {n_draft} with cards from the draft "
          f"-> {a.out}")


def pack(texts, chars, k=None):
    out, n = [], 0
    for t in texts[:k] if k else texts:
        if n + len(t) > chars and out:
            break
        out.append(t)
        n += len(t) + 2
    return "\n\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--chars", type=int, default=1600)
    b.add_argument("--out", required=True)
    d = sub.add_parser("decon")
    d.add_argument("--tier", required=True)
    d.add_argument("--scicode", required=True)
    d.add_argument("--n", type=int, default=13)
    d.add_argument("--out", required=True)
    e = sub.add_parser("evidence")
    e.add_argument("--tier", required=True)
    e.add_argument("--problems", required=True)
    e.add_argument("--dense", default="intfloat/e5-large-v2")
    e.add_argument("--device", default="auto")
    e.add_argument("--drafts", default=None, help="a folder of the none arm's code, <step>.py (scicode.py gen)")
    e.add_argument("--top", type=int, default=20)
    e.add_argument("--k", type=int, default=4)
    e.add_argument("--chars", type=int, default=4000)
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(build=cmd_build, decon=cmd_decon, evidence=cmd_evidence)[a.cmd](a)


if __name__ == "__main__":
    main()
