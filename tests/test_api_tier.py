"""experiments/library/api_tier.py: cards from numpy-style docstrings, the names a problem imports, the library
functions a draft calls, and the card lookup that follows numpy's re-exports."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "library"))
import api_tier as A  # noqa: E402


def solve(f, t_span, y0, method="RK45"):
    """Solve an initial value problem for a system of ODEs.

    Integrates dy/dt = f(t, y) from t_span[0] to t_span[1].

    Parameters
    ----------
    f : callable
        Right-hand side, f(t, y).
    t_span : 2-tuple
        Interval of integration.

    Returns
    -------
    sol : Bunch
        The solution.

    Notes
    -----
    Long notes that the card leaves out.

    Examples
    --------
    >>> sol = solve(lambda t, y: -y, (0, 1), [1.0])
    >>> sol.y[0, -1]
    0.367

    >>> second example left out
    """


def test_card_keeps_signature_summary_parameters_returns_and_first_example():
    c = A.card("scipy.integrate.solve", solve)
    assert c.startswith("scipy.integrate.solve(f, t_span, y0, method='RK45')")
    assert "Solve an initial value problem" in c and "Parameters:\nf : callable" in c and "Returns:\nsol : Bunch" in c
    assert "Example:\n>>> sol = solve" in c and "Long notes" not in c and "second example" not in c
    assert A.card("x", lambda: None) is None                          # no docstring, no card


def test_imported_names_and_aliases():
    deps = ("import numpy as np\nfrom scipy.linalg import expm, logm as lg  # matrix functions\n"
            "from scipy import integrate\nfrom math import *\nimport scipy.integrate as si")
    assert A.imported_names(deps) == ["scipy.linalg.expm", "scipy.linalg.logm", "scipy.integrate"]
    al = A.aliases(deps)
    assert al["np"] == "numpy" and al["lg"] == "scipy.linalg.logm" and al["si"] == "scipy.integrate"


def test_draft_calls_resolve_aliases_and_skip_common_functions():
    deps = "import numpy as np\nfrom scipy.linalg import expm\nimport scipy.integrate as si"
    code = ("x = np.linalg.eigh(H)\ny = expm(A) + np.array([1])\nz = si.solve_ivp(f, (0, 1), y0)\n"
            "w = np.zeros(3); q = np.fft.fft2(a); r = np.linalg.eigh(B)\nlocal.call(x)")
    assert A.draft_calls(code, deps) == ["numpy.linalg.eigh", "scipy.linalg.expm", "scipy.integrate.solve_ivp",
                                         "numpy.fft.fft2"]


def test_find_card_follows_reexports_and_pack_keeps_the_budget():
    by = {"numpy.linalg.norm": dict(name="numpy.linalg.norm", text="a" * 10)}
    assert A.find_card("numpy.linalg.norm", by)["name"] == "numpy.linalg.norm"
    assert A.find_card("numpy.norm", by)["name"] == "numpy.linalg.norm"
    assert A.find_card("scipy.norm", by) is None
    assert A.pack(["a" * 10, "b" * 10, "c" * 10], 25) == "a" * 10 + "\n\n" + "b" * 10
    assert A.pack(["a" * 30], 25) == "a" * 30                          # one card always fits
    assert A.pack(["a", "b", "c"], 100, k=2) == "a\n\nb"
