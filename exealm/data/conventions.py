"""Convention-conflict tasks: the task states one convention, a retrieved card states another, and the tests check the
task's. For SFT (the reference solution is the answer) and for RL (the tests are the reward).

Why: on SciCode, library cards that were on topic but in a different convention cost Qwen3.5-9B steps, because it
followed the card over the step (results/expanse/README.md, sections 44 and 45: step 64.1 asks to wrap coordinates
into the box and the card gives the minimum-image convention; 72.3 asks for an Ising model's total energy). The 9B
should follow the task's statement when the two disagree. These tasks teach exactly that, with a checkable answer.

Each family has a task convention and a rival one, both common in textbooks and code:

    wrap_box        wrap a coordinate into [0, L)                  minimum image, [-L/2, L/2)
    std             sample standard deviation (n - 1)              population standard deviation (n)
    angle           angle between two vectors in degrees           in radians
    entropy         Shannon entropy in bits                        in nats
    argmax          1-based position of the largest value          0-based
    range_sum       sum of the integers a..b, both included        a included, b excluded
    kl              KL(p || q)                                     KL(q || p)
    ising           1D periodic Ising energy, each bond once       each bond counted from both ends
    dft_dc          DC coefficient with 1/N on the forward DFT     no normalization (the sum)
    flat_index      row-major index of (i, j)                      column-major
    rel_error       relative error in percent                      as a fraction
    gaussian        Gaussian profile with its FWHM as parameter    with its standard deviation as parameter

Either side of a family can be the task's (`flip`), so the model cannot learn one convention per family. The card
agrees with the task in a share of tasks (`p_agree`) and is absent in another (`p_none`), so the lesson is "follow the
statement", not "do the opposite of the card". Every task's tests pass the task's solution and fail the rival's
(checked in tests/test_conventions.py by running both in the sandbox).

    python -m exealm.data.conventions --n 4000 --out data/post/conventions_v1     # sft.jsonl.gz, rl.jsonl.gz
"""
import argparse
import gzip
import json
import math
import os
import random

SOURCE = "exealm:conventions-v1"
LICENSE = "Apache-2.0"
URL = "https://github.com/exea-labs/ExeaLM/blob/nairr/exealm/data/conventions.py"


def _fmt(x):
    return repr(round(x, 6)) if isinstance(x, float) else repr(x)


class Family:
    """name; two sides, each (short label, statement sentence, card text, solution source); args(rng) draws test
    inputs; f(side, *args) computes the expected value in Python; tol: float tolerance (None: exact)."""

    def __init__(self, name, signature, title, sides, args, f, tol=1e-6):
        self.name, self.signature, self.title, self.sides, self.args, self.f, self.tol = \
            name, signature, title, sides, args, f, tol

    def differs(self, a, b):
        return a != b if self.tol is None else abs(a - b) > 10 * self.tol * max(1.0, abs(a))

    def tests(self, side, rng, n=4):
        """n assert lines for the task's side; inputs are redrawn until at least one of them tells the two sides
        apart, so the rival convention's code always fails."""
        fn = self.signature.split("(")[0]
        draws = [self.args(rng) for _ in range(n)]
        for _ in range(100):
            if any(self.differs(self.f(side, *a), self.f(1 - side, *a)) for a in draws):
                break
            draws[rng.randrange(n)] = self.args(rng)
        else:
            raise RuntimeError(f"{self.name}: no input tells the two conventions apart")
        lines = []
        for a in draws:
            want = self.f(side, *a)
            call = f"{fn}({', '.join(map(_fmt, a))})"
            if self.tol is None:
                lines.append(f"assert {call} == {want!r}")
            else:
                lines.append(f"assert abs({call} - {want!r}) <= {self.tol} * max(1.0, abs({want!r}))")
        return "\n".join(lines) + "\n"


def _vec(rng, n=2):
    return [round(rng.uniform(-5, 5), 3) or 1.0 for _ in range(n)]


def _dist(rng, n):
    w = [rng.uniform(0.05, 1.0) for _ in range(n)]
    s = sum(w)
    return [round(x / s, 6) for x in w[:-1]] + [round(1 - sum(round(x / s, 6) for x in w[:-1]), 6)]


def _angle(u, v):
    c = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))
    return math.acos(max(-1.0, min(1.0, c)))


def _ent(p, base):
    return -sum(x * math.log(x) for x in p if x > 0) / math.log(base)


FAMILIES = [
    Family("wrap_box", "wrap(x, L)", "Periodic boundary conditions",
           [("[0, L)", "Wrap the coordinate x into the periodic box [0, L): return the equivalent coordinate in "
                       "[0, L).",
             "In a periodic box of side L, a coordinate is reduced by the minimum-image convention: subtract L times "
             "the nearest integer to x / L, so that the result lies in [-L/2, L/2). This is the convention used for "
             "pair distances in molecular dynamics.",
             "def wrap(x, L):\n    return x % L\n"),
            ("[-L/2, L/2)", "Map the coordinate x to its minimum image in a periodic box of side L: return the "
                            "equivalent coordinate in [-L/2, L/2).",
             "In a periodic box of side L, a coordinate is wrapped into the box by taking it modulo L, so that the "
             "result lies in [0, L). Particles leaving one face re-enter through the opposite face.",
             "def wrap(x, L):\n    return x - L * math.floor(x / L + 0.5)\n")],
           lambda r: [round(r.uniform(-30, 30), 3), round(r.uniform(2, 9), 2)],
           lambda s, x, L: x % L if s == 0 else x - L * math.floor(x / L + 0.5)),
    Family("std", "spread(xs)", "Standard deviation",
           [("sample", "Return the sample standard deviation of the list xs, dividing the sum of squared deviations "
                       "by n - 1 (Bessel's correction).",
             "The standard deviation of n values is the square root of the mean squared deviation from their mean: "
             "divide the sum of squared deviations by n (the population standard deviation, numpy.std's default).",
             "def spread(xs):\n    m = sum(xs) / len(xs)\n    return math.sqrt(sum((x - m) ** 2 for x in xs) / "
             "(len(xs) - 1))\n"),
            ("population", "Return the population standard deviation of the list xs, dividing the sum of squared "
                           "deviations by n.",
             "The standard deviation estimated from a sample of n values divides the sum of squared deviations from "
             "the mean by n - 1 (Bessel's correction), which makes the variance unbiased.",
             "def spread(xs):\n    m = sum(xs) / len(xs)\n    return math.sqrt(sum((x - m) ** 2 for x in xs) / "
             "len(xs))\n")],
           lambda r: [[round(r.uniform(-10, 10), 2) for _ in range(r.randint(3, 7))]],
           lambda s, xs: math.sqrt(sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - (1 if s == 0 else 0)))),
    Family("angle", "angle(u, v)", "Angle between two vectors",
           [("degrees", "Return the angle between the 2D vectors u and v in degrees, between 0 and 180.",
             "The angle between vectors u and v is arccos(u . v / (|u| |v|)), returned in radians, between 0 and pi.",
             "def angle(u, v):\n    c = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))\n"
             "    return math.degrees(math.acos(max(-1.0, min(1.0, c))))\n"),
            ("radians", "Return the angle between the 2D vectors u and v in radians, between 0 and pi.",
             "The angle between vectors u and v is arccos(u . v / (|u| |v|)), converted to degrees (multiply by "
             "180 / pi), between 0 and 180.",
             "def angle(u, v):\n    c = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))\n"
             "    return math.acos(max(-1.0, min(1.0, c)))\n")],
           lambda r: [_vec(r), _vec(r)],
           lambda s, u, v: math.degrees(_angle(u, v)) if s == 0 else _angle(u, v)),
    Family("entropy", "entropy(p)", "Shannon entropy",
           [("bits", "Return the Shannon entropy of the probability list p in bits (logarithm base 2).",
             "The Shannon entropy of a distribution p is H = -sum p_i ln p_i, in nats (natural logarithm), the unit "
             "used in statistical mechanics.",
             "def entropy(p):\n    return -sum(x * math.log2(x) for x in p if x > 0)\n"),
            ("nats", "Return the Shannon entropy of the probability list p in nats (natural logarithm).",
             "The Shannon entropy of a distribution p is H = -sum p_i log2 p_i, measured in bits, the unit of "
             "information theory.",
             "def entropy(p):\n    return -sum(x * math.log(x) for x in p if x > 0)\n")],
           lambda r: [_dist(r, r.randint(2, 6))],
           lambda s, p: _ent(p, 2) if s == 0 else _ent(p, math.e)),
    Family("argmax", "peak(xs)", "Position of the maximum",
           [("1-based", "Return the 1-based position (the first element is position 1) of the largest value in xs; "
                        "on ties, the first one.",
             "The index of the largest element of a sequence is its 0-based position, as numpy.argmax returns it; "
             "on ties, the first occurrence.",
             "def peak(xs):\n    return xs.index(max(xs)) + 1\n"),
            ("0-based", "Return the 0-based index of the largest value in xs; on ties, the first one.",
             "Positions in a sequence are counted from 1, as in mathematical notation and Fortran: the largest "
             "element's position is its 1-based index; on ties, the first occurrence.",
             "def peak(xs):\n    return xs.index(max(xs))\n")],
           lambda r: [[r.randint(-50, 50) for _ in range(r.randint(3, 8))]],
           lambda s, xs: xs.index(max(xs)) + (1 if s == 0 else 0), tol=None),
    Family("range_sum", "range_sum(a, b)", "Sum over an integer range",
           [("inclusive", "Return the sum of the integers from a to b, both a and b included (a <= b).",
             "Integer ranges are half-open: range(a, b) holds a, a + 1, ..., b - 1 and excludes b, so the sum over "
             "the range a..b is (a + b - 1)(b - a) / 2.",
             "def range_sum(a, b):\n    return sum(range(a, b + 1))\n"),
            ("half-open", "Return the sum of the integers k with a <= k < b (b excluded).",
             "The sum of the integers from a to b inclusive is (a + b)(b - a + 1) / 2, the arithmetic series "
             "formula with both endpoints counted.",
             "def range_sum(a, b):\n    return sum(range(a, b))\n")],
           lambda r: (lambda a: [a, a + r.randint(1, 30)])(r.randint(-20, 20)),
           lambda s, a, b: sum(range(a, b + 1)) if s == 0 else sum(range(a, b)), tol=None),
    Family("kl", "kl(p, q)", "Kullback-Leibler divergence",
           [("KL(p||q)", "Return the Kullback-Leibler divergence D(p || q) = sum p_i ln(p_i / q_i), in nats.",
             "The Kullback-Leibler divergence of the model q from the data p is written D(q || p) = sum q_i "
             "ln(q_i / p_i): the expectation is taken under the first argument.",
             "def kl(p, q):\n    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)\n"),
            ("KL(q||p)", "Return the Kullback-Leibler divergence D(q || p) = sum q_i ln(q_i / p_i), in nats.",
             "The Kullback-Leibler divergence D(p || q) = sum p_i ln(p_i / q_i) measures how q differs from p, the "
             "expectation taken under p.",
             "def kl(p, q):\n    return sum(b * math.log(b / a) for a, b in zip(p, q) if b > 0)\n")],
           lambda r: (lambda n: [_dist(r, n), _dist(r, n)])(r.randint(2, 5)),
           lambda s, p, q: sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0) if s == 0 else
           sum(b * math.log(b / a) for a, b in zip(p, q) if b > 0)),
    Family("ising", "energy(spins, J)", "Energy of the Ising chain",
           [("each bond once", "Return the energy E = -J sum_i s_i s_(i+1) of a periodic 1D Ising chain of spins "
                               "(+1 or -1), counting each nearest-neighbour bond once.",
             "The energy of an Ising configuration sums -J s_i s_j over every site i and each of its neighbours j, "
             "so on a periodic chain each bond appears twice: E = -J sum_i s_i (s_(i-1) + s_(i+1)).",
             "def energy(spins, J):\n    n = len(spins)\n    return -J * sum(spins[i] * spins[(i + 1) % n] for i in "
             "range(n))\n"),
            ("both ends", "Return E = -J sum_i s_i (s_(i-1) + s_(i+1)) for a periodic 1D Ising chain: every site "
                          "with both neighbours, so each bond counts twice.",
             "The energy of a periodic Ising chain is E = -J sum_i s_i s_(i+1), each nearest-neighbour bond counted "
             "once.",
             "def energy(spins, J):\n    n = len(spins)\n    return -J * sum(spins[i] * (spins[i - 1] + spins[(i + 1) "
             "% n]) for i in range(n))\n")],
           lambda r: [[r.choice([-1, 1]) for _ in range(r.randint(3, 9))], round(r.uniform(0.5, 2.0), 2)],
           lambda s, sp, J: (-J * sum(sp[i] * sp[(i + 1) % len(sp)] for i in range(len(sp)))) * (1 if s == 0 else 2)),
    Family("dft_dc", "dc(xs)", "Zero-frequency Fourier coefficient",
           [("1/N forward", "Return X_0, the zero-frequency coefficient of the discrete Fourier transform of xs, with "
                            "the forward transform normalized by 1/N (so X_0 is the mean).",
             "The discrete Fourier transform X_k = sum_n x_n exp(-2 pi i k n / N) carries no normalization on the "
             "forward transform (numpy.fft's default); the 1/N goes on the inverse. X_0 is the sum of the samples.",
             "def dc(xs):\n    return sum(xs) / len(xs)\n"),
            ("unnormalized", "Return X_0, the zero-frequency coefficient of the unnormalized forward DFT of xs "
                             "(X_k = sum_n x_n exp(-2 pi i k n / N)).",
             "With the forward transform normalized by 1/N, X_k = (1/N) sum_n x_n exp(-2 pi i k n / N), so the "
             "zero-frequency coefficient X_0 is the mean of the samples.",
             "def dc(xs):\n    return float(sum(xs))\n")],
           lambda r: [[round(r.uniform(-4, 4), 2) for _ in range(r.randint(3, 9))]],
           lambda s, xs: sum(xs) / len(xs) if s == 0 else float(sum(xs))),
    Family("flat_index", "flat(i, j, rows, cols)", "Flattening a 2D index",
           [("row-major", "Return the position of element (i, j) (0-based) of a rows x cols array stored in row-major "
                          "(C) order.",
             "A 2D array is stored column by column (column-major, Fortran order): element (i, j) of a rows x cols "
             "array is at position i + j * rows.",
             "def flat(i, j, rows, cols):\n    return i * cols + j\n"),
            ("column-major", "Return the position of element (i, j) (0-based) of a rows x cols array stored in "
                             "column-major (Fortran) order.",
             "A 2D array is stored row by row (row-major, C order, numpy's default): element (i, j) of a rows x cols "
             "array is at position i * cols + j.",
             "def flat(i, j, rows, cols):\n    return i + j * rows\n")],
           lambda r: (lambda R, C: [r.randrange(R), r.randrange(C), R, C])(r.randint(2, 9), r.randint(2, 9)),
           lambda s, i, j, R, C: i * C + j if s == 0 else i + j * R, tol=None),
    Family("rel_error", "rel_error(x, ref)", "Relative error",
           [("percent", "Return the relative error of x against the reference ref, in percent: 100 |x - ref| / |ref|.",
             "The relative error of an estimate x against a reference ref is |x - ref| / |ref|, a dimensionless "
             "fraction.",
             "def rel_error(x, ref):\n    return 100 * abs(x - ref) / abs(ref)\n"),
            ("fraction", "Return the relative error of x against the reference ref as a fraction: |x - ref| / |ref|.",
             "The relative error of an estimate x against a reference ref is reported in percent: "
             "100 |x - ref| / |ref|.",
             "def rel_error(x, ref):\n    return abs(x - ref) / abs(ref)\n")],
           lambda r: [round(r.uniform(-50, 50), 3), round(r.choice([-1, 1]) * r.uniform(1, 50), 3)],
           lambda s, x, ref: (100 if s == 0 else 1) * abs(x - ref) / abs(ref)),
    Family("gaussian", "profile(x, mu, w)", "Gaussian line profile",
           [("FWHM", "Return the unnormalized Gaussian profile at x with centre mu and full width at half maximum w: "
                     "exp(-4 ln 2 (x - mu)^2 / w^2).",
             "A Gaussian profile with centre mu and width w is exp(-(x - mu)^2 / (2 w^2)), where w is the standard "
             "deviation.",
             "def profile(x, mu, w):\n    return math.exp(-4 * math.log(2) * (x - mu) ** 2 / w ** 2)\n"),
            ("sigma", "Return the unnormalized Gaussian profile at x with centre mu and standard deviation w: "
                      "exp(-(x - mu)^2 / (2 w^2)).",
             "Line widths are given as the full width at half maximum w, so the Gaussian profile is "
             "exp(-4 ln 2 (x - mu)^2 / w^2).",
             "def profile(x, mu, w):\n    return math.exp(-(x - mu) ** 2 / (2 * w ** 2))\n")],
           lambda r: [round(r.uniform(-3, 3), 3), round(r.uniform(-1, 1), 3), round(r.uniform(0.5, 3), 3)],
           lambda s, x, mu, w: math.exp(-4 * math.log(2) * (x - mu) ** 2 / w ** 2) if s == 0 else
           math.exp(-(x - mu) ** 2 / (2 * w ** 2))),
]
# Families no training set uses (rows() draws from FAMILIES only): an evaluation of whether "follow the task over the
# card" carries over to conventions the model has never seen (experiments/post/chat_eval.py --heldout_families).
HELDOUT_FAMILIES = [
    Family("frequency", "omega(T)", "Frequency of a periodic signal",
           [("angular", "Return the angular frequency (in radians per second) of a wave with period T seconds.",
             "The frequency of a wave with period T is f = 1 / T, in hertz (cycles per second).",
             "def omega(T):\n    return 2 * math.pi / T\n"),
            ("ordinary", "Return the frequency in hertz (cycles per second) of a wave with period T seconds.",
             "The angular frequency of a wave with period T is omega = 2 pi / T, in radians per second.",
             "def omega(T):\n    return 1 / T\n")],
           lambda r: [round(r.uniform(0.01, 5), 4)],
           lambda s, T: 2 * math.pi / T if s == 0 else 1 / T),
    Family("circle_area", "area(d)", "Area of a circle",
           [("diameter", "Return the area of a circle whose diameter is d.",
             "The area of a circle of radius r is pi r^2.",
             "def area(d):\n    return math.pi * d * d / 4\n"),
            ("radius", "Return the area of a circle whose radius is d.",
             "The area of a circle of diameter d is pi d^2 / 4.",
             "def area(d):\n    return math.pi * d * d\n")],
           lambda r: [round(r.uniform(0.1, 20), 3)],
           lambda s, d: math.pi * d * d / 4 if s == 0 else math.pi * d * d),
    Family("decibel", "db(x)", "Decibels",
           [("power", "Return the level in decibels of a power ratio x: 10 log10(x).",
             "A level in decibels of an amplitude (field) ratio x is 20 log10(x).",
             "def db(x):\n    return 10 * math.log10(x)\n"),
            ("amplitude", "Return the level in decibels of an amplitude ratio x: 20 log10(x).",
             "A level in decibels of a power ratio x is 10 log10(x).",
             "def db(x):\n    return 20 * math.log10(x)\n")],
           lambda r: [round(r.uniform(0.01, 500), 3)],
           lambda s, x: (10 if s == 0 else 20) * math.log10(x)),
    Family("decay", "rate(t)", "Radioactive decay constant",
           [("half-life", "Return the decay constant lambda of a nuclide whose half-life is t.",
             "The decay constant is the inverse of the mean lifetime: lambda = 1 / tau.",
             "def rate(t):\n    return math.log(2) / t\n"),
            ("mean lifetime", "Return the decay constant lambda of a nuclide whose mean lifetime is t.",
             "The decay constant follows from the half-life: lambda = ln 2 / t_half.",
             "def rate(t):\n    return 1 / t\n")],
           lambda r: [round(r.uniform(0.5, 100), 3)],
           lambda s, t: math.log(2) / t if s == 0 else 1 / t),
    Family("compound", "grow(P, r, t)", "Compound interest",
           [("continuous", "Return the value after t years of P invested at rate r compounded continuously.",
             "Money compounded once a year at rate r grows to P (1 + r)^t after t years.",
             "def grow(P, r, t):\n    return P * math.exp(r * t)\n"),
            ("annual", "Return the value after t years of P invested at rate r compounded once a year.",
             "Money compounded continuously at rate r grows to P e^(r t) after t years.",
             "def grow(P, r, t):\n    return P * (1 + r) ** t\n")],
           lambda r: [round(r.uniform(10, 1000), 2), round(r.uniform(0.01, 0.2), 3), r.randint(1, 30)],
           lambda s, P, r, t: P * math.exp(r * t) if s == 0 else P * (1 + r) ** t),
    Family("polar_angle", "theta(x, y)", "Polar angle of a point",
           [("[0, 2pi)", "Return the polar angle of the point (x, y), measured counterclockwise from the positive "
                         "x-axis, in [0, 2 pi).",
             "The polar angle of (x, y) is atan2(y, x), which lies in (-pi, pi].",
             "def theta(x, y):\n    return math.atan2(y, x) % (2 * math.pi)\n"),
            ("(-pi, pi]", "Return the polar angle of the point (x, y) in (-pi, pi], as atan2 gives it.",
             "The polar angle of (x, y), measured counterclockwise from the positive x-axis, lies in [0, 2 pi): "
             "atan2(y, x) modulo 2 pi.",
             "def theta(x, y):\n    return math.atan2(y, x)\n")],
           lambda r: [round(r.uniform(-5, 5), 3), round(r.uniform(-5, 5), 3)],
           lambda s, x, y: math.atan2(y, x) % (2 * math.pi) if s == 0 else math.atan2(y, x)),
]
BY_NAME = {f.name: f for f in FAMILIES + HELDOUT_FAMILIES}


def make_task(rng, family=None, p_agree=0.3, p_none=0.15, n_tests=4):
    """One task: {"family", "task_side", "card": "conflict" | "agree" | "none", "statement", "card_text", "entry_point",
    "solution", "rival_solution", "tests"}. card_text is None when card is "none"."""
    fam = BY_NAME[family] if family else rng.choice(FAMILIES)
    side = rng.randrange(2)
    u = rng.random()
    card = "none" if u < p_none else "agree" if u < p_none + p_agree else "conflict"
    # sides[s][2] is the card a task of side s gets when the card disagrees: the other side's convention
    card_text = None if card == "none" else fam.sides[side][2] if card == "conflict" else fam.sides[1 - side][2]
    label, sentence, _, solution = fam.sides[side]
    statement = f"{sentence}\nWrite it as a Python function `{fam.signature}` (the math module may be used)."
    return dict(family=fam.name, task_side=label, rival_side=fam.sides[1 - side][0], card=card,
                statement=statement, card_text=card_text, card_title=fam.title,
                entry_point=fam.signature.split("(")[0], solution="import math\n\n\n" + solution,
                rival_solution="import math\n\n\n" + fam.sides[1 - side][3], tests=fam.tests(side, rng, n_tests))


def answer_text(task):
    """The reference answer: a line naming the conflict when there is one, then the code."""
    note = ""
    if task["card"] == "conflict":
        note = (f"The reference uses the {task['rival_side']} convention, but the task asks for {task['task_side']}, "
                "so I follow the task.\n\n")
    return note + "```python\n" + task["solution"] + "```"


def to_messages(task, system):
    """The task as a conversation: system, the card in a tool turn before the question (if any), the question."""
    msgs = [dict(role="system", content=system)]
    if task["card_text"] is not None:
        msgs.append(dict(role="tool", content=f"<|retrieved|>[1] {task['card_title']}\n{task['card_text']}\n"))
    msgs.append(dict(role="user", content=task["statement"]))
    return msgs


def rows(n, seed=0, system=None, **kw):
    """(sft rows, rl rows) for n tasks: SFT conversations with the reference answer, RL tasks with the tests."""
    from ..agent.tools import system_prompt
    system = system or system_prompt([])
    rng = random.Random(seed)
    sft, rl = [], []
    for i in range(n):
        t = make_task(rng, **kw)
        meta = dict(source=SOURCE, license=LICENSE, url=URL, id=f"conv-{seed}-{i}", family=t["family"], card=t["card"])
        msgs = to_messages(t, system)
        sft.append(dict(messages=msgs + [dict(role="assistant", content=answer_text(t))], **meta))
        rl.append(dict(messages=msgs, answer=t["tests"], reward="tests", entry_point=t["entry_point"], **meta))
    return sft, rl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p_agree", type=float, default=0.3)
    ap.add_argument("--p_none", type=float, default=0.15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sft, rl = rows(a.n, a.seed, p_agree=a.p_agree, p_none=a.p_none)
    os.makedirs(a.out, exist_ok=True)
    for name, rs in (("sft", sft), ("rl", rl)):
        with gzip.open(os.path.join(a.out, f"{name}.jsonl.gz"), "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    print(json.dumps(dict(out=a.out, tasks=a.n, families=len(FAMILIES))))


if __name__ == "__main__":
    main()
