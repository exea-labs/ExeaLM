"""experiments/library/sci_tier.py: topic lists and entries parsed from the writer's replies, the code check run in
its own process, the SciCode decontamination, and the stages end to end with a stand-in writer."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "library"))
import sci_tier as S  # noqa: E402

GOOD = """SCIENCE:
Velocity Verlet integration advances positions x and velocities v of particles under forces F(x) = m a(x) with a
time step dt in seconds: x(t+dt) = x(t) + v(t) dt + a(t) dt^2 / 2 and v(t+dt) = v(t) + (a(t) + a(t+dt)) dt / 2. It is
time reversible and symplectic, so the energy of a conservative system stays close to its initial value over long
runs. It assumes forces depend on positions only.
ALGORITHM:
1. Compute a(t) from the positions.
2. Update positions with the current velocity and acceleration.
3. Compute a(t+dt) and update the velocities with the average acceleration.
CODE:
```python
import numpy as np

def verlet(x, v, accel, dt, n):
    '''Integrate n steps. x, v: arrays (m); accel: function of x (m/s^2); dt: seconds.'''
    a = accel(x)
    for _ in range(n):
        x = x + v * dt + 0.5 * a * dt * dt
        a_new = accel(x)
        v = v + 0.5 * (a + a_new) * dt
        a = a_new
    return x, v

if __name__ == "__main__":
    x, v = verlet(np.array([1.0]), np.array([0.0]), lambda x: -x, 0.01, 628)
    assert abs(0.5 * (x[0] ** 2 + v[0] ** 2) - 0.5) < 1e-3
```
PITFALLS:
Velocity Verlet needs the acceleration at the new positions before the velocity update. Too large a dt makes the
oscillation unstable (dt * omega > 2).
"""


def test_topics_are_parsed_and_keyed():
    got = S.parse_topics("1. Velocity Verlet -- integrates Newton's equations\n- Ewald summation\n\nSure, here:\n",
                         "physics", "md")
    assert [t["topic"] for t in got] == ["Velocity Verlet", "Ewald summation"]
    assert got[0]["gloss"] == "integrates Newton's equations" and got[1]["gloss"] == ""
    assert S.topic_key("Crank-Nicolson  scheme!") == "crank nicolson scheme"


def test_entries_are_parsed_or_rejected_with_a_reason():
    parts, why = S.parse_entry(GOOD)
    assert why is None and set(parts) == set(S.PARTS) and parts["CODE"].startswith("import numpy")
    assert S.parse_entry("UNKNOWN")[1] == "unknown"
    assert S.parse_entry(GOOD.replace("PITFALLS:", "NOTES:"))[1].startswith("missing parts")
    assert S.parse_entry(GOOD.replace("def verlet", "def verlet(("))[1].startswith("syntax error")
    assert S.parse_entry(GOOD.replace('if __name__ == "__main__":', "if True:"))[1] == "no check"
    e = dict(topic="Velocity Verlet", parts=parts)
    assert S.entry_text(e).startswith("Velocity Verlet\n\nVelocity Verlet integration") and "```python" in S.entry_text(e)
    units = S.units_of(e, "part")
    assert len(units) == 4 and all(u.startswith("Velocity Verlet\n\n") for u in units)
    assert S.units_of(e, "entry") == [S.entry_text(e)]


def test_code_runs_in_its_own_process():
    parts, _ = S.parse_entry(GOOD)
    assert S.run_code(parts["CODE"], sys.executable, 30) == "pass"
    assert S.run_code("assert 1 == 2", sys.executable, 30).startswith("fail: AssertionError")
    assert S.run_code("while True:\n    pass", sys.executable, 1) == "timeout"


def test_entries_sharing_scicode_text_are_dropped(tmp_path):
    sci = tmp_path / "sci"
    sci.mkdir()
    step = dict(step_number="1.1", step_description_prompt="Write a function that applies periodic boundary "
                "conditions to the coordinates of a particle inside a cubic simulation box of side L",
                function_header="def wrap(r, L):", test_cases=[], step_background="")
    (sci / "problems_test.jsonl").write_text(json.dumps(dict(problem_id="1", problem_description_main="x",
                                                             sub_steps=[step])) + "\n")
    parts, _ = S.parse_entry(GOOD)
    leak = dict(parts, SCIENCE=parts["SCIENCE"] + " Write a function that applies periodic boundary conditions to "
                "the coordinates of a particle inside a cubic simulation box of side L.")
    ents = tmp_path / "e.jsonl"
    ents.write_text(json.dumps(dict(topic="Verlet", field="physics", parts=parts)) + "\n" +
                    json.dumps(dict(topic="Wrap", field="physics", parts=leak)) + "\n")
    out = tmp_path / "tier.jsonl"
    S.main(["decon", "--entries", str(ents), "--scicode", str(sci), "--out", str(out)])
    assert [json.loads(line)["topic"] for line in open(out)] == ["Verlet"]


def test_stages_end_to_end_with_a_stand_in_writer(tmp_path, monkeypatch):
    class Writer:
        def generate(self, chats):
            out = []
            for c in chats:
                u = c[-1]["content"]
                if u.startswith("Field:"):
                    out.append("Velocity Verlet -- integrates Newton's equations\nBroken method -- fails its check")
                elif "Broken" in u:
                    out.append(GOOD.replace("< 1e-3", "< -1"))   # its check fails
                else:
                    out.append(GOOD)
            return out

    monkeypatch.setattr(S, "backend", lambda a: (Writer(), "stand-in"))
    monkeypatch.setattr(S, "FIELDS", {"physics": ["molecular dynamics"]})
    topics, entries = tmp_path / "topics.jsonl", tmp_path / "entries.jsonl"
    S.main(["topics", "--out", str(topics)])
    S.main(["topics", "--out", str(topics)])                                # done: nothing asked again
    assert [json.loads(line)["topic"] for line in open(topics)] == ["Velocity Verlet", "Broken method"]
    S.main(["write", "--topics", str(topics), "--out", str(entries)])
    S.main(["write", "--topics", str(topics), "--out", str(entries)])       # done: nothing written twice
    assert len(open(entries).readlines()) == 2
    verified = tmp_path / "verified.jsonl"
    S.main(["verify", "--entries", str(entries), "--python", sys.executable, "--workers", "2", "--out", str(verified)])
    kept = [json.loads(line) for line in open(verified)]
    assert [e["topic"] for e in kept] == ["Velocity Verlet"] and kept[0]["check"] == "pass"
    summary = json.load(open(str(verified) + ".summary.json"))
    assert summary["kept"] == 1 and summary["entries"] == 2
