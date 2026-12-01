"""experiments/library/deriv_tier.py: cards parsed or rejected, the card text the model reads (no code), the gate, and
the stages end to end with a stand-in writer."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "library"))
import deriv_tier as D  # noqa: E402
import sci_tier as S  # noqa: E402

CARD = """WHAT:
Kinetic energy of a set of particles, used to check energy conservation in molecular dynamics.
EQUATION:
K = sum_i m_i*|v_i|^2/2
SYMBOLS:
K: kinetic energy, joules
m_i: mass of particle i, kg, shape (n,)
v_i: velocity of particle i, m/s, shape (n, 3)
CONDITIONS:
Non-relativistic speeds. Some codes report K per particle; this is the total.
CODE:
```python
import numpy as np

def kinetic(m, v):
    '''Total kinetic energy in joules.'''
    return 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))

if __name__ == "__main__":
    assert abs(kinetic(np.array([2.0]), np.array([[1.0, 0.0, 0.0]])) - 1.0) < 1e-12
```
"""


def test_cards_are_parsed_or_rejected():
    parts, why = D.parse_card(CARD)
    assert why is None and set(parts) == set(D.PARTS) and parts["CODE"].startswith("import numpy")
    assert D.parse_card("UNKNOWN")[1] == "unknown"
    assert D.parse_card(CARD.replace("CONDITIONS:", "NOTES:"))[1].startswith("missing parts")
    assert D.parse_card(CARD.replace('if __name__ == "__main__":', "if True:"))[1] == "no check"
    assert D.parse_card(CARD.replace("def kinetic(m, v):", "def kinetic((m, v):"))[1].startswith("syntax error")


def test_card_text_leaves_the_code_out():
    parts, _ = D.parse_card(CARD)
    t = D.card_text(dict(name="Kinetic energy", parent="Velocity Verlet", parts=parts))
    assert t.startswith("Kinetic energy (Velocity Verlet)\nKinetic energy of a set")
    assert "Equation: K = sum_i" in t and "Conditions: Non-relativistic" in t and "def kinetic" not in t


def test_the_gate_keeps_only_cards_above_it():
    order, scores = [3, 1, 2], {3: 2.0, 1: -0.5, 2: 1.0}
    assert D.pick(order, scores) == [3, 1]
    assert D.pick(order, scores, gate=0.0) == [3]
    assert D.pick(order, {3: -1.0, 1: -2.0, 2: -3.0}, gate=0.0) == []


def test_draft_body_is_the_code_after_the_def_line(tmp_path):
    p = tmp_path / "1.1.py"
    p.write_text("def f(x):\n    return np.fft.fft(x)\n")
    assert D.draft_body(str(p)) == "    return np.fft.fft(x)\n"
    assert D.draft_body(str(tmp_path / "missing.py")) == ""


def test_stages_end_to_end_with_a_stand_in_writer(tmp_path, monkeypatch):
    class Writer:
        def generate(self, chats):
            out = []
            for c in chats:
                u = c[-1]["content"]
                if u.startswith("Method:"):
                    out.append("Kinetic energy -- K = sum m v^2 / 2\nBroken formula -- x = y\nKinetic energy -- again")
                elif "Broken" in u:
                    out.append(CARD.replace("- 1.0) < 1e-12", "- 5.0) < 1e-12"))    # its check fails
                else:
                    out.append(CARD)
            return out

    monkeypatch.setattr(S, "backend", lambda a: (Writer(), "stand-in"))
    topics = tmp_path / "topics.jsonl"
    topics.write_text(json.dumps(dict(topic="Velocity Verlet", gloss="", field="physics", sub="md")) + "\n")
    forms, cards = tmp_path / "formulas.jsonl", tmp_path / "cards.jsonl"
    D.main(["formulas", "--topics", str(topics), "--out", str(forms)])
    D.main(["formulas", "--topics", str(topics), "--out", str(forms)])          # done: nothing asked again
    assert [json.loads(line)["name"] for line in open(forms)] == ["Kinetic energy", "Broken formula"]
    D.main(["write", "--formulas", str(forms), "--out", str(cards)])
    D.main(["write", "--formulas", str(forms), "--out", str(cards)])            # done: nothing written twice
    assert len(open(cards).readlines()) == 2
    verified = tmp_path / "verified.jsonl"
    D.main(["verify", "--cards", str(cards), "--python", sys.executable, "--workers", "2", "--out", str(verified)])
    assert [json.loads(line)["name"] for line in open(verified)] == ["Kinetic energy"]
    sci = tmp_path / "sci"
    sci.mkdir()
    step = dict(step_number="1.1", step_description_prompt="Kinetic energy of a set of particles, used to check energy "
                "conservation in molecular dynamics simulations of a gas", function_header="def k(m, v):",
                test_cases=[], step_background="")
    (sci / "problems_test.jsonl").write_text(json.dumps(dict(problem_id="1", problem_description_main="x",
                                                             sub_steps=[step])) + "\n")
    tier = tmp_path / "tier.jsonl"
    D.main(["decon", "--cards", str(verified), "--scicode", str(sci), "--out", str(tier)])
    assert open(tier).read() == ""                       # shares a 13-word window with the step: dropped
