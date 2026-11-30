"""experiments/synth/scicode.py: the prompts a base model continues, the body it keeps, the development targets, and
the test runner, which must write SciCode's test files and count a step as passed only when its script exits cleanly."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "synth"))
import scicode as S  # noqa: E402

PROBLEM = dict(
    problem_id="7", required_dependencies="import numpy as np",
    problem_description_main="Compute a thing.\nIn two steps.",
    sub_steps=[
        dict(step_number="7.1", step_description_prompt="Double a number.",
             function_header="def double(x):\n    '''Return 2x.'''", test_cases=["assert double(2) == target"],
             step_background="Background:\nDoubling adds a number to itself.",
             ground_truth_code="def double(x):\n    \"\"\"Doubles.\"\"\"\n    y = x + x\n    return y\n"),
        dict(step_number="7.2", step_description_prompt="Quadruple it with double.",
             function_header="def quad(x):\n    '''Return 4x.'''", test_cases=["assert quad(1) == target",
                                                                             "assert quad(3) == target"],
             step_background="", ground_truth_code="def quad(x):\n    return double(double(x))\n"),
    ])


def test_body_ends_at_column_zero():
    assert S.body_of("    y = 2 * x\n\n    return y\n\ndef next_one():\n    pass") == "    y = 2 * x\n\n    return y"
    assert S.body_of("\n    return 1\n# a comment at column 0") == "\n    return 1"
    assert S.body_of("") == ""


def test_prompt_holds_evidence_previous_code_and_the_header():
    p = S.prompt(PROBLEM, 2, ["def double(x):\n    return 2 * x", None], 'see """this"""')
    assert p.startswith('"""Notes for the next step:') and "'''this'''" in p     # no early end of the docstring
    assert p.index("import numpy as np") < p.index("# Problem: Compute a thing.\n# In two steps.")
    assert p.index("# Double a number.\ndef double(x):\n    return 2 * x") < p.index("# Quadruple it with double.")
    assert p.endswith("def quad(x):\n    '''Return 4x.'''\n")
    assert not S.prompt(PROBLEM, 1, [None, None], None).startswith('"""')


def test_short_prefix_and_reference_body():
    sp = S.short_prefix(PROBLEM, 2)
    assert "def double(x):\n    ..." in sp and "Doubles" not in sp and sp.endswith("'''Return 4x.'''\n")
    assert S.reference_body(PROBLEM["sub_steps"][0]) == "\n    y = x + x\n    return y\n"   # its own docstring dropped
    assert S.reference_body(PROBLEM["sub_steps"][1]) == "\n    return double(double(x))\n"   # no docstring to drop
    assert S.reference_body(dict(function_header="class A:\n    pass", ground_truth_code="class A: pass")) == ""
    assert S.header_only("def f(a,\n      b):\n    '''doc.'''") == "def f(a,\n      b):"


def test_items_skip_supplied_steps(tmp_path):
    probs = tmp_path / "p.jsonl"
    other = dict(PROBLEM, problem_id="13", sub_steps=[dict(PROBLEM["sub_steps"][0], step_number="13.6")])
    probs.write_text(json.dumps(PROBLEM) + "\n" + json.dumps(other) + "\n")
    out = tmp_path / "items.jsonl"
    S.main(["items", "--problems", str(probs), "--out", str(out)])
    rows = [json.loads(line) for line in open(out)]
    assert [r["id"] for r in rows] == ["7.1", "7.2"]
    assert rows[0]["pasted"].startswith("Background:") and rows[1]["pasted"] is None
    assert rows[0]["query"].startswith("Double a number.") and rows[0]["target"].startswith("\n    y = x + x")


def test_runner_writes_scicode_files_and_counts_passes(tmp_path, monkeypatch):
    # a stand-in for SciCode's reader: every step's expected outputs, from a JSON file in place of test_data.h5
    pkg = tmp_path / "pkg" / "scicode" / "parse"
    pkg.mkdir(parents=True)
    (tmp_path / "pkg" / "scicode" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "parse.py").write_text("import json\ndef process_hdf5_to_tuple(step, n, h5py_file='eval/data/test_data.h5'):\n"
                                  "    return json.load(open(h5py_file))[step][:n]\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "pkg"))
    h5 = tmp_path / "targets.json"
    h5.write_text(json.dumps({"7.1": [4], "7.2": [4, 12]}))
    probs = tmp_path / "p.jsonl"
    probs.write_text(json.dumps(PROBLEM) + "\n")
    gen = tmp_path / "gen"
    for arm, d, q in (("none", "    return x + x", "    return 4 * x + 1"),      # step 2 wrong
                      ("ce", "    return 2 * x", "    return double(double(x))"),   # both right
                      ("background", "    return 3 * x", "    return 4 * x")):      # step 1 wrong
        (gen / arm).mkdir(parents=True)
        (gen / arm / "7.1.py").write_text("def double(x):\n" + d + "\n")
        (gen / arm / "7.2.py").write_text("def quad(x):\n" + q + "\n")
    special = tmp_path / "special"
    special.mkdir()
    out = tmp_path / "res.json"
    S.main(["test", "--problems", str(probs), "--gen", str(gen), "--special", str(special), "--h5", str(h5),
            "--workers", "2", "--timeout", "60", "--out", str(out)])
    res = json.load(open(out))
    assert res["per_step"]["none"] == {"7.1": "pass", "7.2": "fail"}
    assert res["per_step"]["ce"] == {"7.1": "pass", "7.2": "pass"}
    assert res["per_step"]["background"] == {"7.1": "fail", "7.2": "pass"}   # its own wrong double is not called
    assert res["arms"]["ce"]["problems_solved"] == 1 and res["arms"]["none"]["problems_solved"] == 0
    assert res["arms"]["ce"]["step_pct"] == 100.0 and res["compare"]["ce/none"]["points"] == 50.0


def test_gold_folder_and_the_required_pass_rate(tmp_path, monkeypatch):
    import pytest
    pkg = tmp_path / "pkg" / "scicode" / "parse"
    pkg.mkdir(parents=True)
    (tmp_path / "pkg" / "scicode" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "parse.py").write_text("import json\ndef process_hdf5_to_tuple(step, n, h5py_file='eval/data/test_data.h5'):\n"
                                  "    return json.load(open(h5py_file))[step][:n]\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "pkg"))
    probs = tmp_path / "p.jsonl"
    probs.write_text(json.dumps(PROBLEM) + "\n")
    S.main(["gold", "--problems", str(probs), "--out", str(tmp_path / "g")])
    assert sorted(os.listdir(tmp_path / "g" / "none")) == ["7.1.py", "7.2.py"]
    h5 = tmp_path / "t.json"
    common = ["test", "--problems", str(probs), "--gen", str(tmp_path / "g"), "--special", str(tmp_path),
              "--h5", str(h5), "--timeout", "60", "--out", str(tmp_path / "r.json")]
    h5.write_text(json.dumps({"7.1": [4], "7.2": [4, 12]}))
    S.main(common + ["--require", "1.0"])                       # the reference passes every step
    h5.write_text(json.dumps({"7.1": [5], "7.2": [4, 12]}))     # a wrong expected output: 7.1 fails
    with pytest.raises(SystemExit, match="7.1"):
        S.main(common + ["--require", "0.9"])
