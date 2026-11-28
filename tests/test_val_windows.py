"""experiments/expanse/diag/val_windows.py rebuilds pretrain.py's in-training evaluation: the setting a run used
reproduces its logged val_bits_per_byte, and settings with the same total windows read the same windows."""
import importlib.util
import os

from exealm.train.pretrain import main as pretrain

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "val_windows", os.path.join(HERE, "..", "experiments", "expanse", "diag", "val_windows.py"))
val_windows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(val_windows)


def test_the_runs_own_setting_reproduces_its_logged_check(tmp_path):
    out = str(tmp_path / "run")
    pretrain(["--preset", "tiny", "--data", "synthetic", "--steps", "4", "--batch", "4", "--seq", "32",
              "--eval_every", "4", "--eval_batches", "2", "--search", "0", "--device", "cpu", "--amp", "none",
              "--progress_secs", "0", "--out", out])
    rec, = val_windows.main([out, "--val", "synthetic", "--data", "synthetic", "--settings", "4x2,2x4,4x1,8x2",
                             "--seq", "32", "--device", "cpu", "--amp", "none"])
    logged = rec["logged"][1]
    bits = rec["bits_per_byte"]
    assert rec["logged"][0] == 4
    assert abs(bits["4x2"] - logged) < 1e-4                 # the run's own setting: 4 rows x 2 batches
    assert bits["2x4"] == bits["4x2"]                        # the same 8 windows, drawn in the same order
    assert bits["4x1"] != bits["4x2"] and bits["8x2"] != bits["4x2"]   # half or twice the windows: another sample
