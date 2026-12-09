"""TENSORLANG_POISON_HOST (tensorlang/host_poison.py) and tools/poison_host.py: finding the host copies nothing reads.

No GPU: pycuda is mocked, and the tool is driven with a fake runner.

    python3 -m unittest discover -s tests/python -v
"""
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorlang import host_poison  # noqa: E402
from test_loop_load import executor_module, make_harness  # noqa: E402

_spec = importlib.util.spec_from_file_location("poison_host", ROOT / "tools" / "poison_host.py")
poison_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(poison_host)

X = np.arange(6, dtype=np.float32).reshape(2, 3)


class ApplyTests(unittest.TestCase):
    def setUp(self):
        host_poison.reset()
        self.addCleanup(host_poison.reset)
        p = mock.patch.object(host_poison, "_registered", True)             # no report at interpreter exit
        p.start()
        self.addCleanup(p.stop)

    def apply(self, mode, name="w", op="adam_update", arr=X):
        with mock.patch.dict(os.environ, {host_poison.ENV: mode}):
            return host_poison.apply(name, op, arr)

    def test_off_returns_the_array_and_records_nothing(self):
        self.assertIs(self.apply(""), X)
        self.assertEqual(host_poison.CANDIDATES, {})

    def test_list_records_the_candidate_and_poisons_nothing(self):
        self.assertIs(self.apply("list"), X)
        self.assertEqual(host_poison.CANDIDATES, {"w": {"class": "params", "bytes": 24, "calls": 1}})
        with mock.patch.dict(os.environ, {host_poison.ENV: "list"}):
            self.assertIn("candidate w params 24 1", host_poison.report())

    def test_a_chosen_name_becomes_nan_of_the_same_shape_and_dtype(self):
        out = self.apply("a,w")
        self.assertEqual((out.shape, out.dtype), (X.shape, X.dtype))
        self.assertTrue(np.isnan(out).all())
        self.assertTrue((X == np.arange(6).reshape(2, 3)).all())            # the original is untouched

    def test_other_names_and_all(self):
        self.assertIs(self.apply("a,b"), X)
        self.assertTrue(np.isnan(self.apply("all", name="y", op="matmul")).all())
        self.assertEqual(host_poison.CANDIDATES["y"]["class"], "forward")

    def test_integers_are_never_poisoned(self):
        ints = np.arange(3, dtype=np.int32)
        self.assertIs(self.apply("all", arr=ints), ints)
        self.assertEqual(host_poison.CANDIDATES, {})


class ExecutorTests(unittest.TestCase):
    def test_the_saved_value_is_real_and_the_host_copy_is_poisoned(self):
        host_poison.reset()
        self.addCleanup(host_poison.reset)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(host_poison, "_registered", True), \
                mock.patch.dict(os.environ, {host_poison.ENV: "y"}), executor_module() as execution:
            h = make_harness(execution)
            h.cache_layers = True
            cuda = mock.MagicMock()
            cuda.memcpy_dtoh.side_effect = lambda arr, ptr: np.copyto(arr, X)
            tensors = {}
            h._save_kernel_result("y", "matmul", {"y": {"dtype": "f32", "shape": (2, 3)}}, {"y": "ptr"}, tensors,
                                  Path(tmp), cuda)
            self.assertTrue(np.isnan(tensors["y"]).all())
            np.testing.assert_array_equal(np.load(Path(tmp) / "y.npy"), X)


class ToolTests(unittest.TestCase):
    CANDIDATES = ("[HOST POISON] candidate w params 100000 5\n[HOST POISON] candidate h forward 300000 5\n"
                  "[HOST POISON] candidate keep forward 600000 5\n")      # 0.5, 1.5 and 3.0 MB over the run

    def run_tool(self, reads, baseline_differs=False, argv=("p.tl",)):
        """`reads`: the names whose poisoned run changes a saved file. The fake program writes one .npy file."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "p.tl").write_text("")
            runs = []

            def run(cmd, cwd=None, env=None, capture_output=None, text=None):
                poison = env.get("TENSORLANG_POISON_HOST", "")
                runs.append(poison)
                out = Path(tmp) / "cache" / "p.tl"
                out.mkdir(parents=True, exist_ok=True)
                value = b"1"
                if poison in reads:
                    value = b"2"
                elif baseline_differs and len(runs) == 2:
                    value = b"3"
                (out / "w.npy").write_bytes(value)
                return subprocess.CompletedProcess(cmd, 0, stdout=self.CANDIDATES if poison == "list" else "", stderr="")

            out = io.StringIO()
            code = poison_host.main(list(argv), run=run, root=Path(tmp), out=out)
            return code, out.getvalue(), runs

    def test_it_reports_what_is_never_read(self):
        code, out, runs = self.run_tool(reads={"keep"})
        self.assertEqual(code, 0, out)
        self.assertEqual(runs, ["", "", "list", "h", "keep", "w"])           # baseline twice, the list, one run per name
        verdicts = {l.split()[1]: "READ on the host" in l for l in out.splitlines() if l.startswith("[")}
        self.assertEqual(verdicts, {"h": False, "keep": True, "w": False})

    def test_the_totals_add_up(self):
        _, out, _ = self.run_tool(reads={"keep"})
        lines = {l.split()[0]: l for l in out.splitlines() if l.split()[0] in ("params", "forward", "total")}
        self.assertIn("0.50 MB downloaded,     0.50 MB of it never read (1 tensors)", lines["params"])
        self.assertIn("4.50 MB downloaded,     1.50 MB of it never read (1 tensors)", lines["forward"])
        self.assertIn("5.00 MB downloaded,     2.00 MB never read (40%)", lines["total"])

    def test_too_many_noisy_files_stop_the_tool(self):
        code, out, runs = self.run_tool(reads=set(), baseline_differs=True)
        self.assertEqual(code, 1)
        self.assertIn("differ between runs with nothing poisoned", out)

    def test_a_file_that_varies_without_poisoning_is_ignored(self):
        """The loss.npy of the real program: its last bits differ from run to run, the 20 other files do not."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "p.tl").write_text("")
            runs = []

            def run(cmd, cwd=None, env=None, capture_output=None, text=None):
                poison = env.get("TENSORLANG_POISON_HOST", "")
                runs.append(poison)
                out = Path(tmp) / "cache" / "p.tl"
                out.mkdir(parents=True, exist_ok=True)
                for i in range(20):
                    (out / f"t{i}.npy").write_bytes(b"1" if poison != "keep" else b"2")
                (out / "loss.npy").write_bytes(str(len(runs)).encode())            # different every run
                return subprocess.CompletedProcess(cmd, 0, stdout=self.CANDIDATES if poison == "list" else "", stderr="")

            buf = io.StringIO()
            self.assertEqual(poison_host.main(["p.tl"], run=run, root=Path(tmp), out=buf), 0, buf.getvalue())
            text = buf.getvalue()
            self.assertIn("ignoring 1 files that vary between unpoisoned runs: loss.npy", text)
            verdicts = {l.split()[1]: "READ on the host" in l for l in text.splitlines() if l.startswith("[")}
            self.assertEqual(verdicts, {"h": False, "keep": True, "w": False})

    def test_a_failing_list_run_says_why(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "p.tl").write_text("")

            def run(cmd, cwd=None, env=None, capture_output=None, text=None):
                out = Path(tmp) / "cache" / "p.tl"
                out.mkdir(parents=True, exist_ok=True)
                (out / "w.npy").write_bytes(b"1")
                listing = env.get("TENSORLANG_POISON_HOST") == "list"
                return subprocess.CompletedProcess(cmd, 1 if listing else 0, stdout="boom: bad thing\n" if listing else "",
                                                   stderr="")

            buf = io.StringIO()
            self.assertEqual(poison_host.main(["p.tl"], run=run, root=Path(tmp), out=buf), 1)
            self.assertIn("exit code 1", buf.getvalue())
            self.assertIn("boom: bad thing", buf.getvalue())

    def test_the_size_of_a_difference_tells_noise_from_a_real_read(self):
        def npy(*values):
            buf = io.BytesIO()
            np.save(buf, np.array(values, np.float32))
            return buf.getvalue()

        base = {"w.npy": npy(1.0, 2.0), "v.npy": npy(1.0)}
        self.assertIn("max abs diff 9.5e-07", poison_host.size_of_difference(base, {"w.npy": npy(1.0, 2.000001), "v.npy": base["v.npy"]}))
        self.assertIn("NaN in 1", poison_host.size_of_difference(base, {"w.npy": npy(1.0, np.nan), "v.npy": base["v.npy"]}))
        self.assertEqual(poison_host.size_of_difference(base, None), "the run failed")

    def test_repeat_marks_a_tensor_that_is_read_in_only_some_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "p.tl").write_text("")
            seen = {}

            def run(cmd, cwd=None, env=None, capture_output=None, text=None):
                poison = env.get("TENSORLANG_POISON_HOST", "")
                seen[poison] = seen.get(poison, 0) + 1
                out = Path(tmp) / "cache" / "p.tl"
                out.mkdir(parents=True, exist_ok=True)
                for i in range(20):
                    (out / f"t{i}.npy").write_bytes(b"2" if poison == "h" and seen[poison] == 2 else b"1")
                return subprocess.CompletedProcess(cmd, 0, stdout=self.CANDIDATES if poison == "list" else "", stderr="")

            buf = io.StringIO()
            poison_host.main(["p.tl", "--repeat", "3", "--only", "h,w"], run=run, root=Path(tmp), out=buf)
            text = buf.getvalue()
            self.assertEqual((seen["h"], seen["w"]), (3, 3))
            self.assertIn("FLAKY: read in 1 of 3 runs", text)
            self.assertIn("never read", [l for l in text.splitlines() if " w " in l][0])

    def test_only_limits_the_runs(self):
        code, out, runs = self.run_tool(reads=set(), argv=("p.tl", "--only", "h"))
        self.assertEqual((code, runs[3:]), (0, ["h"]))

    def test_a_poisoned_run_that_fails_counts_as_a_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "p.tl").write_text("")

            def run(cmd, cwd=None, env=None, capture_output=None, text=None):
                poison = env.get("TENSORLANG_POISON_HOST", "")
                out = Path(tmp) / "cache" / "p.tl"
                out.mkdir(parents=True, exist_ok=True)
                (out / "w.npy").write_bytes(b"1")
                return subprocess.CompletedProcess(cmd, 1 if poison == "h" else 0,
                                                   stdout=self.CANDIDATES if poison == "list" else "", stderr="")

            buf = io.StringIO()
            poison_host.main(["p.tl", "--only", "h"], run=run, root=Path(tmp), out=buf)
            self.assertIn("READ on the host", buf.getvalue())
            self.assertIn("run failed (exit code 1)", buf.getvalue())
            self.assertTrue((Path(tmp) / "build" / "poison_host_failures" / "h_1.txt").is_file())


if __name__ == "__main__":
    unittest.main()
