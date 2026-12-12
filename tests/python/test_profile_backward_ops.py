"""tools/profile_backward_ops.py: the phase split of the time outside the nodes.

No GPU: the compiler is replaced by a function that builds a small graph and runs the real autograd's backward().

    python3 -m unittest discover -s tests/python -v
"""
import contextlib
import importlib.util
import io
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tensorlang import autograd  # noqa: E402
from tensorlang.autograd import ComputationGraph  # noqa: E402


def load_tool():
    spec = importlib.util.spec_from_file_location("profile_backward_ops", ROOT / "tools" / "profile_backward_ops.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_compiler(scale, passes=4):
    """A TensorCompiler whose program is: c = a + b (the loss), and d = a * b, which the loss does not reach."""
    class TensorCompiler:
        def compile_and_execute(self, path):
            graph = ComputationGraph()
            graph.add_operation("add", "c", ["a", "b"], {})
            graph.add_operation("mult", "d", ["a", "b"], {})
            a, b = np.arange(3, dtype=np.float32), np.ones(3, np.float32)
            graph.register_tensor("a", a, requires_grad=True)
            graph.register_tensor("b", b, requires_grad=True)
            graph.register_tensor("c", a + b)
            graph.register_tensor("d", a * b)
            with contextlib.redirect_stdout(io.StringIO()):          # "Loss should be scalar"
                for _ in range(passes):
                    graph.backward("c", scale=scale)
            return True
    module = types.ModuleType("tensorlang.compiler")
    module.TensorCompiler = TensorCompiler
    return module


class PhaseSplitTests(unittest.TestCase):
    def run_tool(self, scale, extra=()):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        orig_backward, orig_node, orig_np = ComputationGraph.backward, ComputationGraph._backward_node, autograd.np
        out = io.StringIO()
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            program = Path(tmp) / "p.tl"
            program.write_text("")
            with mock.patch.dict(sys.modules, {"tensorlang.compiler": fake_compiler(scale)}), \
                    mock.patch.object(sys, "argv", ["profile_backward_ops.py", str(program), *extra]), \
                    contextlib.redirect_stdout(out):
                code = load_tool().main()
        self.assertEqual(code, 0, out.getvalue())
        self.assertIs(ComputationGraph.backward, orig_backward)       # the patches are removed again
        self.assertIs(ComputationGraph._backward_node, orig_node)
        self.assertIs(autograd.np, orig_np)
        return out.getvalue()

    @staticmethod
    def phase_ms(text):
        block = text.split("outside the nodes, by phase")[1]
        row = lambda label: float(re.search(rf"{re.escape(label)}[^\n]*?(\d+\.\d\d)\s", block + " ").group(1))   # noqa: E731
        return {k: row(k) for k in ("before the first node", "between nodes", "after the last node",
                                    "timer overhead not placed above", "outside the nodes, total")}

    def test_nodes_that_ran_and_were_skipped_are_counted(self):
        text = self.run_tool(scale=1.0)
        self.assertIn("graph nodes per pass 2, run 1, skipped 1", text)
        self.assertIn("(2 calls per pass, 1 on all-zero gradients)", text)

    def test_the_phases_add_up_to_the_time_outside_the_nodes(self):
        ms = self.phase_ms(self.run_tool(scale=1.0))
        parts = ms["before the first node"] + ms["between nodes"] + ms["after the last node"] + ms["timer overhead not placed above"]
        self.assertAlmostEqual(parts, ms["outside the nodes, total"], delta=0.05)
        self.assertTrue(all(v >= 0 for v in ms.values()), ms)

    def test_a_pass_where_no_node_runs_is_all_in_the_first_phase(self):
        text = self.run_tool(scale=0.0)
        self.assertIn("run 0, skipped 2", text)
        ms = self.phase_ms(text)
        self.assertEqual((ms["between nodes"], ms["after the last node"]), (0.0, 0.0))

    def test_the_op_table_is_unchanged(self):
        text = self.run_tool(scale=1.0)
        self.assertRegex(text, r"add\s+3\s")                         # one add node, three timed passes
        self.assertIn("inside nodes, total", text)


if __name__ == "__main__":
    unittest.main()
