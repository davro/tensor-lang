"""`load()` indexed by the loop counter (v0.5.11): `load("batch_{step}.npy")` inside `for step in range(n)`.

Three layers, all without a GPU:

  * tensorlang/loop_vars.py: the placeholder rules, on ASTs made by the real parser
  * the type checker: scope errors ([E-LOOP-VAR]) and shape inference from iteration 0
  * the executor: the real `_execute_for_loop` and `_materialize_let_tensor`, with pycuda mocked, reading a different
    file at every iteration

    python3 -m unittest discover -s tests/python -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lark import Lark  # noqa: E402

from tensorlang import loop_vars  # noqa: E402
from tensorlang.ast_builder import build_ast  # noqa: E402
from tensorlang.type_checker import type_checker  # noqa: E402

GRAMMAR = (ROOT / "tensorlang.lark").read_text()
PARSER = Lark(GRAMMAR, start="program", parser="lalr", propagate_positions=True)


def parse(code):
    ast, _, _ = build_ast(PARSER.parse(code), False, False, source_code=code)
    return ast


def load_nodes(nodes):
    """Every let-load node, in program order, however deeply nested."""
    found = []
    for n in nodes:
        if n.get("type") == "for":
            found += load_nodes(n["body"])
        elif n.get("type") == "if":
            found += load_nodes(n.get("then", []))
            for e in n.get("elifs", []):
                found += load_nodes(e.get("body", []))
            found += load_nodes(n.get("else") or [])
        elif n.get("type") == "let" and isinstance(n.get("expr"), dict) and n["expr"].get("type") == "load":
            found.append(n)
    return found


def check(code):
    """Parse and type-check a program; return (ok, env, printed text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok, env = type_checker(parse(code), {})
    return ok, env, out.getvalue()


class InTempDir(unittest.TestCase):
    """Each test runs in an empty temporary directory, where programs name their data files relatively."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        self.dir = Path(tmp.name)

    def batches(self, count, shape=(2, 2), pattern="b_{}.npy"):
        """Files whose every element is i + 1, so that which file was read shows in the values."""
        for i in range(count):
            np.save(pattern.format(i), np.full(shape, i + 1, dtype=np.float32))


class PlaceholderRuleTests(unittest.TestCase):
    def test_names_in_lists_each_name_once_in_order(self):
        self.assertEqual(loop_vars.names_in("d/{b}/{a}_{b}.npy"), ["b", "a"])
        self.assertEqual(loop_vars.names_in("plain.npy"), [])

    def test_expand_replaces_only_bound_names(self):
        self.assertEqual(loop_vars.expand("d/{step}_{k}_{other}.npy", {"step": 3, "k": 0}), "d/3_0_{other}.npy")
        self.assertEqual(loop_vars.expand("d/{step}.npy", {}), "d/{step}.npy")
        self.assertEqual(loop_vars.expand("plain.npy", {"step": 1}), "plain.npy")

    def test_expand_leaves_braces_that_are_not_names_alone(self):
        self.assertEqual(loop_vars.expand("a{1}b{}c{ x }.npy", {"x": 5, "1": 2}), "a{1}b{}c{ x }.npy")

    def test_a_loop_variable_in_scope_is_recorded_on_the_load(self):
        ast = parse('for step in range(3) {\n    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")\n}\n')
        self.assertEqual(loop_vars.annotate(ast), [])
        self.assertEqual(load_nodes(ast)[0]["expr"]["loop_vars"], ["step"])

    def test_rank_is_expanded_at_parse_time_and_step_is_kept(self):
        with mock.patch.dict(os.environ, {"RANK": "1", "WORLD_SIZE": "2", "LOCAL_RANK": "1"}):
            ast = parse('for step in range(3) {\n    let x: Tensor[f32, (2, 2)] = load("d/rank{rank}/b_{step}.npy")\n}\n')
        loop_vars.annotate(ast)
        expr = load_nodes(ast)[0]["expr"]
        self.assertEqual(expr["file_path"], "d/rank1/b_{step}.npy")
        self.assertEqual(expr["loop_vars"], ["step"])

    def test_nested_loops_record_both_variables_and_each_load_its_own(self):
        ast = parse('''for step in range(2) {
    for k in range(2) {
        let y: Tensor[f32, (2, 2)] = load("d/{step}_{k}.npy")
    }
    let x: Tensor[f32, (2, 2)] = load("d/{step}.npy")
}
''')
        self.assertEqual(loop_vars.annotate(ast), [])
        inner, outer = load_nodes(ast)
        self.assertEqual(inner["expr"]["loop_vars"], ["step", "k"])
        self.assertEqual(outer["expr"]["loop_vars"], ["step"])

    def test_a_load_inside_an_if_inside_the_loop_is_in_scope(self):
        ast = parse('''let a: Tensor[f32, (1,)] = [1.0]
for step in range(2) {
    if a > 0.5 {
        let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")
    }
}
''')
        self.assertEqual(loop_vars.annotate(ast), [])
        self.assertEqual(load_nodes(ast)[0]["expr"]["loop_vars"], ["step"])

    def test_using_the_name_outside_its_loop_is_an_error_that_names_the_load(self):
        ast = parse('''for step in range(2) {
    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")
}
let q: Tensor[f32, (2, 2)] = load("b_{step}.npy")
''')
        errors = loop_vars.annotate(ast)
        self.assertEqual(len(errors), 1)
        self.assertIn("let q", errors[0])
        self.assertIn("{step}", errors[0])
        self.assertIn("only available inside that loop's body", errors[0])

    def test_an_inner_loops_variable_is_not_available_in_the_outer_body(self):
        ast = parse('''for step in range(2) {
    for k in range(2) {
        let y: Tensor[f32, (2, 2)] = load("d/{k}.npy")
    }
    let x: Tensor[f32, (2, 2)] = load("d/{k}.npy")
}
''')
        errors = loop_vars.annotate(ast)
        self.assertEqual(len(errors), 1)
        self.assertIn("let x", errors[0])

    def test_a_name_no_loop_declares_stays_literal(self):
        ast = parse('let q: Tensor[f32, (2, 2)] = load("d/{unrelated}.npy")\n')
        self.assertEqual(loop_vars.annotate(ast), [])
        expr = load_nodes(ast)[0]["expr"]
        self.assertEqual(expr["file_path"], "d/{unrelated}.npy")
        self.assertNotIn("loop_vars", expr)

    def test_annotating_twice_gives_the_same_result(self):
        ast = parse('''for step in range(2) {
    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")
}
let q: Tensor[f32, (2, 2)] = load("b_{step}.npy")
''')
        first = loop_vars.annotate(ast)
        self.assertEqual(loop_vars.annotate(ast), first)
        self.assertEqual(load_nodes(ast)[0]["expr"]["loop_vars"], ["step"])


class TypeCheckerTests(InTempDir):
    def test_the_shape_is_inferred_from_the_file_of_iteration_zero(self):
        np.save("b_0.npy", np.ones((3, 5), dtype=np.float32))
        ok, env, _ = check('for step in range(4) {\n    let x = load("b_{step}.npy")\n}\n')
        self.assertTrue(ok)
        self.assertEqual(tuple(env["x"]["shape"]), (3, 5))

    def test_later_iterations_need_not_exist_when_the_type_checker_runs(self):
        np.save("b_0.npy", np.ones((2, 2), dtype=np.float32))
        ok, _, _ = check('for step in range(100) {\n    let x = load("b_{step}.npy")\n}\n')
        self.assertTrue(ok)

    def test_a_declared_shape_is_trusted_and_no_file_is_read(self):
        ok, env, _ = check('for step in range(3) {\n    let x: Tensor[f32, (4, 6)] = load("never_{step}.npy")\n}\n')
        self.assertTrue(ok)
        self.assertEqual(tuple(env["x"]["shape"]), (4, 6))

    def test_a_missing_file_for_iteration_zero_names_that_file(self):
        ok, _, text = check('for step in range(3) {\n    let x = load("absent_{step}.npy")\n}\n')
        self.assertFalse(ok)
        self.assertIn("absent_0.npy", text)

    def test_the_name_used_outside_its_loop_fails_with_the_code(self):
        ok, _, text = check('''for step in range(2) {
    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")
}
let q: Tensor[f32, (2, 2)] = load("b_{step}.npy")
''')
        self.assertFalse(ok)
        self.assertIn("[TYPE CHECKER] error: [E-LOOP-VAR]", text)
        self.assertIn("{step}", text)

    def test_every_misuse_is_reported_not_only_the_first(self):
        ok, _, text = check('''for step in range(2) {
    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")
}
let q: Tensor[f32, (2, 2)] = load("a_{step}.npy")
let r: Tensor[f32, (2, 2)] = load("c_{step}.npy")
''')
        self.assertFalse(ok)
        self.assertEqual(text.count("[E-LOOP-VAR]"), 2)

    def test_literal_braces_in_a_path_still_work(self):
        np.save("{odd}.npy", np.ones((2, 2), dtype=np.float32))
        ok, env, _ = check('let x = load("{odd}.npy")\nx\n')
        self.assertTrue(ok)
        self.assertEqual(tuple(env["x"]["shape"]), (2, 2))

    def test_a_loop_without_placeholders_is_unchanged(self):
        np.save("fixed.npy", np.ones((2, 2), dtype=np.float32))
        ok, env, _ = check('for step in range(3) {\n    let x = load("fixed.npy")\n}\n')
        self.assertTrue(ok)
        self.assertEqual(tuple(env["x"]["shape"]), (2, 2))

    def test_the_whole_program_is_checked_once_at_the_top_not_per_loop_body(self):
        # the recursion into a loop body must not see the body without its loop: this program is valid
        np.save("b_0.npy", np.ones((2, 2), dtype=np.float32))
        ok, _, text = check('''let a: Tensor[f32, (1,)] = [1.0]
for step in range(2) {
    if a > 0.5 {
        let x = load("b_{step}.npy")
    }
}
''')
        self.assertTrue(ok, text)


# ----------------------------------------------------------------------------------------------------------------
# The executor
# ----------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def executor_module():
    """tensorlang.execution imports pycuda at module level; import it with a mock and leave no trace in sys.modules."""
    names = ("pycuda", "pycuda.driver", "pycuda.autoinit", "tensorlang.execution")
    saved = {n: sys.modules.get(n) for n in names}
    for n in names[:3]:
        sys.modules[n] = mock.MagicMock()
    sys.modules.pop("tensorlang.execution", None)
    try:
        import tensorlang.execution as execution
        yield execution
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod


class Printer:
    def print(self, *args, **kwargs):
        pass


def make_harness(execution):
    class Harness(execution.ExecutionMixin):
        def __init__(self):
            self.debug_mode = False
            self.debug_info = False
            self.cache_layers = False
            self.world_size = 1
            self.requires_grad_tensors = set()
            self.tensorlang = Printer()
            self.paths_read = []

        def _load_data_file(self, file_path, array_name=None):
            self.paths_read.append(file_path)
            return np.load(file_path), {"format": "npy"}

        def _np_dtype(self, env, name):
            return np.dtype(env[name].get("dtype", "f32") if env[name].get("dtype", "f32") != "f32" else "float32")

    return Harness()


def for_node_from(code):
    """The first `for` of the program, type-checked (so loads are annotated) and given what the executor expects."""
    ast = parse(code)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok, env = type_checker(ast, {})
    assert ok, out.getvalue()
    node = next(n for n in ast if n.get("type") == "for")

    def flatten(nodes):
        return [(None, n) for n in nodes if n["type"] != "rebind"]

    def prepare(n):
        n["_kernels"] = []
        n["_flat_items"] = flatten(n["body"])
        for child in n["body"]:
            if child.get("type") == "for":
                prepare(child)

    prepare(node)
    return node, env


class ExecutorTests(InTempDir):
    def run_loop(self, code, count_files=None, shape=(2, 2), fail_at=None):
        """Run the loop; return (harness, uploads) where uploads lists the arrays copied to the GPU, in order."""
        with executor_module() as execution:
            h = make_harness(execution)
            node, env = for_node_from(code)
            cuda = mock.MagicMock()
            last_upload = {}                      # per file read: what finally sits on the GPU (the first iteration also
            #                                       uploads once when the buffer is created, then again with the batch)
            cuda.memcpy_htod.side_effect = lambda alloc, arr: last_upload.__setitem__(len(h.paths_read), np.array(arr))
            tensors, gpu_allocs = {}, {}
            h._execute_for_loop(node, [], {}, None, gpu_allocs, env, tensors, Path("."), cuda)
            uploads = [last_upload[k] for k in sorted(last_upload)]
            return h, uploads, tensors

    def test_each_iteration_reads_its_own_file(self):
        self.batches(3)
        h, uploads, tensors = self.run_loop(
            'for step in range(3) {\n    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")\n}\n')
        self.assertEqual(h.paths_read, ["b_0.npy", "b_1.npy", "b_2.npy"])
        self.assertEqual([float(u[0, 0]) for u in uploads], [1.0, 2.0, 3.0])
        self.assertEqual(float(tensors["x"][0, 0]), 3.0)                     # the last batch is what is left

    def test_a_plain_load_in_a_loop_still_reads_the_same_file_every_time(self):
        np.save("fixed.npy", np.full((2, 2), 7, dtype=np.float32))
        h, uploads, _ = self.run_loop(
            'for step in range(3) {\n    let x: Tensor[f32, (2, 2)] = load("fixed.npy")\n}\n')
        self.assertEqual(h.paths_read, ["fixed.npy"] * 3)
        self.assertEqual([float(u[0, 0]) for u in uploads], [7.0, 7.0, 7.0])

    def test_nested_loops_bind_both_variables(self):
        self.batches(4, pattern="d{}.npy")
        for s in range(2):
            for k in range(2):
                np.save(f"d_{s}_{k}.npy", np.full((2, 2), 10 * s + k, dtype=np.float32))
        h, uploads, _ = self.run_loop('''for step in range(2) {
    for k in range(2) {
        let y: Tensor[f32, (2, 2)] = load("d_{step}_{k}.npy")
    }
}
''')
        self.assertEqual(h.paths_read, ["d_0_0.npy", "d_0_1.npy", "d_1_0.npy", "d_1_1.npy"])
        self.assertEqual([float(u[0, 0]) for u in uploads], [0.0, 1.0, 10.0, 11.0])

    def test_an_inner_loop_may_reuse_the_outer_name_and_the_outer_value_comes_back(self):
        for i in range(3):
            np.save(f"o_{i}.npy", np.full((2, 2), i, dtype=np.float32))
        h, _, _ = self.run_loop('''for i in range(2) {
    let a: Tensor[f32, (2, 2)] = load("o_{i}.npy")
    for i in range(2) {
        let b: Tensor[f32, (2, 2)] = load("o_{i}.npy")
    }
    let c: Tensor[f32, (2, 2)] = load("o_{i}.npy")
}
''')
        self.assertEqual(h.paths_read, ["o_0.npy", "o_0.npy", "o_1.npy", "o_0.npy",     # i = 0: a, b, b, c
                                        "o_1.npy", "o_0.npy", "o_1.npy", "o_1.npy"])    # i = 1: a, b, b, c

    def test_the_variable_is_unbound_after_its_loop_even_when_the_loop_fails(self):
        self.batches(1)                                                      # iteration 1 will not find b_1.npy
        with executor_module() as execution:
            h = make_harness(execution)
            node, env = for_node_from('for step in range(3) {\n    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")\n}\n')
            cuda = mock.MagicMock()
            with self.assertRaises(ValueError):
                h._execute_for_loop(node, [], {}, None, {}, env, {}, Path("."), cuda)
            self.assertEqual(h._loop_bindings, {})

    def test_a_missing_file_says_which_iteration_and_which_path(self):
        self.batches(2)
        with self.assertRaises(ValueError) as caught:
            self.run_loop('for step in range(3) {\n    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")\n}\n')
        message = str(caught.exception)
        self.assertTrue(message.startswith("[E-LOAD-LOOP]"), message)
        self.assertIn("'b_2.npy'", message)
        self.assertIn("step = 2", message)
        self.assertIn('load("b_{step}.npy")', message)

    def test_a_file_of_the_wrong_shape_says_which_iteration(self):
        np.save("b_0.npy", np.ones((2, 2), dtype=np.float32))
        np.save("b_1.npy", np.ones((2, 3), dtype=np.float32))
        with self.assertRaises(ValueError) as caught:
            self.run_loop('for step in range(2) {\n    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")\n}\n')
        message = str(caught.exception)
        self.assertTrue(message.startswith("[E-LOAD-LOOP]"), message)
        self.assertIn("b_1.npy", message)
        self.assertIn("step = 1", message)
        self.assertIn("(2, 3)", message)
        self.assertIn("(2, 2)", message)

    def test_a_plain_load_keeps_its_old_errors(self):
        np.save("fixed.npy", np.ones((2, 3), dtype=np.float32))
        with self.assertRaises(ValueError) as caught:
            self.run_loop('for step in range(2) {\n    let x: Tensor[f32, (2, 2)] = load("fixed.npy")\n}\n')
        self.assertTrue(str(caught.exception).startswith("[COMPILER] Shape mismatch for 'x'"))
        with self.assertRaises(FileNotFoundError):
            self.run_loop('for step in range(2) {\n    let x: Tensor[f32, (2, 2)] = load("gone.npy")\n}\n')

    def test_a_loop_that_runs_zero_times_reads_nothing(self):
        h, uploads, _ = self.run_loop('for step in range(0) {\n    let x: Tensor[f32, (2, 2)] = load("b_{step}.npy")\n}\n')
        self.assertEqual(h.paths_read, [])
        self.assertEqual(uploads, [])


if __name__ == "__main__":
    unittest.main()
