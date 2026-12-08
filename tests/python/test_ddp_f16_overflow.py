"""Tests for `tools/ddp_check.py --model f16-overflow` (v0.5.11): f16 with dynamic loss scaling, one rank overflows.

The tool's subject is a real two-GPU run, which cannot happen here. These tests check everything around it, in the manner of
test_ddp_check.py:

  * the data: only one batch on one rank overflows, and by a wide margin, shown with the real autograd in f16
  * the program: the generated text goes through the real parser and type checker
  * the float64 expectation: it separates "the step was skipped" from "it was not" by a factor of 200
  * the log lines the tool reads: they are produced by messages that still exist in tensorlang/execution.py
  * the checks: a simulated run (real autograd, the executor's skip-and-halve logic, one process per rank replaced by a loop)
    passes, and each kind of data-parallel fault is caught by the check that names it

No GPU is used.

    python3 -m unittest discover -s tests/python -v
"""
import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tensorlang.autograd import ComputationGraph  # noqa: E402

_spec = importlib.util.spec_from_file_location("ddp_check", ROOT / "tools" / "ddp_check.py")
ddp_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ddp_check)

F16_MAX = float(np.finfo(np.float16).max)           # 65504


# ----------------------------------------------------------------------------------------------------------------
# The executor's arithmetic for this program, in NumPy, with the real autograd
# ----------------------------------------------------------------------------------------------------------------

def local_gradient(x, y, w, scale):
    """(scaled f16 gradient of w, overflow flag) for one rank, as the autograd computes them from the forward values."""
    with np.errstate(all="ignore"):                      # a faulty simulated run may carry NaN weights
        pred = (x.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)
        loss = np.float16(np.mean((pred.astype(np.float32) - y.astype(np.float32)) ** 2))
    g = ComputationGraph()
    g.register_tensor("x", x.copy(), False)
    g.register_tensor("y_true", y.copy(), False)
    g.register_tensor("w", w.copy(), True)
    g.tensors.update({"y_pred": pred, "loss": np.asarray(loss)})
    g.add_operation("matmul", "y_pred", ["x", "w"], {})
    g.add_operation("mse_loss", "loss", ["y_pred", "y_true"], {})
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")                  # numpy warns when an f16 product overflows to inf; that is the point
        g.backward("loss", scale=scale)
    return g.gradients["w"], g.overflow_detected, float(loss)


def simulate(ranks, steps=ddp_check.F16_STEPS, share_flag=True, halve=True, apply_overflowed_step=False, broadcast=True,
             handwritten_update=False, stale_gradient=False):
    """What every rank does over the whole run. Returns (final weights per rank, debug text per rank).

    The update is the built-in sgd, as in the tool's program: an overflow step skips it, and it computes
    param - lr * grad in float32 and rounds once to f16, as the kernel does.

    The faults a data-parallel implementation could have: share_flag=False (each rank reacts only to its own overflow),
    halve=False (the scale is not reduced after an overflow), apply_overflowed_step=True (the step is taken anyway, with
    the true gradient), broadcast=False (ranks keep their own starting weights).

    handwritten_update=True updates with `w = minus(w, mult(lr, w_grad))`, which an overflow does not skip: it runs on
    the zero w_grad the executor writes then. stale_gradient=True is the behaviour before v0.5.12, found by the first GPU run
    of this check: no gradient was written on an overflow, so that statement ran on the previous iteration's one."""
    batches = ddp_check.f16_batches(ranks, steps)
    start = ddp_check.f16_initial_weights(ranks)
    w = [start[0].copy() if broadcast else start[r].copy() for r in range(ranks)]
    scale = [ddp_check.F16_SCALE] * ranks
    lr32, lr16 = np.float32(ddp_check.F16_LR), np.float16(ddp_check.F16_LR)
    stale = [None] * ranks                               # the w_grad each rank's GPU still holds
    logs = [[] for _ in range(ranks)]
    for t in range(steps):
        res = [local_gradient(*batches[(r, t)], w[r], scale[r]) for r in range(ranks)]
        with np.errstate(all="ignore"):
            avg = (sum(g.astype(np.float32) for g, _, _ in res) / ranks).astype(np.float16)     # what dist.average_gradients sends back
        any_overflow = any(o for _, o, _ in res)
        for r in range(ranks):
            flag = any_overflow if share_flag else res[r][1]
            used = scale[r]
            if flag:
                new = max(used / 2.0, 1.0) if halve else used
                logs[r].append(f"[DEBUG] [COMPILER] for loop iter {t + 1}: overflow detected \u2014 "
                               f"scale {used} -> {new}, skipping optimizer step")
                scale[r] = new
            logs[r].append(f"[DEBUG] [COMPILER] for loop iter {t + 1}: loss={res[r][2]:.6f} (scale={used})")
            if not flag:
                with np.errstate(all="ignore"):
                    grad = (avg / used).astype(np.float16)                                       # the executor unscales in f16
                    if handwritten_update:
                        w[r] = (w[r] - (lr16 * grad).astype(np.float16)).astype(np.float16)
                    else:
                        w[r] = (w[r].astype(np.float32) - lr32 * grad.astype(np.float32)).astype(np.float16)
                stale[r] = grad
            elif handwritten_update and stale_gradient and stale[r] is not None:
                w[r] = (w[r] - (lr16 * stale[r]).astype(np.float16)).astype(np.float16)           # runs on the old w_grad
            elif apply_overflowed_step:
                exact = np.mean([(2.0 / ddp_check.F16_ROWS) * batches[(q, t)][0].astype(np.float64).T
                                 @ (batches[(q, t)][0].astype(np.float64) @ w[r].astype(np.float64)
                                    - batches[(q, t)][1].astype(np.float64)) for q in range(ranks)], axis=0)
                w[r] = (w[r].astype(np.float64) - float(lr32) * exact).astype(np.float16)
    return w, ["\n".join(lines) + "\n" for lines in logs]


def simulated_run(root, *, calls=None, fail=False, drift=False, no_output=False, empty_logs=False, **faults):
    """A stand-in for `python3 tensorlang.py --ddp --nproc N --debug program.tl` that replays the run in NumPy."""
    root = Path(root)

    def run(cmd, cwd=None, env=None, capture_output=None, text=None):
        args = cmd[2:]
        if calls is not None:
            calls.append((args, dict(env or {})))
        if fail:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom from the simulated run")
        n = int(args[args.index("--nproc") + 1])
        program = Path(args[-1])
        finals, logs = simulate(n, **faults)
        if drift:
            finals[-1] = (finals[-1].astype(np.float32) + np.float32(0.01)).astype(np.float16)
        if not no_output:
            for r in range(n):
                out = root / "cache" / program / f"ws{n}" / f"rank{r}"
                out.mkdir(parents=True, exist_ok=True)
                np.save(out / "w_final.npy", finals[r])
        (root / "cache" / "ddp_logs").mkdir(parents=True, exist_ok=True)
        for r in range(1, n):
            (root / "cache" / "ddp_logs" / f"rank{r}.log").write_text("" if empty_logs else logs[r])
        return subprocess.CompletedProcess(cmd, 0, stdout="" if empty_logs else logs[0], stderr="")

    return run


# ----------------------------------------------------------------------------------------------------------------

class DataTests(unittest.TestCase):
    def test_the_batches_are_deterministic_float16_of_the_declared_shapes(self):
        a, b = ddp_check.f16_batches(2), ddp_check.f16_batches(2)
        self.assertEqual(set(a), {(r, t) for r in range(2) for t in range(ddp_check.F16_STEPS)})
        for key, (x, y) in a.items():
            self.assertEqual((x.dtype, y.dtype), (np.float16, np.float16))
            self.assertEqual((x.shape, y.shape), ((ddp_check.F16_ROWS, ddp_check.F16_DIM), (ddp_check.F16_ROWS, 1)))
            np.testing.assert_array_equal(x, b[key][0])
            np.testing.assert_array_equal(y, b[key][1])

    def test_only_the_bad_rank_at_the_bad_step_has_a_large_batch(self):
        for ranks in (2, 4):
            for (rank, step), (x, y) in ddp_check.f16_batches(ranks).items():
                bad = (rank, step) == (ddp_check.F16_BAD_RANK, ddp_check.F16_BAD_STEP)
                self.assertEqual(float(x.min()) >= 30.0, bad, (rank, step))
                self.assertEqual(float(x.max()) <= 2.0, not bad, (rank, step))

    def test_the_starting_weights_differ_on_every_rank_but_the_first(self):
        w = ddp_check.f16_initial_weights(3)
        np.testing.assert_array_equal(w[0], np.full((2, 1), 0.5, np.float16))
        self.assertTrue(all(not np.array_equal(w[r], w[0]) for r in (1, 2)))

    def test_one_rank_is_not_enough(self):
        with self.assertRaises(ValueError):
            ddp_check.f16_batches(1)

    def test_the_program_goes_through_the_real_parser_and_type_checker(self):
        from lark import Lark
        from tensorlang.ast_builder import build_ast
        from tensorlang.type_checker import type_checker
        text = ddp_check.f16_program_text("build/x/w2")
        self.assertTrue(text.startswith("# loss_scale: dynamic 64 1000\n"))
        self.assertIn('load("build/x/w2/x_{rank}_{step}.npy")', text)
        self.assertIn("sgd(w, w_grad, 0.01)", text)
        parser = Lark((ROOT / "tensorlang.lark").read_text(), start="program", parser="lalr", propagate_positions=True)
        code = text.split("\n", 1)[1]                    # the pragma line is removed by the compiler before parsing
        ast, _, _ = build_ast(parser.parse(code), False, False, source_code=code)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            ok, env = type_checker(ast, {})
        self.assertTrue(ok, out.getvalue())
        self.assertEqual(env["w"]["dtype"], "f16")
        self.assertEqual(tuple(env["x"]["shape"]), (4, 2))

    def test_write_problem_lays_out_every_file_the_program_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            prog = ddp_check.write_f16_problem(tmp, 2)
            self.assertEqual(prog, Path("build/ddp_check_f16/w2.tl"))
            data = Path(tmp) / "build" / "ddp_check_f16" / "w2"
            names = sorted(p.name for p in data.iterdir())
            self.assertEqual(len(names), 2 * (2 * ddp_check.F16_STEPS + 1))             # x and y per rank and step, w per rank
            self.assertIn("x_1_2.npy", names)
            self.assertIn("w_1.npy", names)
            self.assertEqual(np.load(data / "x_1_2.npy").dtype, np.float16)


class RealAutogradFactsTests(unittest.TestCase):
    """The scenario only means something if exactly one (rank, step) overflows. Checked with the real autograd, at the
    scale the run has at that step, for 2 and 4 ranks."""

    def test_only_the_bad_batch_overflows_and_ordinary_ones_are_far_from_the_limit(self):
        for ranks in (2, 4):
            w, _ = simulate(ranks)
            batches = ddp_check.f16_batches(ranks)
            for (rank, step), (x, y) in batches.items():
                scale = ddp_check.F16_SCALE if step <= ddp_check.F16_BAD_STEP else ddp_check.F16_SCALE / 2
                grad, overflow, _ = local_gradient(x, y, np.full((2, 1), 0.5, np.float16), scale)
                bad = (rank, step) == (ddp_check.F16_BAD_RANK, ddp_check.F16_BAD_STEP)
                self.assertEqual(overflow, bad, f"ranks={ranks} rank={rank} step={step}")
                if not bad:
                    self.assertLess(float(np.abs(grad).max()), F16_MAX / 100)

    def test_the_bad_batch_is_well_over_the_limit_not_just_over_it(self):
        x, y = ddp_check.f16_batches(2)[(ddp_check.F16_BAD_RANK, ddp_check.F16_BAD_STEP)]
        w = np.full((2, 1), 0.5)
        unscaled = (2.0 / ddp_check.F16_ROWS) * x.astype(np.float64).T @ (x.astype(np.float64) @ w - y.astype(np.float64))
        self.assertGreater(float(np.abs(unscaled).max()) * ddp_check.F16_SCALE, 2 * F16_MAX)

    def test_the_run_has_exactly_one_overflow_event_and_the_scale_schedule_the_tool_expects(self):
        for ranks in (2, 4):
            _, logs = simulate(ranks)
            for r in range(ranks):
                events, scales = ddp_check.parse_overflow_log(logs[r])
                self.assertEqual(events, [(ddp_check.F16_BAD_STEP + 1, 64.0, 32.0)], f"ranks={ranks} rank={r}")
                self.assertEqual(scales, {1: 64.0, 2: 64.0, 3: 64.0, 4: 32.0, 5: 32.0, 6: 32.0})


class ExpectationTests(unittest.TestCase):
    def test_skipping_the_step_or_not_changes_the_weights_by_far_more_than_the_tolerance(self):
        for ranks in (2, 4):
            gap = ddp_check.rel_diff(ddp_check.f16_expected(ranks, skip_bad=True), ddp_check.f16_expected(ranks, skip_bad=False))
            self.assertGreater(gap, 100 * ddp_check.TOL_F16)

    def test_the_float64_expectation_is_close_to_the_f16_run_with_room_to_spare(self):
        for ranks in (2, 4):
            finals, _ = simulate(ranks)
            worst = max(ddp_check.rel_diff(f, ddp_check.f16_expected(ranks)) for f in finals)
            self.assertLess(worst, ddp_check.TOL_F16 / 5, f"ranks={ranks}: f16 rounding is {worst:.2e}")

    def test_the_expectation_is_the_mean_gradient_step_by_step(self):
        ranks = 2
        batches = ddp_check.f16_batches(ranks)
        w = ddp_check.f16_initial_weights(ranks)[0].astype(np.float64)
        lr = ddp_check.F16_LR
        for t in range(ddp_check.F16_STEPS):
            if t == ddp_check.F16_BAD_STEP:
                continue
            g = np.zeros_like(w)
            for r in range(ranks):
                x, y = (a.astype(np.float64) for a in batches[(r, t)])
                g += 0.5 * x.T @ (x @ w - y) / ranks            # 2/4 = 0.5
            w = w - lr * g
        np.testing.assert_allclose(ddp_check.f16_expected(ranks), w, rtol=1e-12)


class ExecutorPremiseTests(unittest.TestCase):
    """The scenario skips a step by relying on how the executor treats an overflow. Pin that, so that a change shows up here."""

    def test_the_program_updates_with_a_builtin_optimizer_not_a_handwritten_rule(self):
        text = ddp_check.f16_program_text("d")
        self.assertIn("sgd(", text)
        self.assertNotIn("minus(", text)

    def test_the_executor_skips_optimizer_nodes_on_overflow_and_only_those(self):
        from tensorlang.constants import OPTIMIZER_NAMES
        self.assertIn("sgd", OPTIMIZER_NAMES)
        self.assertNotIn("minus", OPTIMIZER_NAMES)
        src = (ROOT / "tensorlang" / "execution.py").read_text()
        self.assertIn('if _is_opt and getattr(self, "_skip_optimizer", False):', src)

    def test_a_handwritten_update_no_longer_moves_the_weights_at_an_overflow_step(self):
        """The failure the first GPU run showed: the final weights were 1.59e-2 from the float64 run that skips the step, and
        one extra update with the previous iteration's gradient reproduces it (1.586e-2 here); f16 rounding alone is 5e-4."""
        ranks = 2
        fixed, _ = simulate(ranks, handwritten_update=True)
        self.assertLess(max(ddp_check.rel_diff(f, ddp_check.f16_expected(ranks)) for f in fixed), ddp_check.TOL_F16 / 5)
        finals, _ = simulate(ranks, handwritten_update=True, stale_gradient=True)
        diff = max(ddp_check.rel_diff(f, ddp_check.f16_expected(ranks)) for f in finals)
        self.assertGreater(diff, 1.4e-2)
        self.assertLess(diff, 1.8e-2)
        proper, _ = simulate(ranks)
        self.assertLess(max(ddp_check.rel_diff(f, ddp_check.f16_expected(ranks)) for f in proper), ddp_check.TOL_F16 / 5)
        # and the ranks still agree with each other: this is a flaw of the update rule, not of the exchange
        self.assertTrue(all(f.tobytes() == finals[0].tobytes() for f in finals))


class LogParsingTests(unittest.TestCase):
    def test_the_lines_the_executor_prints_are_read(self):
        text = ("[DEBUG] [COMPILER] for loop iter 2: loss=0.230200 (scale=64.0)\n"
                "[DEBUG] [COMPILER] for loop iter 3: overflow detected \u2014 scale 64.0 -> 32.0, skipping optimizer step\n"
                "[DEBUG] [COMPILER] for loop iter 3: loss=1213.000000 (scale=64.0)\n"
                "[DEBUG] [COMPILER] for loop iter 4: loss=0.1 (scale=32.0)\n")
        events, scales = ddp_check.parse_overflow_log(text)
        self.assertEqual(events, [(3, 64.0, 32.0)])
        self.assertEqual(scales, {2: 64.0, 3: 64.0, 4: 32.0})

    def test_other_output_and_other_sites_are_ignored(self):
        events, scales = ddp_check.parse_overflow_log(
            "[COMPILER] Overflow detected \u2014 scale 64.0 -> 32.0, skipping optimizer step\n"        # the top-level site
            "[AUTOGRAD] *** OVERFLOW DETECTED ***\nsome other line\n")
        self.assertEqual((events, scales), ([], {}))

    def test_a_scale_in_exponent_form_is_read(self):
        events, _ = ddp_check.parse_overflow_log("iter x for loop iter 7: overflow detected \u2014 scale 1.6384e+04 -> 8192.0, skipping")
        self.assertEqual(events, [(7, 16384.0, 8192.0)])

    def test_the_messages_the_tool_reads_still_exist_in_the_executor(self):
        """If the executor's wording changes, this fails here instead of the tool silently reading nothing."""
        src = (ROOT / "tensorlang" / "execution.py").read_text()
        self.assertIn('f"[COMPILER] for loop iter {i + 1}: overflow detected \u2014 "', src)
        self.assertIn('f"scale {old_scale} -> {self._current_scale}, skipping optimizer step"', src)
        self.assertIn('f"loss={float(np.asarray(loss_val).reshape(-1)[0]):.6f} "', src)
        self.assertIn('f"(scale={scale})"', src)


class CheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def results(self, ranks=2, same_gpu=False, **run_kwargs):
        run = simulated_run(self.root, **run_kwargs)
        return {label: (ok, detail) for label, ok, detail, info in ddp_check.check_f16_overflow(self.root, ranks, same_gpu, run=run)}

    def failed(self, results):
        return sorted(label for label, (ok, _) in results.items() if not ok)

    def test_a_correct_run_passes_every_check(self):
        for ranks in (2, 4):
            with self.subTest(ranks=ranks):
                res = self.results(ranks=ranks)
                self.assertEqual(self.failed(res), [])
                self.assertEqual(sorted(res), ["overflow seen by all", "ranks identical", "scale agreed",
                                               "scenario discriminates", "skipped step skipped", "weights finite and moved"])

    def test_a_flag_that_is_not_shared_is_caught_by_the_checks_that_name_it(self):
        res = self.results(share_flag=False)
        self.assertIn("overflow seen by all", self.failed(res))
        self.assertIn("ranks identical", self.failed(res))
        self.assertIn("weights finite and moved", self.failed(res))                 # rank 0 averaged an inf into its weights
        self.assertIn("rank 0", res["overflow seen by all"][1])

    def test_a_scale_that_is_not_halved_is_caught(self):
        res = self.results(halve=False)
        self.assertIn("overflow seen by all", self.failed(res))
        self.assertIn("scale agreed", self.failed(res))

    def test_an_overflowed_step_that_is_applied_anyway_is_caught_by_the_weights(self):
        res = self.results(apply_overflowed_step=True)
        self.assertEqual(self.failed(res), ["skipped step skipped"])

    def test_ranks_that_drift_apart_are_caught(self):
        res = self.results(drift=True)
        self.assertIn("ranks identical", self.failed(res))

    def test_ranks_that_never_got_rank_0s_weights_are_caught_through_the_final_weights(self):
        res = self.results(broadcast=False)
        self.assertTrue(set(self.failed(res)) & {"ranks identical", "skipped step skipped"})

    def test_empty_debug_output_says_so_instead_of_blaming_the_run(self):
        res = self.results(empty_logs=True)
        self.assertIn("overflow seen by all", self.failed(res))
        self.assertIn("debug output was empty", res["overflow seen by all"][1])

    def test_a_failed_run_is_reported_with_its_output(self):
        res = self.results(fail=True)
        self.assertEqual(list(res), ["data-parallel run"])
        self.assertIn("boom from the simulated run", res["data-parallel run"][1])

    def test_a_run_that_wrote_nothing_is_reported(self):
        res = self.results(no_output=True)
        self.assertEqual(list(res), ["outputs"])

    def test_the_command_has_the_launcher_flags_and_debug_and_never_the_gpu_backward(self):
        calls = []
        base = {"PATH": "/usr/bin", "TENSORLANG_GPU_BACKWARD": "1"}
        run = simulated_run(self.root, calls=calls)
        ddp_check.check_f16_overflow(self.root, 2, True, run=run, base_env=base)
        (args, env), = calls
        self.assertEqual(args[:3], ["--ddp", "--nproc", "2"])
        self.assertIn("--ddp-same-gpu", args)
        self.assertIn("--debug", args)
        self.assertEqual(args[-1], "build/ddp_check_f16/w2.tl")
        self.assertNotIn("TENSORLANG_GPU_BACKWARD", env)

    def test_stale_logs_from_an_earlier_run_are_not_read(self):
        stale = self.root / "cache" / "ddp_logs"
        stale.mkdir(parents=True)
        (stale / "rank1.log").write_text("for loop iter 9: overflow detected \u2014 scale 8.0 -> 4.0\n")
        res = self.results(empty_logs=False)
        self.assertEqual(self.failed(res), [])


class MainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def main(self, *argv, **run_kwargs):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ddp_check.main(["--root", str(self.root), *argv], run=simulated_run(self.root, **run_kwargs))
        return code, out.getvalue(), err.getvalue()

    def test_the_model_runs_and_prints_one_line_per_check(self):
        code, out, _ = self.main("--model", "f16-overflow")
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("PASS"), 6)
        self.assertIn("f16 with dynamic loss scaling", out)
        self.assertIn("all checks passed", out)

    def test_a_fault_makes_the_exit_status_one(self):
        code, out, _ = self.main("--model", "f16-overflow", share_flag=False)
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out)

    def test_the_gpu_backward_is_refused_with_a_reason(self):
        code, _, err = self.main("--model", "f16-overflow", "--backward", "gpu")
        self.assertEqual(code, 2)
        self.assertIn("NumPy backward only", err)

    def test_the_default_backward_choice_runs_the_numpy_check_once(self):
        calls = []
        code, out, _ = self.main("--model", "f16-overflow", calls=calls)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)

    def test_one_rank_is_refused(self):
        code, _, err = self.main("--model", "f16-overflow", "--ranks", "1")
        self.assertEqual(code, 2)
        self.assertIn("at least 2 ranks", err)

    def test_the_build_directories_are_removed_unless_asked_to_keep_them(self):
        self.main("--model", "f16-overflow")
        self.assertFalse((self.root / "build" / "ddp_check_f16").exists())
        self.assertFalse((self.root / "cache" / "build" / "ddp_check_f16").exists())
        self.main("--model", "f16-overflow", "--keep")
        self.assertTrue((self.root / "build" / "ddp_check_f16").exists())

    def test_the_other_models_are_unaffected(self):
        self.assertEqual(ddp_check.TOL_DDP_VS_SINGLE, 1e-6)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            ddp_check.main(["--root", str(self.root), "--model", "mlp", "--backward", "numpy"],
                           run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="stub"))
        self.assertIn("single-process run", out.getvalue())
        self.assertNotIn("f16", out.getvalue())


if __name__ == "__main__":
    unittest.main()
