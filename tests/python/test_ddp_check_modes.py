"""Tests for the Adam and micro-GPT modes of tools/ddp_check.py (`--optimizer adam`, `--model gpt`).

As in test_ddp_check.py, the tool's own subject (a real GPU run) cannot be tested here, so these tests check everything
around it: the generated programs, the float64 references, the data layout, and that the comparison logic passes a correct
simulated run and catches each kind of data-parallel fault. No GPU is used.

    python3 -m unittest discover -s tests/python -v
"""
import copy
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("ddp_check", ROOT / "tools" / "ddp_check.py")
ddp_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ddp_check)

try:
    from lark import Lark
    from tensorlang import ast_builder, type_checker
    PARSER = Lark((ROOT / "tensorlang.lark").read_text(), start="program", parser="lalr", propagate_positions=True)
    PARSE_SKIP = None
except Exception as exc:                                    # noqa: BLE001 - no grammar or no lark: skip those tests only
    PARSE_SKIP = f"the TensorLang parser is not available ({exc})"

PLAIN_ENV = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
MG = ddp_check.micro_gpt()


def valid_tensorlang(src, rank, world):
    with mock.patch.dict(os.environ, {**PLAIN_ENV, "RANK": str(rank), "WORLD_SIZE": str(world)}, clear=True):
        ast, _, _ = ast_builder.build_ast(PARSER.parse(src), source_code=src)
    with redirect_stdout(io.StringIO()):
        ok, env = type_checker.type_checker(copy.deepcopy(ast), {}, world_size=world)
    return ok, env, ast


# ----------------------------------------------------------------------------------------------------------------
# The two-layer network with Adam
# ----------------------------------------------------------------------------------------------------------------

def adam_by_hand(x, y, w1, w2, steps, lr, b1=0.9, b2=0.999, eps=1e-8):
    """Adam written out plainly in float64, independent of the tool's own loop."""
    p = [np.asarray(w1, np.float64), np.asarray(w2, np.float64)]
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    m, v = [np.zeros_like(a) for a in p], [np.zeros_like(a) for a in p]
    for t in range(1, steps + 1):
        _, g1, g2 = ddp_check.loss_and_gradients(x, y, p[0], p[1])
        for i, g in enumerate((g1, g2)):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            p[i] = p[i] - lr * (m[i] / (1 - b1 ** t)) / (np.sqrt(v[i] / (1 - b2 ** t)) + eps)
    return p


class AdamReferenceTests(unittest.TestCase):
    def test_the_reference_is_plain_adam(self):
        x, y, w1, w2 = ddp_check.make_problem()
        got = ddp_check.reference_train(x, y, w1, w2, steps=5, lr=0.02, optimizer="adam")
        want = adam_by_hand(x, y, w1, w2, 5, 0.02)
        for a, b in zip(got, want):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)

    def test_sgd_is_still_the_default_and_differs_from_adam(self):
        x, y, w1, w2 = ddp_check.make_problem()
        default = ddp_check.reference_train(x, y, w1, w2)
        explicit = ddp_check.reference_train(x, y, w1, w2, optimizer="sgd")
        adam = ddp_check.reference_train(x, y, w1, w2, optimizer="adam")
        for a, b in zip(default, explicit):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(default[0], adam[0]))

    def test_the_first_adam_step_moves_each_weight_by_about_the_learning_rate(self):
        x, y, w1, w2 = ddp_check.make_problem()
        lr = 0.02
        after = ddp_check.reference_train(x, y, w1, w2, steps=1, lr=lr, optimizer="adam")[1]
        step = np.abs(after - np.asarray(w2, np.float64))
        self.assertTrue(np.all(np.abs(step - lr) < 1e-3 * lr), step.ravel())

    def test_the_program_uses_the_chosen_optimizer_for_both_weights_and_sgd_is_unchanged(self):
        adam = ddp_check.program_text("d", 8, 5, 0.02, "adam")
        self.assertIn("adam(w1, w1_grad, 0.02)", adam)
        self.assertIn("adam(w2, w2_grad, 0.02)", adam)
        self.assertNotIn("sgd(", adam)
        sgd = ddp_check.program_text("d", 8)
        self.assertIn(f"sgd(w1, w1_grad, {ddp_check.LR})", sgd)
        self.assertNotIn("adam(", sgd)
        self.assertEqual(sgd, ddp_check.program_text("d", 8, optimizer="sgd"))

    @unittest.skipIf(PARSE_SKIP, PARSE_SKIP)
    def test_the_adam_program_is_valid_tensorlang_for_every_rank(self):
        for rows, world in ((64, 1), (32, 2), (16, 4)):
            for rank in range(world):
                with self.subTest(rows=rows, world=world, rank=rank):
                    ok, env, _ = valid_tensorlang(ddp_check.program_text("build/ddp_check/dir", rows, 5, 0.02, "adam"), rank, world)
                    self.assertTrue(ok)
                    self.assertIn("w1_grad", env)

    def test_the_tolerance_table_has_an_entry_for_every_optimizer(self):
        for name in ddp_check.OPTIMIZERS:
            self.assertGreater(ddp_check.TOL_DDP_VS_SINGLE_BY_OPTIMIZER[name], 0)


def simulated_mlp_run(root, *, average=True, broadcast=True, calls=None):
    """A stand-in for `python3 tensorlang.py ...` that trains the two-layer network in float32 with the optimizer named in
    the program, as the real run would, with optional faults."""
    root = Path(root)

    def run(cmd, cwd=None, env=None, capture_output=None, text=None):
        args = cmd[2:]
        if calls is not None:
            calls.append(args)
        program = Path(args[-1])
        src = (root / program).read_text()
        opt = "adam" if "adam(" in src else "sgd"
        lr = float(re.search(r"%s\(w1, w1_grad, ([0-9.]+)\)" % opt, src).group(1))
        steps = int(re.search(r"range\((\d+)\)", src).group(1))
        directory = re.search(r'load\("([^"]+)/x_\{rank\}', src).group(1)
        ddp = "--ddp" in args
        n = int(args[args.index("--nproc") + 1]) if ddp else 1
        f = np.float32
        X = [np.load(root / directory / f"x_{r}.npy") for r in range(n)]
        Y = [np.load(root / directory / f"y_{r}.npy") for r in range(n)]
        W = [[np.load(root / directory / f"w1_{r}.npy"), np.load(root / directory / f"w2_{r}.npy")] for r in range(n)]
        if broadcast:
            W = [[w.copy() for w in W[0]] for _ in range(n)]
        m = [[np.zeros_like(w) for w in W[r]] for r in range(n)]
        v = [[np.zeros_like(w) for w in W[r]] for r in range(n)]
        for t in range(1, steps + 1):
            G = [ddp_check.loss_and_gradients(X[r].astype(np.float64), Y[r].astype(np.float64), W[r][0].astype(np.float64),
                                              W[r][1].astype(np.float64)) for r in range(n)]
            G = [[g[1].astype(f), g[2].astype(f)] for g in G]
            for r in range(n):
                for i in (0, 1):
                    g = (sum(G[q][i] for q in range(n)) / f(n)).astype(f) if average else G[r][i]
                    if opt == "sgd":
                        W[r][i] = (W[r][i] - f(lr) * g).astype(f)
                    else:
                        m[r][i] = (f(0.9) * m[r][i] + f(0.1) * g).astype(f)
                        v[r][i] = (f(0.999) * v[r][i] + f(0.001) * g * g).astype(f)
                        step = f(lr) * (m[r][i] / f(1 - 0.9 ** t)) / (np.sqrt(v[r][i] / f(1 - 0.999 ** t)) + f(1e-8))
                        W[r][i] = (W[r][i] - step).astype(f)
        base = root / "cache" / program
        outputs = [base / f"ws{n}" / f"rank{r}" for r in range(n)] if ddp else [base]
        for r, out in enumerate(outputs):
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "w1_final.npy", W[r][0])
            np.save(out / "w2_final.npy", W[r][1])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return run


class ToolTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_tool(self, argv, run):
        out = io.StringIO()
        with redirect_stdout(out):
            code = ddp_check.main(["--root", str(self.root), *argv], run=run)
        return code, out.getvalue()


class AdamCheckLogicTests(ToolTestCase):
    def test_a_correct_adam_run_passes_every_check_on_2_and_4_ranks(self):
        for ranks in (2, 4):
            with self.subTest(ranks=ranks):
                code, out = self.run_tool(["--optimizer", "adam", "--ranks", str(ranks), "--backward", "numpy"],
                                          simulated_mlp_run(self.root))
                self.assertEqual(code, 0, out)
                self.assertIn("numpy backward, adam", out)
                for label in ("ranks identical", "ddp vs single", "weights moved"):
                    self.assertRegex(out, rf"PASS\s+{label}")

    def test_missing_gradient_averaging_is_caught_under_adam(self):
        code, out = self.run_tool(["--optimizer", "adam", "--backward", "numpy"], simulated_mlp_run(self.root, average=False))
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL\s+ddp vs single")

    def test_a_missing_parameter_broadcast_is_caught_under_adam(self):
        code, out = self.run_tool(["--optimizer", "adam", "--backward", "numpy"], simulated_mlp_run(self.root, broadcast=False))
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL\s+(ddp vs single|ranks identical)")

    def test_both_runs_sgd_then_adam_and_only_adam_is_named_in_its_header(self):
        calls = []
        code, out = self.run_tool(["--optimizer", "both", "--backward", "numpy"], simulated_mlp_run(self.root, calls=calls))
        self.assertEqual(code, 0, out)
        self.assertIn("== 2 rank(s), numpy backward ==", out)
        self.assertIn("== 2 rank(s), numpy backward, adam ==", out)
        self.assertEqual(len(calls), 4)                                            # a single and a ddp run, twice

    def test_the_default_is_sgd_and_the_header_is_unchanged(self):
        code, out = self.run_tool(["--backward", "numpy"], simulated_mlp_run(self.root))
        self.assertEqual(code, 0, out)
        self.assertNotIn("adam", out)

    def test_tol_overrides_the_comparison_tolerance(self):
        code, out = self.run_tool(["--optimizer", "adam", "--backward", "numpy", "--tol", "1e-12"], simulated_mlp_run(self.root))
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL\s+ddp vs single")
        self.assertIn("tolerance 1e-12", out)


# ----------------------------------------------------------------------------------------------------------------
# The micro-GPT
# ----------------------------------------------------------------------------------------------------------------

class GptProgramTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.programs, self.cfg, self.params, self.seqs = ddp_check.write_gpt_problem(self.root, 2)
        self.grad = (self.root / self.programs["gpt_grad"]).read_text()
        self.train = (self.root / self.programs["gpt_train"]).read_text()

    def test_every_parameter_and_the_tokens_are_loaded_per_rank_and_the_mask_is_shared(self):
        for text in (self.grad, self.train):
            self.assertEqual(text.count("_{rank}.npy"), len(self.params) + 2)       # parameters, idx and targets
            self.assertIn('load("build/ddp_check/gpt/mask.npy")', text)
            self.assertIn('let idx: Tensor[f32, (6,)] = load("build/ddp_check/gpt/idx_{rank}.npy")', text)
            self.assertIn('let targets: Tensor[f32, (6,)] = load("build/ddp_check/gpt/targets_{rank}.npy")', text)
            self.assertEqual(len(re.findall(r"\) with grad$", text, flags=re.M)), len(self.params))

    def test_the_gradient_program_is_one_step_without_an_optimizer_and_saves_nothing(self):
        self.assertIn("for step in range(1)", self.grad)
        self.assertNotIn("adam(", self.grad)
        self.assertNotIn("save(", self.grad)

    def test_the_training_program_runs_adam_saves_the_loss_in_the_loop_and_the_parameters_after_it(self):
        self.assertIn("for step in range(5)", self.train)
        self.assertEqual(self.train.count("adam("), len(self.params))
        self.assertEqual(self.train.count('save(loss, "loss_final.npy")'), 1)
        loop_end = self.train.index("\n}\n")
        self.assertLess(self.train.index('save(loss, "loss_final.npy")'), loop_end)
        self.assertLess(self.train.index("backward(loss)"), self.train.index('save(loss, "loss_final.npy")'))
        after = self.train[loop_end:]
        for name in self.params:
            self.assertIn(f'save({name}, "{name}_final.npy")', after)

    def test_saves_can_be_left_out_for_benchmarks(self):
        text = (ddp_check.micro_gpt().build(self.params, self.seqs[0][0], self.seqs[0][1], ddp_check.gpt_config(3),
                                            "build/ddp_check/gpt", None, True))
        bare = ddp_check.gpt_shard_program(text, "build/ddp_check/gpt", self.params, True, saves=False)
        self.assertNotIn("save(", bare)
        self.assertIn("adam(", bare)
        self.assertIn("_{rank}.npy", bare)

    def test_a_generator_output_the_rewrite_does_not_recognise_is_refused(self):
        with self.assertRaises(ValueError):
            ddp_check.gpt_shard_program("let x = 1\n", "build/ddp_check/gpt", self.params, False)

    @unittest.skipIf(PARSE_SKIP, PARSE_SKIP)
    def test_both_programs_are_valid_tensorlang_for_every_rank(self):
        for world in (1, 2, 4):
            for rank in range(world):
                for name, src in (("gpt_grad", self.grad), ("gpt_train", self.train)):
                    with self.subTest(program=name, world=world, rank=rank):
                        ok, env, _ = valid_tensorlang(src, rank, world)
                        self.assertTrue(ok)
                        self.assertIn("wte", env)
                        self.assertIn("loss", env)
                        # the type checker's env holds `<name>_grad` only where something uses it: the optimizer does
                        self.assertEqual("wte_grad" in env, name == "gpt_train")


class GptFilesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.programs, self.cfg, self.params, self.seqs = ddp_check.write_gpt_problem(self.root, 3)
        self.data = self.root / "build" / "ddp_check" / "gpt"

    def test_rank_0_starts_from_the_generators_weights_and_the_others_start_apart(self):
        for name, value in self.params.items():
            np.testing.assert_array_equal(np.load(self.data / f"{name}_0.npy"), value)
            for rank in (1, 2):
                self.assertFalse(np.array_equal(np.load(self.data / f"{name}_{rank}.npy"), value), f"{name} rank {rank}")

    def test_every_rank_has_its_own_sequence_of_the_same_length(self):
        tokens = [np.load(self.data / f"idx_{r}.npy") for r in range(3)]
        targets = [np.load(self.data / f"targets_{r}.npy") for r in range(3)]
        self.assertEqual({t.shape for t in tokens + targets}, {(self.cfg.seq,)})
        self.assertEqual({t.dtype for t in tokens + targets}, {np.dtype(np.float32)})
        self.assertEqual(len({t.tobytes() for t in tokens}), 3)
        for tok, tgt in zip(tokens, targets):
            self.assertTrue(np.all((tok >= 0) & (tok < self.cfg.vocab)))
            self.assertTrue(np.all((tgt >= 0) & (tgt < self.cfg.vocab)))

    def test_the_causal_mask_is_zero_on_and_below_the_diagonal_and_very_negative_above(self):
        mask = np.load(self.data / "mask.npy")
        T = self.cfg.seq
        self.assertEqual(mask.shape, (T, T))
        self.assertTrue(np.all(mask[np.tril_indices(T)] == 0))
        self.assertTrue(np.all(mask[np.triu_indices(T, 1)] < -1e8))

    def test_the_program_paths_are_relative_to_the_root(self):
        for path in self.programs.values():
            self.assertFalse(Path(path).is_absolute())
            self.assertTrue((self.root / path).exists())

    def test_old_files_are_replaced(self):
        stale = self.data / "stale.npy"
        np.save(stale, np.zeros(1))
        ddp_check.write_gpt_problem(self.root, 2)
        self.assertFalse(stale.exists())


class GptReferenceTests(unittest.TestCase):
    def test_with_one_sequence_it_is_the_generators_own_gradient(self):
        cfg = ddp_check.gpt_config(1)
        params = MG.make_params(cfg)
        seqs = ddp_check.gpt_sequences(cfg, 1)
        first, losses, _ = ddp_check.gpt_reference(MG, cfg, params, seqs, 1)
        P = {k: v.astype(np.float64) for k, v in params.items()}
        loss, grads = MG.fwd_bwd(P, seqs[0][0], seqs[0][1], cfg.layers, 1.0 / np.sqrt(cfg.dim))
        for name in params:
            np.testing.assert_array_equal(first[name], grads[name])
        self.assertEqual(losses, [[loss]])

    def test_the_first_step_gradient_is_the_mean_of_the_per_sequence_gradients(self):
        cfg = ddp_check.gpt_config(1)
        params = MG.make_params(cfg)
        seqs = ddp_check.gpt_sequences(cfg, 3)
        first, _, _ = ddp_check.gpt_reference(MG, cfg, params, seqs, 1)
        P = {k: v.astype(np.float64) for k, v in params.items()}
        per = [MG.fwd_bwd(P, tok, tgt, cfg.layers, 1.0 / np.sqrt(cfg.dim))[1] for tok, tgt in seqs]
        for name in params:
            np.testing.assert_allclose(first[name], sum(g[name] for g in per) / 3, rtol=1e-12, atol=1e-15)
        self.assertFalse(np.allclose(per[0]["wte"], per[1]["wte"]))              # so the mean is not just one of them

    def test_losses_are_recorded_per_step_and_per_rank_and_training_lowers_them(self):
        cfg = ddp_check.gpt_config(5)
        params = MG.make_params(cfg)
        _, losses, final = ddp_check.gpt_reference(MG, cfg, params, ddp_check.gpt_sequences(cfg, 2), 5)
        self.assertEqual((len(losses), len(losses[0])), (5, 2))
        self.assertLess(np.mean(losses[-1]), np.mean(losses[0]))
        self.assertFalse(np.allclose(final["w_out"], params["w_out"]))


class DescribeMissingTests(unittest.TestCase):
    def test_it_lists_the_directory_where_the_file_should_have_been(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "wte.npy").write_bytes(b"x")
            text = ddp_check.describe_missing(Path(d) / "wte_grad.npy")
            self.assertIn("holds: wte.npy", text)
            self.assertNotIn("does not exist", text)

    def test_an_empty_directory_is_said_to_be_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("(empty)", ddp_check.describe_missing(Path(d) / "x.npy"))

    def test_a_missing_directory_falls_back_to_the_nearest_one_that_exists(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "something.npy").write_bytes(b"x")
            text = ddp_check.describe_missing(Path(d) / "rank0" / "deeper" / "wte_grad.npy")
            self.assertIn("does not exist", text)
            self.assertIn("something.npy", text)

    def test_a_long_listing_is_cut(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(50):
                (Path(d) / f"f{i:02d}.npy").write_bytes(b"x")
            text = ddp_check.describe_missing(Path(d) / "x.npy", limit=5)
            self.assertIn("(50 entries)", text)
            self.assertNotIn("f10.npy", text)


def simulated_gpt_run(root, *, average=True, broadcast=True, calls=None, fail=None, cache_layers_only=True):
    """A stand-in for `python3 tensorlang.py ...` that trains the micro-GPT in float32 with averaged gradients."""
    root = Path(root)

    def run(cmd, cwd=None, env=None, capture_output=None, text=None):
        args = cmd[2:]
        if calls is not None:
            calls.append(args)
        program = Path(args[-1])
        if fail == program.stem:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom from the simulated run")
        src = (root / program).read_text()
        adam = "adam(" in src
        steps = int(re.search(r"range\((\d+)\)", src).group(1))
        wdir = re.search(r'load\("([^"]+)/wte_\{rank\}', src).group(1)
        names = re.findall(r'^let (\w+): Tensor\[f32, [^\]]*\] = load\("[^"]+_\{rank\}\.npy"\) with grad', src, flags=re.M)
        n = int(args[args.index("--nproc") + 1])
        cfg = ddp_check.gpt_config(steps)
        P = [{k: np.load(root / wdir / f"{k}_{r}.npy") for k in names} for r in range(n)]
        if broadcast:
            P = [{k: v.copy() for k, v in P[0].items()} for _ in range(n)]
        seqs = [(np.load(root / wdir / f"idx_{r}.npy"), np.load(root / wdir / f"targets_{r}.npy")) for r in range(n)]
        M = [{k: np.zeros_like(v) for k, v in P[r].items()} for r in range(n)]
        V = [{k: np.zeros_like(v) for k, v in P[r].items()} for r in range(n)]
        f = np.float32
        scale = 1 / np.sqrt(cfg.dim)
        last_loss, grads = [0.0] * n, None
        for t in range(1, steps + 1):
            outs = [MG.fwd_bwd(P[r], *seqs[r], cfg.layers, scale) for r in range(n)]
            last_loss = [o[0] for o in outs]
            G = [{k: o[1][k].astype(f) for k in names} for o in outs]
            avg = {k: (sum(g[k] for g in G) / f(n)).astype(f) for k in names}
            grads = [G[r] if not average else avg for r in range(n)]
            if not adam:
                break
            for r in range(n):
                for k in names:
                    g = grads[r][k]
                    M[r][k] = (f(0.9) * M[r][k] + f(0.1) * g).astype(f)
                    V[r][k] = (f(0.999) * V[r][k] + f(0.001) * g * g).astype(f)
                    step = f(cfg.lr) * (M[r][k] / f(1 - 0.9 ** t)) / (np.sqrt(V[r][k] / f(1 - 0.999 ** t)) + f(1e-8))
                    P[r][k] = (P[r][k] - step).astype(f)
        base = root / "cache" / program
        for r in range(n):
            out = base / f"ws{n}" / f"rank{r}"
            out.mkdir(parents=True, exist_ok=True)
            if adam:
                for k in names:
                    np.save(out / f"{k}_final.npy", P[r][k])
                np.save(out / "loss_final.npy", np.float32(last_loss[r]))
            elif "--cache-layers" in args or not cache_layers_only:
                for k in names:
                    np.save(out / f"{k}_grad.npy", grads[r][k])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return run


class GptCheckLogicTests(ToolTestCase):
    def tool(self, run, *extra):
        return self.run_tool(["--model", "gpt", "--backward", "numpy", *extra], run)

    def test_a_correct_run_passes_every_check_on_2_and_4_ranks(self):
        for ranks in (2, 4):
            with self.subTest(ranks=ranks):
                code, out = self.tool(simulated_gpt_run(self.root), "--ranks", str(ranks))
                self.assertEqual(code, 0, out)
                self.assertIn("micro-GPT with Adam", out)
                for label in ("gradients identical", "gradients vs float64", "ranks identical", "loss vs float64",
                              "weights moved"):
                    self.assertRegex(out, rf"PASS\s+{label}")
                self.assertIn("not compared (gradient zero in theory): l0_bk, l1_bk", out)

    def test_missing_gradient_averaging_is_caught(self):
        code, out = self.tool(simulated_gpt_run(self.root, average=False))
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL\s+gradients identical")
        self.assertRegex(out, r"FAIL\s+gradients vs float64")
        self.assertRegex(out, r"FAIL\s+ranks identical")

    def test_a_missing_parameter_broadcast_is_caught_by_the_comparison_with_float64(self):
        code, out = self.tool(simulated_gpt_run(self.root, broadcast=False))
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL\s+gradients vs float64")                    # averaged, but at different weights
        self.assertRegex(out, r"FAIL\s+ranks identical")

    def test_only_the_gradient_program_asks_for_layer_caching(self):
        calls = []
        code, out = self.tool(simulated_gpt_run(self.root, calls=calls))
        self.assertEqual(code, 0, out)
        by_program = {Path(args[-1]).stem: args for args in calls}
        self.assertIn("--cache-layers", by_program["gpt_grad"])
        self.assertNotIn("--cache-layers", by_program["gpt_train"])
        self.assertEqual(by_program["gpt_grad"][:3], ["--ddp", "--nproc", "2"])

    def test_without_cache_layers_the_gradients_are_missing_and_the_failure_says_what_is_on_disk(self):
        def run(cmd, **kwargs):                                                 # a runtime that ignores --cache-layers
            return simulated_gpt_run(self.root, cache_layers_only=True)([*cmd[:2], *[a for a in cmd[2:] if a != "--cache-layers"]], **kwargs)
        code, out = self.tool(run)
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL\s+outputs")
        self.assertIn("did not write", out)
        self.assertIn("holds:", out)
        self.assertIn("--cache-layers", out)

    def test_a_failing_program_is_reported_with_its_output_and_the_other_program_name(self):
        for program in ("gpt_grad", "gpt_train"):
            with self.subTest(program=program):
                code, out = self.tool(simulated_gpt_run(self.root, fail=program))
                self.assertEqual(code, 1)
                self.assertRegex(out, rf"FAIL\s+{program} run")
                self.assertIn("boom from the simulated run", out)

    def test_the_ranks_option_and_same_gpu_flag_reach_the_launcher(self):
        calls = []
        self.tool(simulated_gpt_run(self.root, calls=calls), "--ranks", "4", "--same-gpu")
        for args in calls:
            self.assertEqual(args[:4], ["--ddp", "--nproc", "4", "--ddp-same-gpu"])

    def test_stale_outputs_are_removed_and_files_are_cleaned_up_unless_kept(self):
        stale = self.root / "cache" / "build" / "ddp_check" / "gpt_grad.tl" / "ws2" / "rank0"
        stale.mkdir(parents=True)
        np.save(stale / "wte_grad.npy", np.zeros(1))
        seen = []
        inner = simulated_gpt_run(self.root)

        def run(cmd, **kwargs):
            seen.append((stale / "wte_grad.npy").exists())
            return inner(cmd, **kwargs)

        self.tool(run)
        self.assertEqual(seen[0], False)
        self.assertFalse((self.root / "build" / "ddp_check").exists())
        self.tool(simulated_gpt_run(self.root), "--keep")
        self.assertTrue((self.root / "build" / "ddp_check").exists())

    def test_tol_sets_the_gradient_tolerance(self):
        code, out = self.tool(simulated_gpt_run(self.root), "--tol", "1e-12")
        self.assertEqual(code, 1)
        self.assertRegex(out, r"FAIL\s+gradients vs float64")
        self.assertIn("tolerance 1e-12", out)

    def test_both_backward_modes_run_by_default(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = ddp_check.main(["--root", str(self.root), "--model", "gpt"], run=simulated_gpt_run(self.root))
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("numpy backward, micro-GPT", out.getvalue())
        self.assertIn("gpu backward, micro-GPT", out.getvalue())


if __name__ == "__main__":
    unittest.main()
