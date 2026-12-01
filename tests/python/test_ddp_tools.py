"""Tests for the measuring tools of the data-parallel work: tools/ddp_bench.py, tools/count_copies.py,
tools/pcie_bandwidth.py and tools/bench_dist.py.

What needs a GPU (the copies of a real run, the link speed of a real card) is replaced by fakes; what is arithmetic or
parsing is tested directly: step times, work ratios, the profiler line, copy classes and call sites, the layout of the
generated benchmark programs. bench_dist is also run for real, with two processes and real sockets, on a tiny model.

    python3 -m unittest discover -s tests/python -v
"""
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import bench_dist  # noqa: E402
import count_copies  # noqa: E402
import ddp_bench  # noqa: E402
import ddp_check  # noqa: E402
import pcie_bandwidth  # noqa: E402


def completed(stdout="", stderr="", code=0):
    return types.SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr)


def bench_args(**kw):
    base = dict(layers=1, dim=8, seq=4, vocab=8, ff_mult=2, steps=[2, 6], ranks=[2], repeats=1, no_independent=False,
                ddp_by_difference=False, same_gpu=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


PROFILE_LINE = ("[dist rank 0] 25 gradient exchanges of 3.47 MB: per exchange pack 1.80 ms, all_reduce 15.23 ms "
                "(fastest 10.52 ms), unpack 1.49 ms; step interval median {ms} ms (10th to 90th percentile 92.5 to 101.4)\n")


# ----------------------------------------------------------------------------------------------------------------
# ddp_bench
# ----------------------------------------------------------------------------------------------------------------

class ThreadEnvTests(unittest.TestCase):
    def test_threads_are_the_cores_divided_by_the_workers(self):
        with mock.patch.object(ddp_bench.os, "cpu_count", return_value=8):
            env = ddp_bench.thread_env({}, 2)
        self.assertEqual([env[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")], ["4", "4", "4"])

    def test_it_is_at_least_one_and_keeps_what_the_caller_set(self):
        with mock.patch.object(ddp_bench.os, "cpu_count", return_value=2):
            self.assertEqual(ddp_bench.thread_env({}, 8)["OMP_NUM_THREADS"], "1")
            env = ddp_bench.thread_env({"OMP_NUM_THREADS": "7", "FOO": "bar"}, 2)
        self.assertEqual((env["OMP_NUM_THREADS"], env["MKL_NUM_THREADS"], env["FOO"]), ("7", "1", "bar"))

    def test_the_callers_environment_is_not_modified(self):
        original = {"A": "1"}
        ddp_bench.thread_env(original, 2)
        self.assertEqual(original, {"A": "1"})


class ProfileLineTests(unittest.TestCase):
    def test_the_step_interval_of_rank_0_is_read(self):
        text = "noise\n" + PROFILE_LINE.format(ms="95.8") + PROFILE_LINE.format(ms="999.0").replace("rank 0", "rank 1")
        self.assertEqual(float(ddp_bench.INTERVAL.search(text).group(1)), 95.8)

    def test_a_line_without_an_interval_or_from_another_rank_does_not_match(self):
        self.assertIsNone(ddp_bench.INTERVAL.search("[dist rank 0] 2 gradient exchanges of 0.04 MB: per exchange pack 1 ms\n"))
        self.assertIsNone(ddp_bench.INTERVAL.search(PROFILE_LINE.format(ms="5.0").replace("rank 0", "rank 1")))


class ExecuteTests(unittest.TestCase):
    def test_it_returns_the_time_and_everything_printed(self):
        run = lambda *a, **k: completed("out\n", "err\n")  # noqa: E731
        elapsed, text = ddp_bench.execute(".", ["prog.tl"], {}, run)
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(text, "out\nerr\n")

    def test_a_failing_run_raises_with_the_end_of_its_output(self):
        run = lambda *a, **k: completed("x" * 3000 + "THE END", "", 3)  # noqa: E731
        with self.assertRaises(RuntimeError) as ctx:
            ddp_bench.execute(".", ["prog.tl"], {}, run)
        self.assertIn("exited with 3", str(ctx.exception))
        self.assertIn("THE END", str(ctx.exception))
        self.assertLess(len(str(ctx.exception)), 2000)

    def test_the_command_is_python_tensorlang_and_the_arguments(self):
        seen = []
        ddp_bench.execute("/somewhere", ["--ddp", "p.tl"], {"A": "1"}, lambda cmd, **kw: seen.append((cmd, kw)) or completed())
        cmd, kw = seen[0]
        self.assertEqual(cmd[1:], ["tensorlang.py", "--ddp", "p.tl"])
        self.assertEqual((kw["cwd"], kw["env"]), ("/somewhere", {"A": "1"}))


class DdpIntervalTests(unittest.TestCase):
    PROGRAMS = {("main", 2): Path("build/p2.tl"), ("main", 6): Path("build/p6.tl")}

    def interval(self, outputs, **kw):
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd[2:], kwargs["env"]))
            return completed(stderr=outputs[len(calls) - 1])

        result = ddp_bench.ddp_interval(".", self.PROGRAMS, {"BASE": "1"}, run, kw.get("workers", 2), kw.get("same_gpu", False),
                                        [2, 6], kw.get("repeats", 3))
        return result, calls

    def test_it_is_the_median_of_the_repeats_with_their_range_in_seconds(self):
        outputs = [PROFILE_LINE.format(ms=m) for m in ("500.0", "95.0", "97.0", "93.0")]      # the first is the warm-up
        (median, low, high), calls = self.interval(outputs)
        self.assertEqual((median, low, high), (0.095, 0.093, 0.097))
        self.assertEqual(len(calls), 4)

    def test_it_runs_the_long_program_with_the_profiler_on_and_the_launcher_flags(self):
        _, calls = self.interval([PROFILE_LINE.format(ms="10")] * 3, repeats=2, workers=4, same_gpu=True)
        for args, env in calls:
            self.assertEqual(args, ["--ddp", "--nproc", "4", "--ddp-same-gpu", "build/p6.tl"])
            self.assertEqual(env["TENSORLANG_DIST_PROFILE"], "1")
            self.assertEqual(env["BASE"], "1")

    def test_a_run_that_prints_no_interval_gives_none(self):
        result, _ = self.interval([PROFILE_LINE.format(ms="10"), "nothing useful here\n"], repeats=2)
        self.assertIsNone(result)


class PerStepTests(unittest.TestCase):
    def test_it_is_the_difference_of_a_long_and_a_short_run_over_the_steps(self):
        order = []

        def launch(steps):
            order.append(steps)
            return 0.5 + 0.02 * steps                       # fixed start-up 0.5 s, 20 ms per step

        median, low, high = ddp_bench.per_step(launch, [5, 25], 3)
        self.assertAlmostEqual(median, 0.02)
        self.assertAlmostEqual(low, 0.02)
        self.assertAlmostEqual(high, 0.02)
        self.assertEqual(order, [5, 25] + [5, 25] * 3)      # a warm-up of both programs, then alternating

    def test_start_up_noise_shows_in_the_range_and_the_median_resists_one_bad_repeat(self):
        times = iter([0, 0, 1.0, 2.0, 1.0, 2.0, 1.0, 5.0])  # warm-ups ignored; repeats: 1 s/20 steps three times, one outlier
        values = {"calls": 0}

        def launch(steps):
            return next(times)

        median, low, high = ddp_bench.per_step(launch, [5, 25], 3)
        self.assertAlmostEqual(median, 1.0 / 20)
        self.assertAlmostEqual(low, 1.0 / 20)
        self.assertAlmostEqual(high, 4.0 / 20)


class ReportTests(unittest.TestCase):
    def rows(self, source="interval"):
        return [dict(label="single", workers=1, t=(0.0614, 0.0594, 0.0652)),
                dict(label="independent", workers=2, t=(0.0768, 0.0753, 0.0791)),
                dict(label="ddp", workers=2, t=(0.0914, 0.0903, 0.1024), source=source)]

    def text(self, rows=None, nbytes=3_468_288):
        return "\n".join(ddp_bench.report(rows or self.rows(), nbytes))

    def test_ratio_efficiency_and_exchange_cost_are_computed_from_the_step_times(self):
        text = self.text()
        ddp = next(l for l in text.splitlines() if l.lstrip().startswith("ddp"))
        self.assertIn("91.4", ddp)
        self.assertIn("1.34x", ddp)                                  # 2 * 61.4 / 91.4
        self.assertIn("67%", ddp)                                    # 61.4 / 91.4
        independent = next(l for l in text.splitlines() if l.lstrip().startswith("independent"))
        self.assertIn("1.60x", independent)
        self.assertIn("exchange + synchronisation, 2 ranks: +14.6 ms/step (16% of a ddp step)", text)
        self.assertIn("gradients: 3.47 MB per step per rank", text)

    def test_the_single_process_row_is_the_reference(self):
        single = next(l for l in self.text().splitlines() if l.lstrip().startswith("single"))
        self.assertIn("1.00x", single)
        self.assertIn("100%", single)

    def test_without_the_independent_baseline_there_is_no_exchange_cost_line(self):
        rows = [r for r in self.rows() if r["label"] != "independent"]
        self.assertNotIn("exchange + synchronisation", self.text(rows))

    def test_the_footnote_says_how_the_ddp_time_was_obtained(self):
        self.assertIn("median interval between gradient exchanges", self.text(self.rows("interval")))
        self.assertIn("as requested", self.text(self.rows("difference")))
        fallback = self.text(self.rows("fallback"))
        self.assertIn("profiler line was not found", fallback)
        self.assertIn("start-up noise", fallback)


class WriteBenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = bench_args(steps=[2, 6])
        self.programs, self.nbytes = ddp_bench.write_bench(self.root, self.a, 2)

    def test_there_is_a_main_program_and_one_private_copy_per_worker_for_each_length(self):
        for steps in (2, 6):
            self.assertEqual(self.programs[("main", steps)], Path("build/ddp_bench") / f"bench_s{steps}.tl")
            copies = self.programs[("ind", steps)]
            self.assertEqual([c.name for c in copies], [f"bench_s{steps}_i0.tl", f"bench_s{steps}_i1.tl"])
            for path in [self.programs[("main", steps)], *copies]:
                self.assertTrue((self.root / path).exists())

    def test_the_programs_differ_only_in_the_number_of_steps_and_load_per_rank(self):
        short = (self.root / self.programs[("main", 2)]).read_text()
        long = (self.root / self.programs[("main", 6)]).read_text()
        self.assertIn("for step in range(2)", short)
        self.assertIn("for step in range(6)", long)
        normal = lambda text: re.sub(r"\b[26] Adam steps", "N Adam steps", re.sub(r"range\([26]\)", "range(N)", text))  # noqa: E731
        self.assertEqual(normal(short), normal(long))
        self.assertEqual((self.root / self.programs[("ind", 2)][0]).read_text(), short)
        n_params = len(ddp_check.micro_gpt().make_params(ddp_bench.bench_config(self.a, 2)))
        self.assertEqual(short.count("_{rank}.npy"), n_params + 2)

    def test_nothing_is_saved_so_that_no_disk_writes_are_timed(self):
        self.assertNotIn("save(", (self.root / self.programs[("main", 2)]).read_text())

    def test_the_byte_count_is_the_size_of_the_parameters(self):
        params = ddp_check.micro_gpt().make_params(ddp_bench.bench_config(self.a, 2))
        self.assertEqual(self.nbytes, sum(v.nbytes for v in params.values()))

    def test_every_worker_has_its_own_sequence_and_the_same_weights(self):
        data = self.root / "build" / "ddp_bench" / "gpt"
        self.assertFalse(np.array_equal(np.load(data / "idx_0.npy"), np.load(data / "idx_1.npy")))
        np.testing.assert_array_equal(np.load(data / "wte_0.npy"), np.load(data / "wte_1.npy"))

    def test_old_files_are_replaced(self):
        stale = self.root / "build" / "ddp_bench" / "stale.tl"
        stale.write_text("x")
        ddp_bench.write_bench(self.root, self.a, 2)
        self.assertFalse(stale.exists())


class IndependentLauncherTests(unittest.TestCase):
    def launch(self, workers, same_gpu):
        seen, lock = [], __import__("threading").Lock()

        def run(cmd, **kwargs):
            with lock:
                seen.append((cmd[2:], kwargs["env"]))
            time.sleep(0.01)
            return completed()

        programs = {("ind", 4): [Path(f"p_i{i}.tl") for i in range(workers)]}
        with mock.patch.object(ddp_bench.os, "cpu_count", return_value=8):
            elapsed = ddp_bench.launcher_independent(".", programs, {"BASE": "1"}, run, workers, same_gpu)(4)
        return elapsed, sorted(seen, key=lambda s: s[0])

    def test_each_worker_runs_its_own_program_on_its_own_gpu_with_its_share_of_the_cpu(self):
        _, seen = self.launch(2, same_gpu=False)
        self.assertEqual([args for args, _ in seen], [["p_i0.tl"], ["p_i1.tl"]])
        self.assertEqual([env["CUDA_VISIBLE_DEVICES"] for _, env in seen], ["0", "1"])
        for _, env in seen:
            self.assertEqual((env["OMP_NUM_THREADS"], env["BASE"]), ("4", "1"))

    def test_same_gpu_puts_every_worker_on_gpu_0(self):
        _, seen = self.launch(3, same_gpu=True)
        self.assertEqual({env["CUDA_VISIBLE_DEVICES"] for _, env in seen}, {"0"})

    def test_the_time_is_until_the_slowest_worker_finishes_and_the_workers_overlap(self):
        elapsed, _ = self.launch(4, same_gpu=True)
        self.assertGreaterEqual(elapsed, 0.01)
        self.assertLess(elapsed, 0.03)                       # four 10 ms runs in parallel, not in sequence


class BenchMainTests(unittest.TestCase):
    ARGS = ["--layers", "1", "--dim", "8", "--seq", "4", "--vocab", "8", "--steps", "2", "6", "--repeats", "1"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @staticmethod
    def fake(profile=True, code=0):
        def run(cmd, cwd=None, env=None, capture_output=None, text=None):
            args = cmd[2:]
            steps = int(re.search(r"_s(\d+)", args[-1]).group(1))
            time.sleep(0.001 * steps)
            err = ""
            if "--ddp" in args and profile and env.get("TENSORLANG_DIST_PROFILE") == "1":
                err = PROFILE_LINE.format(ms="2.0")
            return completed(stderr=err, code=code)
        return run

    def main(self, *extra, run=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = ddp_bench.main(["--root", str(self.root), *self.ARGS, *extra], run=run or self.fake())
        return code, out.getvalue()

    def test_a_run_prints_the_three_rows_the_ratio_and_where_the_ddp_time_came_from(self):
        code, out = self.main()
        self.assertEqual(code, 0, out)
        for word in ("== gpu backward ==", "single", "independent", "ddp", "work ratio", "exchange + synchronisation"):
            self.assertIn(word, out)
        self.assertIn("median interval between gradient exchanges", out)

    def test_a_missing_profiler_line_falls_back_to_the_difference_and_says_so(self):
        code, out = self.main(run=self.fake(profile=False))
        self.assertEqual(code, 0, out)
        self.assertIn("profiler line was not found", out)

    def test_ddp_by_difference_skips_the_profiler_run(self):
        calls = []
        inner = self.fake()
        code, out = self.main("--ddp-by-difference", run=lambda cmd, **kw: calls.append(kw["env"]) or inner(cmd, **kw))
        self.assertEqual(code, 0, out)
        self.assertIn("as requested", out)
        self.assertFalse(any(env.get("TENSORLANG_DIST_PROFILE") == "1" for env in calls))

    def test_no_independent_leaves_out_that_row_and_the_cost_line(self):
        code, out = self.main("--no-independent")
        self.assertEqual(code, 0, out)
        self.assertNotIn("independent ", out.replace("independent processes", ""))
        self.assertNotIn("exchange + synchronisation", out)

    def test_a_failing_run_is_reported_and_the_exit_status_is_one(self):
        code, out = self.main(run=self.fake(code=3))
        self.assertEqual(code, 1)
        self.assertIn("FAILED", out)
        self.assertIn("exited with 3", out)

    def test_the_gpu_backward_is_switched_on_and_off_in_the_environment(self):
        for mode, expected in (("gpu", "1"), ("numpy", None)):
            with self.subTest(mode=mode):
                seen = []
                inner = self.fake()
                self.main("--backward", mode, "--no-independent", run=lambda cmd, **kw: seen.append(kw["env"]) or inner(cmd, **kw))
                self.assertEqual({env.get("TENSORLANG_GPU_BACKWARD") for env in seen}, {expected})

    def test_the_build_files_are_removed_unless_kept(self):
        self.main()
        self.assertFalse((self.root / "build" / "ddp_bench").exists())
        self.main("--keep")
        self.assertTrue((self.root / "build" / "ddp_bench").exists())

    def test_the_two_run_lengths_must_be_in_order(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as ctx:
                ddp_bench.main(["--root", str(self.root), "--steps", "6", "2"], run=self.fake())
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("SHORT < LONG", err.getvalue())


# ----------------------------------------------------------------------------------------------------------------
# count_copies
# ----------------------------------------------------------------------------------------------------------------

def upload_helper(driver, array):
    driver.memcpy_htod(None, array)


def calls_the_helper(driver, array):
    upload_helper(driver, array)


class CopyClassTests(unittest.TestCase):
    def test_the_size_classes_have_the_documented_boundaries(self):
        c = count_copies.classify
        self.assertEqual(c(0), "< 4 KB")
        self.assertEqual(c(4095), "< 4 KB")
        self.assertEqual(c(4096), "4 KB to 1 MB")
        self.assertEqual(c(1024 * 1024 - 1), "4 KB to 1 MB")
        self.assertEqual(c(1024 * 1024), ">= 1 MB")
        self.assertEqual(c(10 ** 9), ">= 1 MB")


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.driver = types.SimpleNamespace(
            memcpy_htod=lambda device, host: "up",
            memcpy_dtoh=lambda host, device: "down",
            memcpy_htod_async=lambda device, host, stream=None: "up-async")           # no memcpy_dtoh_async on purpose
        self.counter = count_copies.Counter()
        self.counter.install(self.driver)

    def test_calls_bytes_and_direction_are_counted_by_size_class(self):
        self.driver.memcpy_htod(None, np.zeros(10, np.float32))                       # 40 bytes
        self.driver.memcpy_htod(None, np.zeros(1000, np.float32))                     # 4000 bytes: still < 4 KB
        self.driver.memcpy_htod(None, np.zeros(2000, np.float32))                     # 8000 bytes
        self.driver.memcpy_dtoh(np.zeros(300000, np.float32), None)                   # 1.2 MB
        stats = self.counter.stats
        self.assertEqual(stats[("host to GPU", "< 4 KB")][:2], [2, 4040])
        self.assertEqual(stats[("host to GPU", "4 KB to 1 MB")][:2], [1, 8000])
        self.assertEqual(stats[("GPU to host", ">= 1 MB")][:2], [1, 1200000])
        self.assertNotIn(("GPU to host", "< 4 KB"), stats)

    def test_the_wrapped_functions_still_return_what_they_returned(self):
        self.assertEqual(self.driver.memcpy_htod(None, np.zeros(1)), "up")
        self.assertEqual(self.driver.memcpy_dtoh(np.zeros(1), None), "down")
        self.assertEqual(self.driver.memcpy_htod_async(None, np.zeros(1)), "up-async")

    def test_async_copies_are_counted_and_a_missing_function_is_skipped_without_error(self):
        self.driver.memcpy_htod_async(None, np.zeros(2048, np.float32))
        self.assertEqual(self.counter.stats[("host to GPU", "4 KB to 1 MB")][:2], [1, 8192])
        self.assertFalse(hasattr(self.driver, "memcpy_dtoh_async"))

    def test_a_copy_that_raises_is_still_counted_and_the_error_propagates(self):
        def broken(device, host):
            raise RuntimeError("out of memory")
        driver = types.SimpleNamespace(memcpy_htod=broken)
        counter = count_copies.Counter()
        counter.install(driver)
        with self.assertRaises(RuntimeError):
            driver.memcpy_htod(None, np.zeros(10, np.float32))
        self.assertEqual(counter.stats[("host to GPU", "< 4 KB")][:2], [1, 40])

    def test_the_call_site_includes_the_caller_of_a_helper(self):
        calls_the_helper(self.driver, np.zeros(100, np.float32))
        calls_the_helper(self.driver, np.zeros(100, np.float32))
        (direction, site), (calls, nbytes, _) = next(iter(self.counter.sites.items()))
        self.assertEqual((direction, calls, nbytes), ("host to GPU", 2, 800))
        self.assertRegex(site, r"test_ddp_tools\.py:\d+ upload_helper < test_ddp_tools\.py:\d+ calls_the_helper")
        self.assertEqual(len(self.counter.sites), 1)


class CopyReportTests(unittest.TestCase):
    STATS = {("host to GPU", ">= 1 MB"): [10, 20_000_000, 0.01], ("GPU to host", "< 4 KB"): [100, 5_000, 0.002]}

    def test_the_totals_and_the_per_step_lines(self):
        text = "\n".join(count_copies.report(self.STATS, steps=5))
        self.assertIn("total: 110 copies, 20.0 MB", text)
        self.assertIn("per step (5 steps): 22 copies, 4.00 MB (4.00 up, 0.00 down)", text)
        self.assertIn("host to GPU", text)

    def test_without_steps_there_is_no_per_step_line(self):
        self.assertNotIn("per step", "\n".join(count_copies.report(self.STATS)))

    def test_the_rate_is_bytes_over_seconds(self):
        row = next(l for l in count_copies.report(self.STATS) if ">= 1 MB" in l)
        self.assertIn("2.00", row)                              # 20 MB in 0.01 s

    def test_sites_are_ranked_by_bytes_and_limited(self):
        sites = {("host to GPU", f"site{i}"): [1, 1000 * (i + 1), 0.001] for i in range(5)}
        lines = count_copies.report_sites(sites, steps=2, top=3)
        self.assertEqual(len(lines), 1 + 3)
        self.assertIn("site4", lines[1])
        self.assertIn("site2", lines[3])
        self.assertNotIn("site1", "\n".join(lines))
        self.assertIn("MB/step", lines[0])
        self.assertEqual(count_copies.report_sites({}, None), [])


class CountCopiesMainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "tensorlang.py").write_text(
            "import sys\nimport numpy as np\nimport pycuda.driver as cuda\nprint('running with', sys.argv[1:])\n"
            "for step in range(4):\n    cuda.memcpy_htod(None, np.zeros(65536, dtype=np.float32))\n"
            "    cuda.memcpy_dtoh(np.zeros(1024, dtype=np.float32), None)\n"
            "sys.exit(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == 'exit' else 0)\n")
        self.driver = types.ModuleType("pycuda.driver")
        self.driver.memcpy_htod = lambda device, host: None
        self.driver.memcpy_dtoh = lambda host, device: None

    def main(self, *argv):
        package = types.ModuleType("pycuda")
        package.driver = self.driver
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"pycuda": package, "pycuda.driver": self.driver}), contextlib.redirect_stdout(out):
            code = count_copies.main(["--root", str(self.root), *argv], driver=self.driver)
        return code, out.getvalue()

    def test_it_runs_the_program_with_its_arguments_and_reports_the_copies(self):
        code, out = self.main("--steps", "4", "prog.tl", "--gpu", "1")
        self.assertEqual(code, 0)
        self.assertIn("running with ['prog.tl', '--gpu', '1']", out)
        self.assertIn("host-device copies in this run:", out)
        self.assertIn("total: 8 copies", out)
        self.assertIn("per step (4 steps): 2 copies", out)
        self.assertIn("call sites that copied the most bytes", out)

    def test_the_programs_exit_status_is_passed_on_and_the_report_is_still_printed(self):
        code, out = self.main("exit", "3")
        self.assertEqual(code, 3)
        self.assertIn("total: 8 copies", out)

    def test_the_working_directory_and_argv_are_restored(self):
        before = (os.getcwd(), list(sys.argv))
        self.main("prog.tl")
        self.assertEqual((os.getcwd(), list(sys.argv)), before)

    def test_a_program_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                count_copies.main(["--steps", "5"], driver=self.driver)
        self.assertEqual(ctx.exception.code, 2)


# ----------------------------------------------------------------------------------------------------------------
# pcie_bandwidth
# ----------------------------------------------------------------------------------------------------------------

def fake_result(index, together=False, link=("P0", "2", "16")):
    scale = 0.5 if together else 1.0
    return {"index": index, "pageable_htod": 2.0 * scale, "pageable_dtoh": 2.2 * scale, "pinned_htod": 6.0 * scale,
            "pinned_dtoh": 6.4 * scale, "link": link}


class PcieReportTests(unittest.TestCase):
    def test_the_report_gives_both_modes_the_link_and_the_percentages(self):
        alone = {0: fake_result(0), 1: fake_result(1, link=("P8", "1", "16"))}
        together = {0: fake_result(0, True), 1: fake_result(1, True, link=("P8", "1", "16"))}
        text = "\n".join(pcie_bandwidth.report(alone, together))
        for word in ("GPU 0 pageable", "GPU 1 pinned", "P0, gen 2 x16", "P8, gen 1 x16"):
            self.assertIn(word, text)
        self.assertIn("(50% / 50% of alone)", text)
        self.assertIn("2.00 GB/s", text)

    def test_a_missing_link_reading_is_called_unknown(self):
        alone = {0: fake_result(0, link=None)}
        self.assertIn("unknown", "\n".join(pcie_bandwidth.report(alone, alone)))


class PcieMainTests(unittest.TestCase):
    def run_main(self, gpus):
        calls = []

        def launcher(indices, mb, seconds):
            calls.append((list(indices), mb, seconds))
            return {i: fake_result(i, together=len(indices) > 1) for i in indices}

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            pcie_bandwidth.main(["--mb", "64", "--seconds", "2"], launcher=launcher, counter=lambda: gpus)
        return calls, out.getvalue()

    def test_each_gpu_is_measured_alone_and_then_all_together(self):
        calls, out = self.run_main(2)
        self.assertEqual([c[0] for c in calls], [[0], [1], [0, 1]])
        self.assertEqual({(c[1], c[2]) for c in calls}, {(64, 2.0)})
        self.assertIn("2 GPU(s); 64 MB buffers, 2 s per measurement", out)

    def test_one_gpu_is_measured_once_and_together_equals_alone(self):
        calls, out = self.run_main(1)
        self.assertEqual([c[0] for c in calls], [[0]])
        self.assertIn("(100% / 100% of alone)", out)

    def test_no_gpu_is_an_error(self):
        with self.assertRaises(SystemExit) as ctx:
            pcie_bandwidth.main([], launcher=lambda *a: {}, counter=lambda: 0)
        self.assertIn("no CUDA device", str(ctx.exception))


class LinkStateTests(unittest.TestCase):
    def test_the_driver_reading_is_parsed(self):
        with mock.patch.object(pcie_bandwidth.subprocess, "run", return_value=completed("P0, 2, 16\n")) as run:
            self.assertEqual(pcie_bandwidth.link_state(1), ("P0", "2", "16"))
        self.assertIn("1", run.call_args[0][0])

    def test_a_failure_gives_none(self):
        with mock.patch.object(pcie_bandwidth.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
            self.assertIsNone(pcie_bandwidth.link_state(0))
        with mock.patch.object(pcie_bandwidth.subprocess, "run", return_value=completed("garbage")):
            self.assertIsNone(pcie_bandwidth.link_state(0))


# ----------------------------------------------------------------------------------------------------------------
# bench_dist
# ----------------------------------------------------------------------------------------------------------------

class BenchDistTests(unittest.TestCase):
    def args(self, **kw):
        base = dict(ranks=2, iters=3, layers=4, dim=128, seq=64, vocab=256, ff_mult=4)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_the_default_model_has_the_gradient_set_the_benchmark_measures(self):
        shapes = bench_dist.gradient_shapes(self.args())
        self.assertEqual(len(shapes), 69)
        self.assertEqual(sum(int(np.prod(s)) for s in shapes.values()), 867072)

    def test_the_gradient_set_grows_with_the_layers_and_the_width(self):
        small = bench_dist.gradient_shapes(self.args(layers=1, dim=8, seq=4, vocab=8, ff_mult=2))
        wide = bench_dist.gradient_shapes(self.args(layers=1, dim=16, seq=4, vocab=8, ff_mult=2))
        self.assertEqual(len(small), 5 + 16)
        self.assertGreater(sum(int(np.prod(s)) for s in wide.values()), sum(int(np.prod(s)) for s in small.values()))

    def test_timed_gives_one_duration_per_iteration(self):
        counter = []
        times = bench_dist.timed(lambda: counter.append(1), 5)
        self.assertEqual((len(times), len(counter)), (5, 5))
        self.assertTrue(all(t >= 0 for t in times))

    def test_the_report_shows_median_and_range_per_rank_and_the_payload_rate(self):
        results = {r: {"average_gradients": [0.010, 0.012, 0.011], "all_reduce (flat)": [0.004, 0.005, 0.006]} for r in (0, 1)}
        text = "\n".join(bench_dist.report(results, 3_470_000, 69, 2))
        self.assertIn("69 gradients, 3.47 MB (float32), 2 ranks over loopback TCP", text)
        self.assertIn("rank 0:   11.00 (10.00-12.00)", text)
        self.assertIn("rank 1:    5.00 (4.00-6.00)", text)
        self.assertIn("1388 MB/s of payload", text)                   # 2 * 3.47 MB / 5 ms

    def test_a_real_two_process_run_measures_all_four_things_on_both_ranks(self):
        results, nbytes, n_tensors = bench_dist.run(self.args(layers=1, dim=8, seq=4, vocab=8, ff_mult=2, iters=3))
        self.assertEqual(sorted(results), [0, 1])
        self.assertEqual(n_tensors, 21)
        self.assertGreater(nbytes, 0)
        for rank in (0, 1):
            self.assertEqual(sorted(results[rank]), ["all_reduce (flat)", "average_gradients", "barrier",
                                                     "pack + unpack (no sockets)"])
            for name, values in results[rank].items():
                self.assertEqual(len(values), 3, name)
                self.assertTrue(all(v > 0 for v in values), name)


if __name__ == "__main__":
    unittest.main()
