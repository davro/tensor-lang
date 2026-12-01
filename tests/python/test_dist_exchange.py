"""Tests for the gradient exchange in tensorlang/dist.py: average_gradients, sync_gradients(only=...), _reduce and the
opt-in profiler (TENSORLANG_DIST_PROFILE=1).

No GPU is used. Ranks run as threads talking over loopback sockets, as in test_dist.py.

    python3 -m unittest discover -s tests/python -v
"""
import contextlib
import io
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tensorlang import dist  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def env_for(rank, world, port, timeout="20"):
    return {"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank), "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port), "TENSORLANG_DIST_TIMEOUT": timeout}


def run_ranks(world, fn, timeout="20"):
    """Run fn(comm) on every rank in its own thread; return (results, errors) indexed by rank."""
    port = free_port()
    results, errors = [None] * world, [None] * world

    def work(r):
        comm = None
        try:
            comm = dist.init(environ=env_for(r, world, port, timeout))
            results[r] = fn(comm)
        except BaseException as exc:                    # noqa: BLE001 - collected and asserted on by the tests
            errors[r] = exc
        finally:
            if comm is not None:
                comm.close()

    threads = [threading.Thread(target=work, args=(r,), daemon=True) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "a rank is still running: the collective hung"
    return results, errors


def make_grads(rank, with_float64=False):
    """Gradients of mixed dtype, shape and memory layout, with special values, different on every rank."""
    rng = np.random.default_rng(100 + rank)
    g = {
        "a": rng.standard_normal((7, 5)).astype(np.float32),
        "b": rng.standard_normal(11).astype(np.float32),
        "c": np.asfortranarray(rng.standard_normal((6, 4)).astype(np.float32)),     # Fortran order
        "d": rng.standard_normal((9, 8)).astype(np.float32)[:, ::2],                # not contiguous
        "e": np.asarray(rng.standard_normal(), dtype=np.float32),                   # 0-d
        "f": rng.standard_normal((3, 3)).astype(np.float16),                        # a narrower dtype
        "g": np.zeros((0, 4), np.float32),                                          # empty
        "h": np.array([np.nan, np.inf, -np.inf, 1e-30, 3e38], np.float32),
    }
    with np.errstate(over="ignore"):
        g["h"] = g["h"] * np.float32(rank + 1)                                        # 3e38 * 2 overflows to inf, on purpose
    if with_float64:
        g["i"] = rng.standard_normal((4, 4))
    return g


def reference_average(per_rank):
    """What averaging means, written plainly: sum in rank order in the widest dtype present, divide, cast back."""
    names = sorted(per_rank[0])
    wide = np.float64 if any(np.asarray(a).dtype == np.float64 for a in per_rank[0].values()) else np.float32
    out = {}
    for n in names:
        total = np.asarray(per_rank[0][n]).astype(wide)
        for r in range(1, len(per_rank)):
            total = total + np.asarray(per_rank[r][n]).astype(wide)
        out[n] = np.asarray(total / len(per_rank)).astype(np.asarray(per_rank[0][n]).dtype)
    return out


class AverageGradientsTests(unittest.TestCase):
    def check_matches_reference(self, world, with_float64):
        per_rank = [make_grads(r, with_float64) for r in range(world)]
        results, errors = run_ranks(world, lambda comm: dist.average_gradients(comm, per_rank[comm.rank]))
        self.assertEqual(errors, [None] * world)
        want = reference_average(per_rank)
        for r in range(world):
            got, flag = results[r]
            self.assertFalse(flag)
            self.assertEqual(sorted(got), sorted(want))
            for n in want:
                self.assertEqual(got[n].dtype, want[n].dtype, n)
                self.assertEqual(got[n].shape, want[n].shape, n)
                self.assertEqual(got[n].tobytes(), want[n].tobytes(), f"{n} on rank {r}")     # bit for bit

    def test_matches_a_plain_reference_bit_for_bit_on_2_3_and_4_ranks(self):
        for world in (2, 3, 4):
            with self.subTest(world=world):
                self.check_matches_reference(world, with_float64=False)

    def test_a_float64_gradient_widens_the_buffer_and_every_gradient_keeps_its_dtype(self):
        for world in (2, 3):
            with self.subTest(world=world):
                self.check_matches_reference(world, with_float64=True)

    def test_every_rank_gets_identical_bits(self):
        results, errors = run_ranks(3, lambda comm: dist.average_gradients(comm, make_grads(comm.rank)))
        self.assertEqual(errors, [None] * 3)
        for r in (1, 2):
            for n in results[0][0]:
                self.assertEqual(results[r][0][n].tobytes(), results[0][0][n].tobytes(), n)

    def test_overflow_on_any_one_rank_is_seen_by_all(self):
        for culprit in (0, 1, 2):
            with self.subTest(culprit=culprit):
                results, errors = run_ranks(3, lambda comm: dist.average_gradients(
                    comm, {"w": np.ones(4, np.float32)}, overflow=comm.rank == culprit))
                self.assertEqual(errors, [None] * 3)
                self.assertEqual([flag for _, flag in results], [True] * 3)

    def test_no_overflow_anywhere_is_false(self):
        results, errors = run_ranks(2, lambda comm: dist.average_gradients(comm, {"w": np.ones(4, np.float32)}))
        self.assertEqual(errors, [None, None])
        self.assertEqual([flag for _, flag in results], [False, False])

    def test_the_result_does_not_alias_the_inputs_and_can_be_written(self):
        def work(comm):
            grads = {"w": np.full((4, 4), float(comm.rank + 1), np.float32), "v": np.full(3, 2.0, np.float32)}
            out, _ = dist.average_gradients(comm, grads)
            aliases = [np.shares_memory(out[n], grads[n]) for n in grads]
            out["w"][...] = -1.0                              # writing one result must not change another or the input
            return aliases, float(out["v"][0]), float(grads["w"][0, 0])
        results, errors = run_ranks(2, work)
        self.assertEqual(errors, [None, None])
        for r, (aliases, v, own) in enumerate(results):
            self.assertEqual(aliases, [False, False])
            self.assertEqual(v, 2.0)
            self.assertEqual(own, float(r + 1))

    def test_a_single_process_communicator_returns_the_gradients_unchanged(self):
        grads = make_grads(0)
        out, flag = dist.average_gradients(dist.LocalComm(), grads, overflow=True)
        self.assertTrue(flag)
        for n, g in grads.items():
            self.assertEqual(out[n].dtype, np.asarray(g).dtype)
            self.assertEqual(out[n].tobytes(), np.ascontiguousarray(g).tobytes(), n)


class ReduceTests(unittest.TestCase):
    def test_inputs_are_not_modified(self):
        for red in ("sum", "mean", "max", "min"):
            with self.subTest(red=red):
                arrays = [np.array([1.0, 5.0, -2.0], np.float32), np.array([4.0, -1.0, 3.0], np.float32),
                          np.array([0.5, 2.0, 9.0], np.float32)]
                before = [a.copy() for a in arrays]
                dist._reduce(arrays, red)
                for a, b in zip(arrays, before):
                    self.assertEqual(a.tobytes(), b.tobytes())

    def test_values_and_dtypes(self):
        a, b, c = (np.array(v, np.float32) for v in ([1.0, 5.0], [4.0, -1.0], [0.5, 2.0]))
        np.testing.assert_array_equal(dist._reduce([a, b, c], "sum"), np.array([5.5, 6.0], np.float32))
        np.testing.assert_array_equal(dist._reduce([a, b, c], "max"), np.array([4.0, 5.0], np.float32))
        np.testing.assert_array_equal(dist._reduce([a, b, c], "min"), np.array([0.5, -1.0], np.float32))
        mean = dist._reduce([a, b, c], "mean")
        self.assertEqual(mean.dtype, np.float32)
        np.testing.assert_allclose(mean, np.array([5.5, 6.0], np.float32) / 3, rtol=1e-7)
        half = dist._reduce([x.astype(np.float16) for x in (a, b)], "mean")
        self.assertEqual(half.dtype, np.float16)
        ints = dist._reduce([np.array([1, 2], np.int32), np.array([3, 4], np.int32)], "sum")
        self.assertEqual((ints.dtype, ints.tolist()), (np.dtype(np.int32), [4, 6]))

    def test_the_sum_is_taken_in_rank_order(self):
        # float32 addition is not associative: (big + small) + (-big) differs from big + (-big) + small
        big, small = np.float32(1e8), np.float32(1.0)
        order = dist._reduce([np.array([big]), np.array([small]), np.array([-big])], "sum")
        self.assertEqual(float(order[0]), float((big + small) + (-big)))


class FakeGraph:
    """The part of the autograd graph that sync_gradients uses."""

    def __init__(self, rank, overflow=False, kept=()):
        self.requires_grad = {"w", "h", "b", "no_gradient_yet"}
        self.gradients = {"w": np.full((3, 2), float(rank + 1), np.float32),
                          "h": np.full((4,), 10.0 * (rank + 1), np.float32),
                          "b": np.full((2,), float(rank + 3), np.float32)}
        self.overflow_detected = overflow
        self._kept = set(kept)

    def keeps_previous_gradient(self, name, reached):
        return name in self._kept


class SyncGradientsTests(unittest.TestCase):
    def sync(self, only=None, overflow_rank=None, kept=(), world=2):
        def work(comm):
            g = FakeGraph(comm.rank, overflow=comm.rank == overflow_rank, kept=kept)
            names = dist.sync_gradients(comm, g, set(), only=only)
            return names, {n: float(v.reshape(-1)[0]) for n, v in g.gradients.items()}, g.overflow_detected
        results, errors = run_ranks(world, work)
        self.assertEqual(errors, [None] * world)
        return results

    def test_by_default_every_tracked_gradient_is_averaged(self):
        for names, values, flag in self.sync():
            self.assertEqual(names, ["b", "h", "w"])                    # sorted; "no_gradient_yet" has no gradient
            self.assertEqual(values, {"w": 1.5, "h": 15.0, "b": 3.5})
            self.assertFalse(flag)

    def test_only_none_is_the_same_as_the_default(self):
        self.assertEqual(self.sync(only=None), self.sync())

    def test_a_gradient_kept_from_an_earlier_pass_is_not_exchanged(self):
        results = self.sync(kept={"h"})
        for r, (names, values, _) in enumerate(results):
            self.assertEqual(names, ["b", "w"])
            self.assertEqual(values["h"], 10.0 * (r + 1))               # untouched

    def test_only_limits_the_exchange_and_leaves_the_rest_as_each_rank_computed_it(self):
        results = self.sync(only={"w"})
        for r, (names, values, _) in enumerate(results):
            self.assertEqual(names, ["w"])
            self.assertEqual(values["w"], 1.5)
            self.assertEqual(values["h"], 10.0 * (r + 1))
            self.assertEqual(values["b"], float(r + 3))

    def test_names_in_only_that_have_no_gradient_are_ignored(self):
        for names, values, _ in self.sync(only={"w", "not_a_tensor", "no_gradient_yet"}):
            self.assertEqual(names, ["w"])

    def test_the_overflow_flag_is_shared_with_and_without_only(self):
        for only in (None, {"w"}, set()):
            with self.subTest(only=only):
                for _, _, flag in self.sync(only=only, overflow_rank=1):
                    self.assertTrue(flag)

    def test_an_empty_set_exchanges_no_gradient_but_still_agrees_on_overflow(self):
        results = self.sync(only=set(), overflow_rank=0, world=3)
        for r, (names, values, flag) in enumerate(results):
            self.assertEqual(names, [])
            self.assertTrue(flag)
            self.assertEqual(values["w"], float(r + 1))

    def test_ranks_that_pass_different_sets_fail_with_a_dist_error_on_every_rank(self):
        def work(comm):
            g = FakeGraph(comm.rank)
            dist.sync_gradients(comm, g, set(), only={"w", "h"} if comm.rank == 0 else {"w"})
        _, errors = run_ranks(2, work, timeout="10")
        self.assertTrue(all(isinstance(e, dist.DistError) for e in errors), errors)
        self.assertIn("disagree", str(errors[0]))


class ProfilerTests(unittest.TestCase):
    def setUp(self):
        patches = [mock.patch.object(dist, "_PROFILE", True), mock.patch.object(dist.atexit, "register")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.reset()
        self.addCleanup(self.reset)

    @staticmethod
    def reset():
        dist._prof.update(calls=0, pack=0.0, reduce=0.0, reduce_min=float("inf"), unpack=0.0,
                          bytes_min=None, bytes_max=0, last_start=None, intervals=[])

    @staticmethod
    def exchange(comm, n_elements, times=1, pause=0.0):
        grads = {"w": np.ones(n_elements, np.float32), "v": np.ones(5, np.float32)}
        with contextlib.redirect_stderr(io.StringIO()):
            for _ in range(times):
                dist.average_gradients(comm, grads)
                if pause:
                    time.sleep(pause)

    @staticmethod
    def report():
        buf = io.StringIO()
        dist.profile_report(file=buf)
        return buf.getvalue()

    def test_it_records_nothing_and_prints_nothing_when_off(self):
        with mock.patch.object(dist, "_PROFILE", False):
            self.exchange(dist.LocalComm(), 100, times=3)
        self.assertEqual(dist._prof["calls"], 0)
        self.assertEqual(self.report(), "")

    def test_the_report_gives_the_count_the_size_and_the_phases(self):
        self.exchange(dist.LocalComm(), 1000, times=4)
        text = self.report()
        self.assertIn("4 gradient exchanges of 0.00 MB", text)
        for word in ("pack", "all_reduce", "unpack", "fastest"):
            self.assertIn(word, text)
        self.assertNotIn("the size changed", text)

    def test_the_step_interval_is_the_time_between_exchanges(self):
        self.exchange(dist.LocalComm(), 100, times=4, pause=0.02)
        text = self.report()
        self.assertIn("step interval median", text)
        median_ms = float(text.split("step interval median ")[1].split(" ms")[0])
        self.assertGreaterEqual(median_ms, 20.0)                        # at least the pause between two exchanges

    def test_no_interval_is_reported_before_three_have_been_seen(self):
        self.exchange(dist.LocalComm(), 100, times=3, pause=0.001)      # three exchanges = two intervals
        self.assertNotIn("step interval", self.report())

    def test_a_change_of_size_between_exchanges_is_flagged(self):
        comm = dist.LocalComm()
        self.exchange(comm, 100)
        self.exchange(comm, 100000)
        text = self.report()
        self.assertIn("the size changed", text)
        self.assertIn("2 gradient exchanges of 0.00 to 0.40 MB", text)

    def test_reporting_clears_the_numbers_and_an_empty_report_prints_nothing(self):
        self.exchange(dist.LocalComm(), 100, times=2)
        self.assertNotEqual(self.report(), "")
        self.assertEqual(self.report(), "")
        self.assertEqual(dist._prof["calls"], 0)
        self.assertEqual(dist._prof["intervals"], [])

    def test_the_first_exchange_prints_what_is_in_it_and_only_the_first(self):
        grads = {"w": np.ones((4, 4), np.float32), "v": np.ones(3, np.float32)}
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            dist.average_gradients(dist.LocalComm(), grads)
            first = err.getvalue()
            dist.average_gradients(dist.LocalComm(), grads)
            second = err.getvalue()
        self.assertIn("exchange set: 2 tensors (float32), sent as float32, 19 elements", first)
        self.assertIn("w (4, 4) float32", first)
        self.assertEqual(second, first)

    def test_a_real_two_rank_exchange_is_recorded_per_process(self):
        # both ranks share the module-level counters here (threads), so only the totals are checked
        results, errors = run_ranks(2, lambda comm: self.exchange(comm, 500, times=3))
        self.assertEqual(errors, [None, None])
        self.assertEqual(dist._prof["calls"], 6)


if __name__ == "__main__":
    unittest.main()
