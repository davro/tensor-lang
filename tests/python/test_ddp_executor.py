"""Tests for the data-parallel and gradient-upload logic in tensorlang/execution.py that needs no GPU:

  * which gradients a data-parallel run exchanges (the declared parameters, chosen at the first exchange and kept), and
  * which gradients are uploaded to the GPU after a backward pass (only those that already have a buffer).

execution.py imports pycuda.driver, which creates no context; if pycuda is not installed these tests are skipped.

    python3 -m unittest discover -s tests/python -v
"""
import os
import socket
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tensorlang import dist  # noqa: E402

try:
    from tensorlang import execution
    SKIP = None
except ImportError as exc:                                  # pycuda is not installed
    execution = None
    SKIP = f"tensorlang.execution cannot be imported here ({exc})"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_ranks(world, fn):
    port = free_port()
    results, errors = [None] * world, [None] * world

    def work(r):
        comm = None
        try:
            env = {"RANK": str(r), "WORLD_SIZE": str(world), "LOCAL_RANK": str(r), "MASTER_ADDR": "127.0.0.1",
                   "MASTER_PORT": str(port), "TENSORLANG_DIST_TIMEOUT": "20"}
            comm = dist.init(environ=env)
            results[r] = fn(comm)
        except BaseException as exc:                        # noqa: BLE001 - collected and asserted on by the tests
            errors[r] = exc
        finally:
            if comm is not None:
                comm.close()

    threads = [threading.Thread(target=work, args=(r,), daemon=True) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads), "a rank is still running"
    return results, errors


def make_executor(graph, comm=None, world_size=2):
    """An ExecutionMixin with just the attributes the data-parallel methods use."""
    class Executor(execution.ExecutionMixin):
        pass
    ex = Executor()
    ex.comp_graph = graph
    ex.world_size = world_size
    ex._dist_comm = comm if comm is not None else object()
    return ex


def without(name):
    return {k: v for k, v in os.environ.items() if k != name}


@unittest.skipIf(SKIP, SKIP)
class ParameterSelectionTests(unittest.TestCase):
    """_ddp_sync_gradients passes dist.sync_gradients the declared parameters: the names that have a `<name>_grad` in env
    at the first exchange. After every backward pass the executor adds a `<name>_grad` to env for every tracked tensor,
    so the set has to be taken once and kept; taking it afresh each time exchanged every gradient again (184 tensors
    instead of 69 on the micro-GPT) and the speed-up disappeared without any test noticing."""

    def setUp(self):
        self.calls = []
        record = lambda comm, graph, reached, only=None: self.calls.append(None if only is None else set(only))  # noqa: E731
        for p in (mock.patch.object(execution.dist, "sync_gradients", side_effect=record),
                  mock.patch.dict(os.environ, without("TENSORLANG_DDP_ALL_GRADIENTS"), clear=True)):
            p.start()
            self.addCleanup(p.stop)
        self.graph = types.SimpleNamespace(requires_grad={"w1", "w2", "h", "pre"})
        self.ex = make_executor(self.graph)
        self.declared_env = {"w1": {}, "w2": {}, "w1_grad": {}, "w2_grad": {}}

    def test_the_first_exchange_takes_the_tensors_that_have_a_gradient_variable(self):
        self.ex._ddp_sync_gradients(set(), self.declared_env)
        self.assertEqual(self.calls, [{"w1", "w2"}])

    def test_the_set_survives_env_filling_up_with_every_tracked_tensors_gradient(self):
        env = dict(self.declared_env)
        self.ex._ddp_sync_gradients(set(), env)
        for name in ("w1", "w2", "h", "pre"):               # what the executor does after every backward pass
            env[f"{name}_grad"] = {}
        self.ex._ddp_sync_gradients(set(), env)
        self.ex._ddp_sync_gradients(set(), env)
        self.assertEqual(self.calls, [{"w1", "w2"}] * 3)

    def test_a_tensor_that_is_not_tracked_is_never_selected(self):
        env = {**self.declared_env, "data": {}, "data_grad": {}}
        self.ex._ddp_sync_gradients(set(), env)
        self.assertEqual(self.calls, [{"w1", "w2"}])

    def test_nothing_found_exchanges_everything_and_looks_again_next_time(self):
        self.ex._ddp_sync_gradients(set(), {"w1": {}})      # no `_grad` names yet: never skip the averaging silently
        self.assertEqual(self.calls, [None])
        self.assertFalse(hasattr(self.ex, "_ddp_parameter_grads"))
        self.ex._ddp_sync_gradients(set(), self.declared_env)
        self.assertEqual(self.calls, [None, {"w1", "w2"}])

    def test_the_escape_hatch_exchanges_everything_and_is_read_on_every_call(self):
        with mock.patch.dict(os.environ, {"TENSORLANG_DDP_ALL_GRADIENTS": "1"}):
            self.ex._ddp_sync_gradients(set(), self.declared_env)
        self.assertEqual(self.calls, [None])
        self.assertFalse(hasattr(self.ex, "_ddp_parameter_grads"))      # nothing was cached while it was on
        self.ex._ddp_sync_gradients(set(), self.declared_env)
        self.assertEqual(self.calls, [None, {"w1", "w2"}])

    def test_each_executor_chooses_for_itself(self):
        other = make_executor(types.SimpleNamespace(requires_grad={"a", "b"}))
        self.ex._ddp_sync_gradients(set(), self.declared_env)
        other._ddp_sync_gradients(set(), {"a": {}, "a_grad": {}, "b": {}})
        self.assertEqual(self.calls, [{"w1", "w2"}, {"a"}])

    def test_the_communicator_graph_and_reached_set_are_passed_through(self):
        comm, reached = object(), {"loss"}
        ex = make_executor(self.graph, comm=comm)
        with mock.patch.object(execution.dist, "sync_gradients") as sync:
            ex._ddp_sync_gradients(reached, self.declared_env)
        args, kwargs = sync.call_args
        self.assertIs(args[0], comm)
        self.assertIs(args[1], self.graph)
        self.assertIs(args[2], reached)
        self.assertEqual(set(kwargs["only"]), {"w1", "w2"})


class FakeGraph:
    """The part of the autograd graph that sync_gradients uses; parameters w, derived tensors h and pre."""

    def __init__(self, rank, step):
        self.requires_grad = {"w", "h", "pre"}
        self.gradients = {"w": np.full((2, 2), float(rank + 1) * (step + 1), np.float32),
                          "h": np.full((3,), 10.0 * (rank + 1), np.float32),
                          "pre": np.full((3,), 100.0 * (rank + 1), np.float32)}
        self.overflow_detected = False

    def keeps_previous_gradient(self, name, reached):
        return False


@unittest.skipIf(SKIP, SKIP)
class TwoRankExchangeTests(unittest.TestCase):
    def test_parameter_gradients_are_averaged_on_every_step_and_derived_ones_stay_local(self):
        """Real sockets, two ranks, three steps, with env filling up between steps as it does in a real run."""
        def work(comm):
            ex = make_executor(None, comm=comm)
            env = {"w": {}, "w_grad": {}}
            seen = []
            for step in range(3):
                ex.comp_graph = FakeGraph(comm.rank, step)
                ex._ddp_sync_gradients(set(), env)
                g = ex.comp_graph.gradients
                seen.append((float(g["w"][0, 0]), float(g["h"][0]), float(g["pre"][0])))
                env.update({"h_grad": {}, "pre_grad": {}, "w_grad": {}})      # the executor's bookkeeping after a pass
            return seen
        results, errors = run_ranks(2, work)
        self.assertEqual(errors, [None, None])
        for r, seen in enumerate(results):
            for step, (w, h, pre) in enumerate(seen):
                self.assertEqual(w, 1.5 * (step + 1), f"w on rank {r}, step {step}")      # averaged every step
                self.assertEqual(h, 10.0 * (r + 1), f"h on rank {r}, step {step}")         # still this rank's own
                self.assertEqual(pre, 100.0 * (r + 1))


class RecordingCuda:
    def __init__(self):
        self.copies, self.allocations = [], []

    def memcpy_htod(self, pointer, array):
        self.copies.append((pointer, array))

    def mem_alloc(self, nbytes):
        pointer = ("buffer", nbytes)
        self.allocations.append(pointer)
        return pointer


@unittest.skipIf(SKIP, SKIP)
class UploadGradientTests(unittest.TestCase):
    """_upload_gradient copies a gradient to its GPU buffer only if the buffer exists, that is, only if the compiler
    made one because a kernel can read it (the optimizers read `<w>_grad` of the tensors declared `with grad`)."""

    def setUp(self):
        p = mock.patch.dict(os.environ, without("TENSORLANG_GRAD_UPLOAD"), clear=True)
        p.start()
        self.addCleanup(p.stop)
        self.cuda = RecordingCuda()
        self.grad = np.arange(6, dtype=np.float32).reshape(2, 3)

    def upload(self, name, gpu_allocs):
        return execution.ExecutionMixin._upload_gradient(name, self.grad, gpu_allocs, self.cuda)

    def test_a_gradient_with_a_buffer_is_uploaded_into_it(self):
        allocs = {"w_grad": "pointer-to-w_grad"}
        self.assertTrue(self.upload("w_grad", allocs))
        self.assertEqual(len(self.cuda.copies), 1)
        self.assertEqual(self.cuda.copies[0][0], "pointer-to-w_grad")
        self.assertIs(self.cuda.copies[0][1], self.grad)
        self.assertEqual(self.cuda.allocations, [])
        self.assertEqual(allocs, {"w_grad": "pointer-to-w_grad"})

    def test_a_gradient_without_a_buffer_stays_on_the_host_and_allocates_nothing(self):
        allocs = {"w_grad": "pointer-to-w_grad"}
        self.assertFalse(self.upload("h_grad", allocs))
        self.assertEqual(self.cuda.copies, [])
        self.assertEqual(self.cuda.allocations, [])
        self.assertEqual(allocs, {"w_grad": "pointer-to-w_grad"})          # and no buffer was added for next time

    def test_the_escape_hatch_allocates_a_buffer_and_uploads(self):
        allocs = {}
        with mock.patch.dict(os.environ, {"TENSORLANG_GRAD_UPLOAD": "all"}):
            self.assertTrue(self.upload("h_grad", allocs))
        self.assertEqual(self.cuda.allocations, [("buffer", self.grad.nbytes)])
        self.assertEqual(allocs, {"h_grad": ("buffer", self.grad.nbytes)})
        self.assertEqual(self.cuda.copies, [(("buffer", self.grad.nbytes), self.grad)])
        self.assertFalse(self.upload("other_grad", {}))                    # the variable is read on every call

    def test_only_the_value_all_turns_the_escape_hatch_on(self):
        for value in ("", "0", "1", "true", "ALL"):
            with self.subTest(value=value), mock.patch.dict(os.environ, {"TENSORLANG_GRAD_UPLOAD": value}):
                self.assertFalse(self.upload("h_grad", {}))

    def test_a_pass_over_many_tracked_tensors_uploads_only_the_buffered_ones(self):
        allocs = {f"p{i}_grad": f"ptr{i}" for i in range(3)}               # three parameters
        names = [f"p{i}_grad" for i in range(3)] + [f"derived{i}_grad" for i in range(10)]
        uploaded = [self.upload(n, allocs) for n in names]
        self.assertEqual(uploaded, [True] * 3 + [False] * 10)
        self.assertEqual(len(self.cuda.copies), 3)
        self.assertEqual(self.cuda.allocations, [])


if __name__ == "__main__":
    unittest.main()
