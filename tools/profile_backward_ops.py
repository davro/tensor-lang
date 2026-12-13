#!/usr/bin/env python3
"""Where does the backward pass spend its time, op by op?

    TENSORLANG_GPU_BACKWARD=1 python3 tools/profile_backward_ops.py build/micro_gpt_perf.tl
    python3 tools/profile_backward_ops.py build/micro_gpt_perf.tl --top 25 --skip 2

Runs the program once and times every call of ComputationGraph._backward_node, grouped by the node's op type, plus the work
backward() does outside the nodes: the zero-filled gradient for every tensor in the graph, the np.all checks (the zero-gradient skip
before each node and the overflow scan at the end), np.isfinite, and what is left (the loop itself and the `output_grad == 0`
comparison, or its `.any()` replacement, made before each node).

The last block splits that outside time by phase, from timestamps taken around the node calls: before the first node that ran (the
set of tensors, the gradient zeros, the loss gradient), between nodes (the zero-skip test, the branch checks, the loop), and after
the last node that ran (the overflow scan, `np.isfinite` and `.all()` together). Skipped nodes are not timed as nodes, so those
at the very start or end of the reversed order fall into the first or last phase. The zero-skip `.any()` is also replayed on the final gradients after
each timed pass, outside the pass total: a node that runs has a non-zero gradient, so its `.any()` stops at the first non-zero
element, and the full scans happen on the all-zero gradients of the nodes that are skipped, which the node timer never sees.

Nothing in the repo is edited: the timers are patched in for this process only. The first --skip backward passes (default 1) are
left out, because the first call of the GPU backward builds the device and its kernels once. Run from anywhere; the program path is
resolved before the tool changes to the repo root, which tensorlang.lark needs; it must be inside the repo, because the compiler
builds its cache directory from the program path.

Reading the table: "elems/call" is the size of the gradient arriving at the node. A node that takes hundreds of microseconds on a
few thousand elements is bound by per-call overhead, not by arithmetic; moving it to the GPU would not help unless the data also
stays there. The timers add about a microsecond per node, so very small ops read slightly high.
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("program", help="a .tl file with a training loop")
    ap.add_argument("--top", type=int, default=15, help="op types to show (default 15)")
    ap.add_argument("--skip", type=int, default=1, help="backward passes to leave out as warm-up (default 1)")
    a = ap.parse_args()

    program = Path(a.program).resolve()
    if not program.is_file():
        print(f"not found: {a.program}", file=sys.stderr)
        return 1
    try:
        # compile_and_execute builds its cache directory as Path("cache") / <program path>; an absolute path would make that
        # the program file itself and fail, so hand it a path relative to the repo root (where we chdir to)
        program_arg = str(program.relative_to(ROOT))
    except ValueError:
        print(f"{program} is outside the repo; the compiler's cache path needs a program inside it (copy it under build/)",
              file=sys.stderr)
        return 1
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    import numpy as real_np

    from tensorlang import autograd, device_weights

    G = autograd.ComputationGraph
    stats = defaultdict(lambda: [0, 0.0, 0])        # op type -> [calls, seconds, gradient elements]
    outside = defaultdict(lambda: [0, 0.0])         # label -> [calls, seconds]
    state = {"passes": 0, "collecting": False, "in_backward": False, "depth": 0,
             "backward_s": 0.0, "skipped_s": 0.0, "nodes": 0,
             "t0": 0.0, "last_end": None, "pre_s": 0.0, "between_s": 0.0, "post_s": 0.0,
             "graph_nodes": 0, "any_s": 0.0, "any_calls": 0, "any_zero": 0}

    orig_node = G._backward_node
    orig_backward = G.backward

    def timed_node(self, node):
        if not state["collecting"]:
            return orig_node(self, node)
        arrived = time.perf_counter()
        if state["depth"] == 0:
            if state["last_end"] is None:
                state["pre_s"] += arrived - state["t0"]
            else:
                state["between_s"] += arrived - state["last_end"]
        grad = self.gradients.get(node.output_name)
        elems = getattr(grad, "size", 0)
        state["depth"] += 1
        t0 = time.perf_counter()
        try:
            return orig_node(self, node)
        finally:
            dt = time.perf_counter() - t0
            state["depth"] -= 1
            s = stats[node.op_type]
            s[0] += 1
            s[1] += dt
            s[2] += elems
            state["nodes"] += 1
            if state["depth"] == 0:
                state["last_end"] = time.perf_counter()

    def timed_backward(self, *args, **kwargs):
        state["passes"] += 1
        state["collecting"] = state["passes"] > a.skip
        state["in_backward"] = True
        state["last_end"] = None
        t0 = state["t0"] = time.perf_counter()
        try:
            return orig_backward(self, *args, **kwargs)
        finally:
            end = time.perf_counter()
            dt = end - t0
            state["in_backward"] = False
            state["backward_s" if state["collecting"] else "skipped_s"] += dt
            if state["collecting"]:
                if state["last_end"] is None:
                    state["pre_s"] += dt                      # no node ran: everything was before the loop
                else:
                    state["post_s"] += end - state["last_end"]
                state["graph_nodes"] += len(self.nodes)
                # the zero-skip test of the loop, again, on the final gradients (they do not change after their node is reached)
                t1 = time.perf_counter()
                for node in reversed(self.nodes):
                    g = self.gradients.get(node.output_name)
                    if g is None:
                        continue
                    state["any_calls"] += 1
                    if not real_np.asarray(g).any():
                        state["any_zero"] += 1
                state["any_s"] += time.perf_counter() - t1

    def timed_np(fn, label):
        def wrapper(*args, **kwargs):
            if not (state["collecting"] and state["in_backward"]) or state["depth"]:
                return fn(*args, **kwargs)            # inside a node (counted there) or outside a timed pass
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                o = outside[label]
                o[0] += 1
                o[1] += time.perf_counter() - t0
        return wrapper

    class NumpyProxy:
        """The numpy module, with a few functions timed when backward() itself (not a node) calls them."""
        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            return getattr(self._real, name)

    proxy = NumpyProxy(real_np)
    for fname in ("zeros_like", "zeros", "all", "isfinite"):
        setattr(proxy, fname, timed_np(getattr(real_np, fname), fname))

    G._backward_node = timed_node
    G.backward = timed_backward
    autograd.np = proxy
    device_weights.np = proxy          # zeros_for: backward() fills the gradient of a placeholder through it

    from tensorlang.compiler import TensorCompiler

    wall0 = time.perf_counter()
    ok = TensorCompiler().compile_and_execute(program_arg)
    wall = time.perf_counter() - wall0

    G._backward_node = orig_node
    G.backward = orig_backward
    autograd.np = real_np
    device_weights.np = real_np

    measured = state["passes"] - min(state["passes"], a.skip)
    if not measured:
        print(f"\nonly {state['passes']} backward pass(es) ran; nothing left after --skip {a.skip}", file=sys.stderr)
        return 1

    total = state["backward_s"]
    in_nodes = sum(v[1] for v in stats.values())
    named = sum(v[1] for v in outside.values())
    other = max(total - in_nodes - named, 0.0)
    used = dict(getattr(autograd._gpu_backward, "STATS", {}))   # backward calls that really ran on the GPU, all passes

    def on_gpu(op):
        kind = "matmul" if op in ("matmul", "mm", "bmm") else "gelu" if op == "gelu" else None
        return bool(kind and used.get(kind))

    print()
    print("=" * 78)
    print(f"backward by op type: {program.name}   (run ok={ok}, wall {wall:.2f} s)")
    print("=" * 78)
    print(f"TENSORLANG_GPU_BACKWARD={os.environ.get('TENSORLANG_GPU_BACKWARD', '(unset)')}"
          f"   passes timed: {measured} (first {min(state['passes'], a.skip)} skipped, {state['skipped_s']:.3f} s)"
          f"   nodes: {state['nodes']}")
    print(f"backward total {total:.3f} s   ({total / measured * 1e3:.1f} ms per pass, "
          f"{state['nodes'] / measured:.0f} nodes per pass)\n")

    print(f"{'op type':<22}{'calls':>7}{'total s':>9}{'share':>8}{'us/call':>9}{'elems/call':>12}")
    print("-" * 67)
    rows = sorted(stats.items(), key=lambda kv: -kv[1][1])
    for op, (calls, secs, elems) in rows[:a.top]:
        mark = " *" if on_gpu(op) else ""
        print(f"{op + mark:<22}{calls:>7}{secs:>9.3f}{secs / total:>8.1%}{secs / calls * 1e6:>9.0f}{elems / calls:>12.0f}")
    if len(rows) > a.top:
        rest = rows[a.top:]
        secs = sum(v[1] for _, v in rest)
        print(f"{'(' + str(len(rest)) + ' more op types)':<22}{sum(v[0] for _, v in rest):>7}{secs:>9.3f}{secs / total:>8.1%}")
    print("-" * 67)
    print(f"{'inside nodes, total':<22}{state['nodes']:>7}{in_nodes:>9.3f}{in_nodes / total:>8.1%}")
    if any(used.values()):
        print(f"  * ran on the GPU backward: {used.get('matmul', 0)} matmul and {used.get('gelu', 0)} gelu calls over all passes;"
              " everything else ran in NumPy")
    elif os.environ.get("TENSORLANG_GPU_BACKWARD", "") not in ("", "0"):
        print("  GPU backward was requested but not used (see any message above); everything ran in NumPy")

    print("\noutside the nodes, inside backward():")
    print(f"  {'total, outside the nodes':<44}{'':>7}{total - in_nodes:>9.3f}{(total - in_nodes) / total:>8.1%}"
          f"   ({(total - in_nodes) / measured * 1e3:.1f} ms per pass)")
    labels = {"zeros_like": "gradient for every tensor (np.zeros_like)",
              "zeros": "gradient for every tensor (np.zeros)",
              "all": "np.all (zero-skip check, overflow scan)",
              "isfinite": "np.isfinite (overflow scan)"}
    for key, text in labels.items():
        if key not in outside:
            continue
        calls, secs = outside[key]
        print(f"    {text:<42}{calls:>7}{secs:>9.3f}{secs / total:>8.1%}")
    print(f"    {'the rest (loop, zero-skip test, `.any()`, ...)':<42}{'':>7}{other:>9.3f}{other / total:>8.1%}")
    print("  (compare the 'total, outside the nodes' line between runs: the rows below it depend on which numpy calls the code uses)")

    outside_s = total - in_nodes
    placed = state["pre_s"] + state["between_s"] + state["post_s"]
    ms = lambda secs: secs / measured * 1e3                    # noqa: E731
    run_nodes = state["nodes"]
    graph_nodes = state["graph_nodes"]
    print("\noutside the nodes, by phase (ms per pass):")
    print(f"  graph nodes per pass {graph_nodes / measured:.0f}, run {run_nodes / measured:.0f}, "
          f"skipped {(graph_nodes - run_nodes) / measured:.0f} (zero gradient or inactive branch)")
    print(f"  {'before the first node that ran (tensor set, zeros, loss gradient)':<68}{ms(state['pre_s']):>7.2f}"
          f"{state['pre_s'] / outside_s:>8.1%}")
    print(f"  {'between nodes (zero-skip test, branch checks, the loop)':<68}{ms(state['between_s']):>7.2f}"
          f"{state['between_s'] / outside_s:>8.1%}")
    print(f"  {'after the last node that ran (overflow scan: np.isfinite, .all())':<68}{ms(state['post_s']):>7.2f}"
          f"{state['post_s'] / outside_s:>8.1%}")
    print(f"  {'timer overhead not placed above':<68}{ms(outside_s - placed):>7.2f}{(outside_s - placed) / outside_s:>8.1%}")
    print(f"  {'outside the nodes, total':<68}{ms(outside_s):>7.2f}")
    print(f"  the zero-skip `.any()`, replayed after each pass on the final gradients ({state['any_calls'] // measured} calls per pass, "
          f"{state['any_zero'] // measured} on all-zero gradients): {ms(state['any_s']):.2f} ms per pass")
    print("  (the replay runs on warmer caches than the real test did, and is not part of any figure above; "
          "it is a share of 'between nodes', not an extra)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
