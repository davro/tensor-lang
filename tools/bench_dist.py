#!/usr/bin/env python3
"""How long does the gradient exchange take on its own, with no GPU and no training?

    python3 tools/bench_dist.py                     # 2 ranks, the gradient set of the default ddp_bench model (4 layers, d 128)
    python3 tools/bench_dist.py --dim 256 --vocab 512
    python3 tools/bench_dist.py --ranks 4 --iters 100

It starts N processes on this machine, connects them with tensorlang.dist exactly as --ddp does, and times, per call and as
the median over --iters calls:

    average_gradients   what a data-parallel step calls after backward(): pack, one all_reduce, unpack
    pack + unpack       the same call with a single-process communicator, so no sockets: the Python and NumPy cost alone
    all_reduce (flat)   one all_reduce of the same bytes as a single float32 array
    barrier             a collective with no payload: the round-trip cost of the star topology

Compare the first line with the 'exchange + synchronisation' line of tools/ddp_bench.py. If this is a few milliseconds and
ddp_bench says tens, the exchange itself is not the cost and the time is going elsewhere (waiting for the slower rank, or work
the data-parallel path does outside dist.py). Run it on an otherwise idle machine.
"""
import argparse
import multiprocessing as mp
import socket
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)


def gradient_shapes(a):
    """Shapes of the micro-GPT parameters of this size, in the order make_micro_gpt_train makes them."""
    import ddp_check as dc
    cfg = argparse.Namespace(layers=a.layers, dim=a.dim, seq=a.seq, vocab=a.vocab, ff_mult=a.ff_mult,
                             lr=0.001, seed=3, init_std=0.05, steps=1)
    return {k: v.shape for k, v in dc.micro_gpt().make_params(cfg).items()}


def timed(fn, iters):
    out = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def worker(rank, world, port, shapes, iters, queue):
    from tensorlang import dist
    env = dict(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    comm = dist.init(env, timeout=60.0)
    rng = np.random.default_rng(rank)
    grads = {k: rng.standard_normal(s).astype(np.float32) for k, s in shapes.items()}
    flat = np.concatenate([g.ravel() for g in grads.values()])
    local = dist.LocalComm()
    for _ in range(5):                                       # warm-up: connections, allocator, caches
        dist.average_gradients(comm, grads)
        comm.all_reduce(flat)
        comm.barrier()
    result = {
        "average_gradients": timed(lambda: dist.average_gradients(comm, grads), iters),
        "pack + unpack (no sockets)": timed(lambda: dist.average_gradients(local, grads), iters),
        "all_reduce (flat)": timed(lambda: comm.all_reduce(flat), iters),
        "barrier": timed(comm.barrier, iters),
    }
    comm.barrier()
    comm.close()
    queue.put((rank, flat.nbytes, result))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(a):
    shapes = gradient_shapes(a)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target=worker, args=(r, a.ranks, port, shapes, a.iters, queue)) for r in range(a.ranks)]
    for p in procs:
        p.start()
    results = {}
    for _ in procs:
        rank, nbytes, res = queue.get(timeout=600)
        results[rank] = res
    for p in procs:
        p.join(timeout=30)
    return results, nbytes, len(shapes)


def report(results, nbytes, n_tensors, ranks):
    lines = [f"{n_tensors} gradients, {nbytes / 1e6:.2f} MB (float32), {ranks} ranks over loopback TCP; ms per call, median (min-max)"]
    for name in next(iter(results.values())):
        cells = []
        for r in sorted(results):
            v = [x * 1e3 for x in results[r][name]]
            cells.append(f"rank {r}: {statistics.median(v):7.2f} ({min(v):.2f}-{max(v):.2f})")
        lines.append(f"  {name:<28}" + "   ".join(cells))
    med = statistics.median(x * 1e3 for x in results[0]["all_reduce (flat)"])
    lines.append(f"  all_reduce moves {nbytes / 1e6:.2f} MB to rank 0 and back: about {2 * nbytes / 1e6 / (med / 1e3):.0f} MB/s of payload")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--ff-mult", type=int, default=4)
    a = ap.parse_args(argv)
    results, nbytes, n = run(a)
    print("\n".join(report(results, nbytes, n, a.ranks)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
