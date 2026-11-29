#!/usr/bin/env python3
"""How much faster is data-parallel training once the gradient exchange is paid for?

    python3 tools/ddp_bench.py                          # micro-GPT, GPU backward, 1 process vs 2 ranks on 2 GPUs
    python3 tools/ddp_bench.py --backward both          # NumPy backward as well
    python3 tools/ddp_bench.py --layers 2 --dim 64 --seq 32     # a smaller model
    python3 tools/ddp_bench.py --ranks 2 --same-gpu     # development: ranks share one GPU (the speed-up means nothing)
    python3 tools/ddp_bench.py --keep                   # leave build/ddp_bench and its cache for inspection

Every worker trains the same micro-GPT (make_micro_gpt_train.py) for the same number of Adam steps on a sequence of its own,
so N workers do N times the work of one per step. Three things are timed, each as a wall-clock difference between a long run
and a short run of the same program (so process start-up, the kernel build, weight upload and the start-up broadcast cancel):

    single         one ordinary process (no --ddp)
    independent    N unrelated processes at the same time, one per GPU, no exchange: the ceiling, and a measure of what two
                   workers cost each other (shared CPU, PCIe, the machine) before any gradient is exchanged
    ddp            --ddp --nproc N: the same N workers plus the gradient exchange and the overflow agreement.
                   Its step time is read from the run itself (TENSORLANG_DIST_PROFILE=1 prints the median time between
                   gradient exchanges), which leaves out start-up; --ddp-by-difference uses the run difference instead.

    work ratio     N * single / workers: how many times the work of one process gets done per unit time (N is perfect)
    exchange cost  ddp - independent, per step: what the exchange and synchronisation add

It does not time inside the exchange; that needs a counter in tensorlang/dist.py. The gradient size per step is printed so the
exchange cost can be put against bytes. Each configuration is run once to warm the cache, then --repeats times, and the median
is reported with the range. Run it on an otherwise idle machine from the repository root.
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import ddp_check as dc  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# Programs
# ----------------------------------------------------------------------------------------------------------------

def bench_config(a, steps):
    return argparse.Namespace(layers=a.layers, dim=a.dim, seq=a.seq, vocab=a.vocab, ff_mult=a.ff_mult,
                              lr=0.001, seed=3, init_std=0.05, steps=steps)


def write_bench(root, a, workers):
    """Write weights, per-rank sequences and the programs under root/build/ddp_bench.
    Returns (programs, parameter bytes) where programs[(kind, steps)] is a path (kind 'main') or a list of paths (kind 'ind')."""
    mg = dc.micro_gpt()
    cfg = bench_config(a, a.steps[0])
    params = mg.make_params(cfg)
    base = Path(root) / "build" / "ddp_bench"
    if base.exists():
        shutil.rmtree(base)
    data = base / "gpt"
    data.mkdir(parents=True)
    for r in range(workers):
        for k, v in params.items():
            np.save(data / f"{k}_{r}.npy", v)               # same start on every rank: the broadcast is not what is timed
        seq = np.random.default_rng(cfg.seed + 1000 + r).integers(0, cfg.vocab, cfg.seq + 1)
        np.save(data / f"idx_{r}.npy", seq[:-1].astype(np.float32))
        np.save(data / f"targets_{r}.npy", seq[1:].astype(np.float32))
    T = cfg.seq
    np.save(data / "mask.npy", np.where(np.arange(T)[:, None] >= np.arange(T)[None, :], 0.0, -1e9).astype(np.float32))

    rel = Path("build") / "ddp_bench"
    wdir = (rel / "gpt").as_posix()
    tok0 = np.load(data / "idx_0.npy")
    tgt0 = np.load(data / "targets_0.npy")
    programs = {}
    for steps in a.steps:
        text = mg.build(params, tok0, tgt0, bench_config(a, steps), wdir, None, True)
        text = dc.gpt_shard_program(text, wdir, params, True, saves=False)
        (base / f"bench_s{steps}.tl").write_text(text)
        programs[("main", steps)] = rel / f"bench_s{steps}.tl"
        copies = []
        for i in range(workers):                              # independent processes must not share a cache directory
            (base / f"bench_s{steps}_i{i}.tl").write_text(text)
            copies.append(rel / f"bench_s{steps}_i{i}.tl")
        programs[("ind", steps)] = copies
    return programs, sum(v.nbytes for v in params.values())


# ----------------------------------------------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------------------------------------------

def thread_env(env, workers):
    """cores / workers BLAS threads per process, unless the caller already set them (what the launcher does for --ddp)."""
    cores = max(1, (os.cpu_count() or 1) // workers)
    out = dict(env)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        out.setdefault(name, str(cores))
    return out


def execute(root, args, env, run):
    """Run tensorlang.py once. Returns (seconds, everything it printed); raises RuntimeError on a non-zero exit."""
    start = time.perf_counter()
    done = run([sys.executable, "tensorlang.py", *args], cwd=root, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    text = (done.stdout or "") + (done.stderr or "")
    if done.returncode != 0:
        raise RuntimeError(f"tensorlang.py {' '.join(args)} exited with {done.returncode}\n{text[-1500:]}")
    return elapsed, text


def timed(root, args, env, run):
    return execute(root, args, env, run)[0]


INTERVAL = re.compile(r"\[dist rank 0\][^\n]*step interval median ([0-9.]+) ms")


def ddp_interval(root, programs, env, run, workers, same_gpu, steps, repeats):
    """Step time of a data-parallel run as the profiler of tensorlang/dist.py reports it: the median time between two
    gradient exchanges on rank 0, from one run of the long program per repeat (after a warm-up).
    Returns (median, low, high) in seconds, or None when a run printed no such line."""
    flags = ["--ddp", "--nproc", str(workers)] + (["--ddp-same-gpu"] if same_gpu else [])
    profiled = dict(env, TENSORLANG_DIST_PROFILE="1")
    program = str(programs[("main", steps[1])])
    execute(root, [*flags, program], profiled, run)
    values = []
    for _ in range(repeats):
        _, text = execute(root, [*flags, program], profiled, run)
        found = INTERVAL.search(text)
        if not found:
            return None
        values.append(float(found.group(1)) / 1e3)
    return statistics.median(values), min(values), max(values)


def launcher_single(root, programs, env, run):
    return lambda steps: timed(root, [str(programs[("main", steps)])], env, run)


def launcher_ddp(root, programs, env, run, workers, same_gpu):
    flags = ["--ddp", "--nproc", str(workers)] + (["--ddp-same-gpu"] if same_gpu else [])
    return lambda steps: timed(root, [*flags, str(programs[("main", steps)])], env, run)


def launcher_independent(root, programs, env, run, workers, same_gpu):
    def go(steps):
        def one(i):
            e = thread_env(env, workers)
            e["CUDA_VISIBLE_DEVICES"] = "0" if same_gpu else str(i)
            return timed(root, [str(programs[("ind", steps)][i])], e, run)
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, range(workers)))
        return time.perf_counter() - start               # until the slowest one finishes
    return go


def per_step(launch, steps, repeats):
    """Warm both program sizes, then time short and long alternately. Returns seconds per step: (median, low, high)."""
    short, long_ = steps
    launch(short)
    launch(long_)
    values = []
    for _ in range(repeats):
        t_short, t_long = launch(short), launch(long_)
        values.append((t_long - t_short) / (long_ - short))
    return statistics.median(values), min(values), max(values)


def measure(root, a, backward, run=subprocess.run, base_env=None):
    """Returns (rows, parameter bytes); each row is a dict with label, workers, and seconds per step (median, low, high)."""
    root = Path(root)
    programs, nbytes = write_bench(root, a, max(a.ranks))
    env = dict(os.environ if base_env is None else base_env)
    env.pop("TENSORLANG_GPU_BACKWARD", None)
    if backward == "gpu":
        env["TENSORLANG_GPU_BACKWARD"] = "1"
    shutil.rmtree(root / "cache" / "build" / "ddp_bench", ignore_errors=True)

    rows = [dict(label="single", workers=1, t=per_step(launcher_single(root, programs, env, run), a.steps, a.repeats))]
    for n in a.ranks:
        if not a.no_independent:
            rows.append(dict(label="independent", workers=n,
                             t=per_step(launcher_independent(root, programs, env, run, n, a.same_gpu), a.steps, a.repeats)))
        t = None if a.ddp_by_difference else ddp_interval(root, programs, env, run, n, a.same_gpu, a.steps, a.repeats)
        source = "interval"
        if t is None:
            t = per_step(launcher_ddp(root, programs, env, run, n, a.same_gpu), a.steps, a.repeats)
            source = "difference" if a.ddp_by_difference else "fallback"
        rows.append(dict(label="ddp", workers=n, t=t, source=source))
    return rows, nbytes


def report(rows, nbytes):
    single = rows[0]["t"][0]
    lines = [f"  {'':<13}{'workers':>8}{'ms/step':>10}{'range':>17}{'work ratio':>12}{'efficiency':>12}"]
    for r in rows:
        med, lo, hi = r["t"]
        n = r["workers"]
        ratio = n * single / med if med > 0 else float("nan")
        lines.append(f"  {r['label']:<13}{n:>8}{med * 1e3:>10.1f}{f'{lo * 1e3:.1f}-{hi * 1e3:.1f}':>17}"
                     f"{ratio:>11.2f}x{ratio / n:>11.0%}")
    for n in sorted({r["workers"] for r in rows if r["label"] == "ddp"}):
        ddp = next(r for r in rows if r["label"] == "ddp" and r["workers"] == n)["t"][0]
        ind = [r for r in rows if r["label"] == "independent" and r["workers"] == n]
        if ind:
            cost = (ddp - ind[0]["t"][0]) * 1e3
            lines.append(f"  exchange + synchronisation, {n} ranks: {cost:+.1f} ms/step "
                         f"({cost / (ddp * 1e3):.0%} of a ddp step)")
    sources = {r["source"] for r in rows if r["label"] == "ddp"}
    if sources == {"interval"}:
        lines.append("  ddp step time: median interval between gradient exchanges, measured inside the run (no start-up)")
    elif "fallback" in sources:
        lines.append("  ddp step time: difference of two runs, because the profiler line was not found; "
                     "it includes start-up noise")
    elif sources:
        lines.append("  ddp step time: difference of two runs (as requested); it includes start-up noise")
    lines.append(f"  gradients: {nbytes / 1e6:.2f} MB per step per rank "
                 f"(float32; with rank 0 summing, each other rank sends and receives about this much)")
    return lines


def main(argv=None, run=subprocess.run):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranks", type=int, nargs="+", default=[2], help="worker counts to time (default 2)")
    ap.add_argument("--same-gpu", action="store_true", help="every worker on one GPU (development; the speed-up means nothing)")
    ap.add_argument("--backward", choices=("gpu", "numpy", "both"), default="gpu",
                    help="which backward (default gpu: that is what the speed claims are about)")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--ff-mult", type=int, default=4)
    ap.add_argument("--steps", type=int, nargs=2, default=[5, 25], metavar=("SHORT", "LONG"),
                    help="the two run lengths whose difference gives the step time (default 5 25)")
    ap.add_argument("--repeats", type=int, default=3, help="timed repetitions after a warm-up (default 3)")
    ap.add_argument("--ddp-by-difference", action="store_true",
                    help="time ddp as the difference of two runs instead of the profiler's step interval")
    ap.add_argument("--no-independent", action="store_true", help="skip the independent-processes baseline")
    ap.add_argument("--keep", action="store_true", help="keep build/ddp_bench and its cache")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.steps[1] <= a.steps[0]:
        ap.error("--steps needs SHORT < LONG")

    root = Path(a.root)
    modes = ["gpu", "numpy"] if a.backward == "both" else [a.backward]
    print(f"micro-GPT: {a.layers} layers, d {a.dim}, seq {a.seq}, vocab {a.vocab}, Adam; "
          f"step time from runs of {a.steps[0]} and {a.steps[1]} steps, median of {a.repeats}")
    status = 0
    for mode in modes:
        print(f"\n== {mode} backward ==")
        try:
            rows, nbytes = measure(root, a, mode, run=run)
        except RuntimeError as exc:
            print(f"  FAILED: {exc}")
            status = 1
            continue
        print("\n".join(report(rows, nbytes)))
    if not a.keep:
        shutil.rmtree(root / "build" / "ddp_bench", ignore_errors=True)
        shutil.rmtree(root / "cache" / "build" / "ddp_bench", ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
