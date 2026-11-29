#!/usr/bin/env python3
"""How many bytes does a TensorLang run copy between host and GPU, and how long do the copies take?

    python3 tools/count_copies.py --steps 25 build/ddp_bench/bench_s25.tl
    TENSORLANG_GPU_BACKWARD=1 python3 tools/count_copies.py --steps 25 build/ddp_bench/bench_s25.tl
    python3 tools/count_copies.py --steps 25 --gpu 1 build/ddp_bench/bench_s25.tl      # extra arguments go to tensorlang.py

It runs tensorlang.py in this process with pycuda's memcpy_htod and memcpy_dtoh wrapped, then prints, for each direction and
size class, the number of calls, the bytes, the time spent in them and the speed they reached. Small copies (shape and index
arrays) cost latency, not bandwidth; the large ones are the operands and gradients. With --steps N it also prints per step.
Below the totals it lists the call sites (file, line, function, and the caller of that function) that copied the most bytes, so you can see which part of the code
the volume comes from; --top N changes how many (default 12). Run it on one process (not with --ddp: the launcher starts its workers as separate processes, and each does the same copying
per step as one process does). The program's own output is printed first.

The time includes everything the call waits for, so a copy that follows a kernel also waits for the kernel; the table is for the
order of magnitude and for comparing against the host-device speeds of tools/pcie_bandwidth.py, not a ledger.
"""
import argparse
import collections
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASSES = (("< 4 KB", 4 * 1024), ("4 KB to 1 MB", 1024 * 1024), (">= 1 MB", float("inf")))


def classify(nbytes):
    for label, limit in CLASSES:
        if nbytes < limit:
            return label
    return CLASSES[-1][0]


class Counter:
    def __init__(self):
        self.stats = collections.defaultdict(lambda: [0, 0, 0.0])      # (direction, class) -> calls, bytes, seconds
        self.sites = collections.defaultdict(lambda: [0, 0, 0.0])      # (direction, "file:line function") -> same

    def wrap(self, driver, name, direction, host_arg):
        original = getattr(driver, name, None)
        if original is None:
            return

        def counted(*args, **kwargs):
            host = args[host_arg] if len(args) > host_arg else None
            nbytes = int(getattr(host, "nbytes", 0) or 0)
            caller = sys._getframe(1)
            site = f"{Path(caller.f_code.co_filename).name}:{caller.f_lineno} {caller.f_code.co_name}"
            if caller.f_back is not None:                  # a helper such as upload() is one line: say who called it
                outer = caller.f_back
                site += f" < {Path(outer.f_code.co_filename).name}:{outer.f_lineno} {outer.f_code.co_name}"
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                for table, key in ((self.stats, (direction, classify(nbytes))), (self.sites, (direction, site))):
                    entry = table[key]
                    entry[0] += 1
                    entry[1] += nbytes
                    entry[2] += elapsed

        setattr(driver, name, counted)

    def install(self, driver):
        self.wrap(driver, "memcpy_htod", "host to GPU", 1)           # memcpy_htod(device, host)
        self.wrap(driver, "memcpy_dtoh", "GPU to host", 0)           # memcpy_dtoh(host, device)
        self.wrap(driver, "memcpy_htod_async", "host to GPU", 1)     # these time only the enqueue
        self.wrap(driver, "memcpy_dtoh_async", "GPU to host", 0)


def report(stats, steps=None):
    lines = [f"  {'':<12}{'size class':<14}{'calls':>9}{'MB':>10}{'seconds':>9}{'GB/s':>8}"]
    totals = {}
    for direction in ("host to GPU", "GPU to host"):
        for label, _ in CLASSES:
            calls, nbytes, seconds = stats.get((direction, label), (0, 0, 0.0))
            if not calls:
                continue
            rate = f"{nbytes / seconds / 1e9:8.2f}" if seconds > 0 and nbytes else f"{'':>8}"
            lines.append(f"  {direction:<12}{label:<14}{calls:>9,}{nbytes / 1e6:>10.1f}{seconds:>9.3f}{rate}")
            t = totals.setdefault(direction, [0, 0, 0.0])
            t[0] += calls; t[1] += nbytes; t[2] += seconds
    all_calls = sum(t[0] for t in totals.values())
    all_bytes = sum(t[1] for t in totals.values())
    all_seconds = sum(t[2] for t in totals.values())
    lines.append(f"  total: {all_calls:,} copies, {all_bytes / 1e6:.1f} MB, {all_seconds:.3f} s inside the copy calls")
    if steps:
        lines.append(f"  per step ({steps} steps): {all_calls / steps:,.0f} copies, {all_bytes / steps / 1e6:.2f} MB "
                     f"({totals.get('host to GPU', [0, 0])[1] / steps / 1e6:.2f} up, "
                     f"{totals.get('GPU to host', [0, 0])[1] / steps / 1e6:.2f} down), "
                     f"{all_seconds / steps * 1e3:.1f} ms inside the copy calls")
    return lines


def report_sites(sites, steps=None, top=12):
    """The call sites that copied the most bytes: calls, MB, seconds, average size, and per step when steps is given."""
    ranked = sorted(sites.items(), key=lambda item: -item[1][1])[:top]
    if not ranked:
        return []
    per = " MB/step" if steps else ""
    lines = [f"  {'':<12}{'call site (and its caller)':<76}{'calls':>9}{'MB':>9}{'avg KB':>9}{'seconds':>9}" + (f"{per:>10}" if steps else "")]
    for (direction, site), (calls, nbytes, seconds) in ranked:
        row = (f"  {direction:<12}{site:<76}{calls:>9,}{nbytes / 1e6:>9.1f}{nbytes / max(calls, 1) / 1024:>9.1f}{seconds:>9.3f}")
        if steps:
            row += f"{nbytes / steps / 1e6:>10.2f}"
        lines.append(row)
    return lines


def main(argv=None, driver=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], usage="count_copies.py [--steps N] program.tl [tensorlang.py arguments]")
    ap.add_argument("--steps", type=int, help="the number of training steps in the program, for the per-step lines")
    ap.add_argument("--top", type=int, default=12, help="how many call sites to list (default 12)")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    ap.add_argument("args", nargs=argparse.REMAINDER, help="the program and any tensorlang.py arguments")
    a = ap.parse_args(argv)
    if not a.args:
        ap.error("give the program to run")
    if driver is None:
        import pycuda.driver as driver
    counter = Counter()
    counter.install(driver)
    root = Path(a.root).resolve()
    old_argv, old_cwd = sys.argv, Path.cwd()
    import os
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv = ["tensorlang.py", *a.args]
    status = 0
    try:
        runpy.run_path(str(root / "tensorlang.py"), run_name="__main__")
    except SystemExit as exc:
        status = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
    print("\nhost-device copies in this run:")
    print("\n".join(report(counter.stats, a.steps)))
    sites = report_sites(counter.sites, a.steps, a.top)
    if sites:
        print(f"\nthe {min(a.top, len(counter.sites))} call sites that copied the most bytes:")
        print("\n".join(sites))
    return status


if __name__ == "__main__":
    sys.exit(main())
