#!/usr/bin/env python3
"""How fast can each GPU copy to and from host memory, alone and with every GPU copying at once?

    python3 tools/pcie_bandwidth.py                 # 256 MB buffers, 3 s per measurement
    python3 tools/pcie_bandwidth.py --mb 64 --seconds 5

The GPU backward copies operands up and gradients down on every op, so these copies set a floor on its step time. For each
GPU this times host-to-device and device-to-host copies of one buffer in a loop, with ordinary (pageable) NumPy memory, which
is what the GPU backward uses, and with pinned memory, which is the best the link can do. It runs each GPU on its own first,
then all GPUs at the same moment, so you can see both the speed of each link and whether the cards slow each other down by
sharing the host (root complex, memory). It also prints the power state, PCIe generation and width each GPU reports while it
copies.

    alone vs together   if 'together' is much lower than 'alone', the GPUs share a bottleneck
    state, gen, width   a card that shows gen 1 (about 4 GB/s at x16) while copying is running its link at half speed. The link
                        generation follows the card's power state, and a copy-only load may leave a card in a low state (P8)
                        that real kernels would not: if a GPU shows P8 and gen 1 here, check it again during a real
                        run (nvidia-smi --query-gpu=index,pstate,pcie.link.gen.current --format=csv -l 1) before blaming the slot

Uses pycuda, no TensorLang code. Run it on an idle machine.
"""
import argparse
import json
import subprocess
import sys
import time


def worker(index, mb, seconds, start_at):
    """One GPU: wait until start_at, copy for `seconds`, print a JSON result. Runs in its own process."""
    import numpy as np
    import pycuda.driver as drv

    drv.init()
    ctx = drv.Device(index).make_context()
    try:
        n = mb * 1024 * 1024 // 4
        dptr = drv.mem_alloc(n * 4)
        kinds = {
            "pageable": (np.ones(n, dtype=np.float32), np.empty(n, dtype=np.float32)),
            "pinned": (drv.pagelocked_empty(n, dtype=np.float32), drv.pagelocked_empty(n, dtype=np.float32)),
        }
        for src, _ in kinds.values():
            src[:] = 1.0
        for src, dst in kinds.values():                      # warm-up: first copies pay for allocation and clock ramp-up
            drv.memcpy_htod(dptr, src)
            drv.memcpy_dtoh(dst, dptr)
        delay = start_at - time.time()
        if delay > 0:
            time.sleep(delay)
        result = {"index": index}
        per_kind = seconds / len(kinds)
        for kind, (src, dst) in kinds.items():
            for direction in ("htod", "dtoh"):
                moved, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < per_kind / 2:
                    if direction == "htod":
                        drv.memcpy_htod(dptr, src)
                    else:
                        drv.memcpy_dtoh(dst, dptr)
                    moved += n * 4
                result[f"{kind}_{direction}"] = moved / (time.perf_counter() - t0) / 1e9
        print(json.dumps(result))
    finally:
        ctx.pop()


def gpu_count():
    import pycuda.driver as drv
    drv.init()
    return drv.Device.count()


def link_state(index):
    """(performance state, generation, width) the driver reports for this GPU right now, or None."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index),
                              "--query-gpu=pstate,pcie.link.gen.current,pcie.link.width.current",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        pstate, gen, width = [x.strip() for x in out.split(",")]
        return pstate, gen, width
    except Exception:
        return None


def launch(indices, mb, seconds, warmup=6.0):
    """Start one worker process per index so they all begin copying at the same moment; return their results by index.
    While they copy, sample the link generation and width of each GPU."""
    start_at = time.time() + warmup
    procs = {i: subprocess.Popen([sys.executable, __file__, "--worker", str(i), "--mb", str(mb), "--seconds", str(seconds),
                                  "--start-at", repr(start_at)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for i in indices}
    time.sleep(max(0.0, start_at - time.time()) + seconds / 2)
    links = {i: link_state(i) for i in indices}
    results = {}
    for i, p in procs.items():
        out, err = p.communicate(timeout=300)
        if p.returncode != 0:
            sys.exit(f"GPU {i}: worker failed\n{err[-1500:]}")
        results[i] = json.loads(out.strip().splitlines()[-1])
        results[i]["link"] = links[i]
    return results


def report(alone, together):
    lines = [f"  {'':<22}{'host to GPU':>14}{'GPU to host':>14}      power state, PCIe generation and width while copying"]
    for i in sorted(alone):
        for kind in ("pageable", "pinned"):
            a_h, a_d = alone[i][f"{kind}_htod"], alone[i][f"{kind}_dtoh"]
            t_h, t_d = together[i][f"{kind}_htod"], together[i][f"{kind}_dtoh"]
            link_a = "%s, gen %s x%s" % tuple(alone[i]["link"]) if alone[i].get("link") else "unknown"
            link_t = "%s, gen %s x%s" % tuple(together[i]["link"]) if together[i].get("link") else "unknown"
            lines.append(f"  GPU {i} {kind:<9} alone {a_h:>8.2f} GB/s{a_d:>9.2f} GB/s      {link_a}")
            lines.append(f"  {'':<10}{'':<9} together {t_h:>6.2f} GB/s{t_d:>9.2f} GB/s      {link_t}"
                         f"   ({100 * t_h / a_h:.0f}% / {100 * t_d / a_d:.0f}% of alone)")
    return lines


def main(argv=None, launcher=launch, counter=gpu_count):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mb", type=int, default=256, help="buffer size in MB (default 256)")
    ap.add_argument("--seconds", type=float, default=3.0, help="seconds per measurement (default 3)")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--start-at", type=float, default=0.0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker is not None:
        worker(a.worker, a.mb, a.seconds, a.start_at)
        return 0
    n = counter()
    if n < 1:
        sys.exit("no CUDA device found")
    print(f"{n} GPU(s); {a.mb} MB buffers, {a.seconds:g} s per measurement\n")
    alone = {}
    for i in range(n):
        alone.update(launcher([i], a.mb, a.seconds))
    together = launcher(list(range(n)), a.mb, a.seconds) if n > 1 else alone
    print("\n".join(report(alone, together)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
