#!/usr/bin/env python3
"""Does TENSORLANG_GPU_BACKWARD_REUSE change a program's results?

    python3 tools/compare_reuse.py build/ddp_bench/bench_s25.tl

Runs the program three times with the GPU backward and --cache-layers: twice with reuse off, once with it on. Every .npy
file the runs leave under cache/<program>/ is compared byte for byte. The two runs with reuse off must agree first, or a
difference in the third would mean nothing. The third must also report that it read operands from the device.
The program's cache directory is deleted before each run. Run from the repository root.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tensorlang.kernel_cache import cache_key  # noqa: E402

REUSE_LINE = re.compile(r"\[OPERAND REUSE\] (\d+) operands read from the device, (\d+) uploaded")


def run_once(root, program, reuse, run):
    out_dir = Path(root) / "cache" / cache_key(program, cwd=root)
    shutil.rmtree(out_dir, ignore_errors=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("TENSORLANG_GPU_BACKWARD_CHECK", "TENSORLANG_GPU_BACKWARD_REUSE", "TENSORLANG_HOST_SYNC")}
    env["TENSORLANG_GPU_BACKWARD"] = "1"
    if reuse:
        env["TENSORLANG_GPU_BACKWARD_REUSE"] = "1"
    done = run([sys.executable, "tensorlang.py", "--cache-layers", str(program)], cwd=root, env=env,
               capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"the run failed (exit {done.returncode}):\n{(done.stdout + done.stderr)[-2000:]}")
    files = {str(p.relative_to(out_dir)): p.read_bytes() for p in sorted(out_dir.rglob("*.npy"))}
    if not files:
        raise RuntimeError(f"the run left no .npy files under {out_dir}")
    return files, done.stdout


def differences(a, b):
    return sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))


def main(argv=None, run=subprocess.run, root=ROOT):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("program", help="a .tl file, relative to the repository root")
    a = ap.parse_args(argv)
    if not (Path(root) / a.program).is_file():
        print(f"no such program: {a.program}", file=sys.stderr)
        return 2
    try:
        off1, _ = run_once(root, a.program, False, run)
        off2, _ = run_once(root, a.program, False, run)
        on, text = run_once(root, a.program, True, run)
    except RuntimeError as exc:
        print(f"FAIL {exc}")
        return 1

    unstable = differences(off1, off2)
    if unstable:
        print(f"FAIL two runs with reuse off differ in {len(unstable)} files ({', '.join(unstable[:5])}); nothing compared")
        return 1
    found = REUSE_LINE.search(text)
    if not found or int(found[1]) == 0:
        print("FAIL the run with reuse on read no operand from the device")
        return 1
    print(f"reuse on: {found[1]} operands read from the device, {found[2]} uploaded")
    changed = differences(off1, on)
    if changed:
        print(f"FAIL {len(changed)} of {len(off1)} files differ with reuse on: {', '.join(changed[:10])}")
        return 1
    print(f"PASS all {len(off1)} .npy files are byte-identical with reuse off and on")
    return 0


if __name__ == "__main__":
    sys.exit(main())
