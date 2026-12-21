#!/usr/bin/env python3
"""Does a switch change a program's results? TENSORLANG_GPU_BACKWARD_REUSE (the default), TENSORLANG_DEVICE_WEIGHTS
or TENSORLANG_DEVICE_GRADIENTS.

    python3 tools/compare_reuse.py build/ddp_bench/bench_s25.tl
    python3 tools/compare_reuse.py --switch device-weights build/ddp_bench/bench_s25.tl

Runs the program three times with the GPU backward and --cache-layers: twice with the switch off, once with it on. Every
.npy file the runs leave under cache/<program>/ is compared byte for byte. The two runs with the switch off must agree first,
or a difference in the third would mean nothing. The third must also report that the switch acted (operands read from the
device; optimizer results kept on the device). --switch device-weights runs all three with reuse on, so that only the one
switch differs; --switch device-gradients runs all three with reuse and device weights on. Switches inherited from the shell are removed. The program's cache directory is deleted before each run.
Run from the repository root.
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
KEPT_LINE = re.compile(r"\[DEVICE WEIGHTS\] (\d+) optimizer results kept on the device; (\d+) downloaded later, "
                       r"for (\d+) parameters")
GRADIENTS_LINE = re.compile(r"\[DEVICE GRADIENTS\] on the device: (\d+) add, (\d+) matmul, (\d+) gelu, (\d+) layer_norm, (\d+) column sums; (\d+) gradients downloaded")

# name -> (variable the third run sets, variables all three runs set, label, evidence pattern, evidence description)
SWITCHES = {
    "reuse": ("TENSORLANG_GPU_BACKWARD_REUSE", {}, "reuse", REUSE_LINE,
              "{0} operands read from the device, {1} uploaded"),
    "device-weights": ("TENSORLANG_DEVICE_WEIGHTS", {"TENSORLANG_GPU_BACKWARD_REUSE": "1"}, "device weights", KEPT_LINE,
                       "{0} optimizer results kept on the device, {1} downloaded later for {2} parameters"),
    "device-gradients": ("TENSORLANG_DEVICE_GRADIENTS",
                         {"TENSORLANG_GPU_BACKWARD_REUSE": "1", "TENSORLANG_DEVICE_WEIGHTS": "1"}, "device gradients",
                         GRADIENTS_LINE, "on the device: {0} add, {1} matmul, {2} gelu, {3} layer_norm, {4} column sums; {5} gradients downloaded"),
}
REMOVED = ("TENSORLANG_GPU_BACKWARD_CHECK", "TENSORLANG_GPU_BACKWARD_REUSE", "TENSORLANG_HOST_SYNC",
           "TENSORLANG_DEVICE_WEIGHTS", "TENSORLANG_POISON_HOST", "TENSORLANG_DEVICE_GRADIENTS")


def run_once(root, program, on, run, switch="reuse"):
    variable, common = SWITCHES[switch][:2]
    out_dir = Path(root) / "cache" / cache_key(program, cwd=root)
    shutil.rmtree(out_dir, ignore_errors=True)
    env = {k: v for k, v in os.environ.items() if k not in REMOVED}
    env["TENSORLANG_GPU_BACKWARD"] = "1"
    env.update(common)
    if on:
        env[variable] = "1"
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
    ap.add_argument("--switch", choices=sorted(SWITCHES), default="reuse", help="what to compare (default: reuse)")
    a = ap.parse_args(argv)
    _, _, label, evidence, described = SWITCHES[a.switch]
    if not (Path(root) / a.program).is_file():
        print(f"no such program: {a.program}", file=sys.stderr)
        return 2
    try:
        off1, _ = run_once(root, a.program, False, run, a.switch)
        off2, _ = run_once(root, a.program, False, run, a.switch)
        on, text = run_once(root, a.program, True, run, a.switch)
    except RuntimeError as exc:
        print(f"FAIL {exc}")
        return 1

    unstable = differences(off1, off2)
    if unstable:
        print(f"FAIL two runs with {label} off differ in {len(unstable)} files ({', '.join(unstable[:5])}); nothing compared")
        return 1
    found = evidence.search(text)
    if not found or int(found[1]) == 0:
        print(f"FAIL the run with {label} on did not report that it acted")
        return 1
    print(f"{label} on: " + described.format(*found.groups()))
    changed = differences(off1, on)
    if changed:
        print(f"FAIL {len(changed)} of {len(off1)} files differ with {label} on: {', '.join(changed[:10])}")
        return 1
    print(f"PASS all {len(off1)} .npy files are byte-identical with {label} off and on")
    return 0


if __name__ == "__main__":
    sys.exit(main())
