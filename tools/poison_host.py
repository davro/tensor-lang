#!/usr/bin/env python3
"""Which kernel results does a program read on the host? One run per tensor, with that tensor's host copy poisoned (NaN).

    python3 tools/ddp_bench.py --layers 4 --dim 256 --seq 64 --keep         # leaves build/ddp_bench/bench_s5.tl
    python3 tools/poison_host.py build/ddp_bench/bench_s5.tl

Runs the program with the GPU backward and operand reuse on (TENSORLANG_GPU_BACKWARD=1, TENSORLANG_GPU_BACKWARD_REUSE=1) and
--cache-layers: twice as it is, once listing the float tensors it downloads, then once per tensor with only that tensor's
host copy poisoned (tensorlang/host_poison.py). Files that differ among the three unpoisoned runs are noise (the loss is summed
with atomicAdd) and are ignored. A tensor is "not read" if every other saved .npy file is byte-identical to the baseline and
the program prints no NaN that the baseline did not. The total of those is what a lazy
download could skip. A run takes a few seconds, so use a short program (bench_s5.tl, not bench_s25.tl). Run from the repository root.
"""
import argparse
import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tensorlang.kernel_cache import cache_key  # noqa: E402

CANDIDATE = re.compile(r"\[HOST POISON\] candidate (\S+) (\S+) (\d+) (\d+)")
# TENSORLANG_DEVICE_WEIGHTS skips the download that poisoning acts on, so with it every weight would look unread
CLEARED = ("TENSORLANG_GPU_BACKWARD_CHECK", "TENSORLANG_HOST_SYNC", "TENSORLANG_POISON_HOST", "TENSORLANG_DEVICE_WEIGHTS",
           "TENSORLANG_DEVICE_GRADIENTS")


def run_once(root, program, poison, run):
    out_dir = Path(root) / "cache" / cache_key(program, cwd=root)
    shutil.rmtree(out_dir, ignore_errors=True)
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    env.update({"TENSORLANG_GPU_BACKWARD": "1", "TENSORLANG_GPU_BACKWARD_REUSE": "1"})
    if poison:
        env["TENSORLANG_POISON_HOST"] = poison
    done = run([sys.executable, "tensorlang.py", "--cache-layers", str(program)], cwd=root, env=env,
               capture_output=True, text=True)
    text = (done.stdout or "") + (done.stderr or "")
    if done.returncode != 0:
        # a poisoned run may legitimately fail (a NaN read can stop the program): that counts as "read"
        return None, f"(exit code {done.returncode})\n{text}"
    files = {str(p.relative_to(out_dir)): p.read_bytes() for p in sorted(out_dir.rglob("*.npy"))}
    return files, text


def count_nan(text):
    return len(re.findall(r"\bnan\b", text, flags=re.IGNORECASE))


def noisy_files(*runs):
    """Names of the files that are not byte-identical across runs that are all unpoisoned (or missing from some)."""
    names = set().union(*runs)
    return {n for n in names if len({r.get(n) for r in runs}) > 1}


def same(base, files, base_text, text, noisy=frozenset()):
    """True if a run matches the baseline in every file outside `noisy` and prints no extra NaN."""
    if files is None or set(files) - noisy != set(base) - noisy:
        return False
    return all(files[n] == base[n] for n in base if n not in noisy) and count_nan(text) <= count_nan(base_text)


def size_of_difference(base, files, noisy=frozenset()):
    """How big the change is: the number of files that differ and the largest absolute difference (or NaN)."""
    if files is None:
        return "the run failed"
    changed = sorted(n for n in set(base) & set(files) if n not in noisy and base[n] != files[n])
    worst, nan_files = 0.0, 0
    for n in changed:
        try:
            a, b = np.load(io.BytesIO(base[n])), np.load(io.BytesIO(files[n]))
            if np.isnan(b).any() and not np.isnan(a).any():
                nan_files += 1
            elif a.shape == b.shape:
                worst = max(worst, float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)), initial=0.0)))
        except Exception:                           # noqa: BLE001 - not a readable .npy: just count the file
            pass
    if not changed:
        return "no saved file differs (it prints NaN)"
    return f"{len(changed)} files differ, max abs diff {worst:.1e}" + (f", NaN in {nan_files}" if nan_files else "")


def failure_detail(text, saved_to=None):
    """The exit code and last line of a failed run's output, and where all of it was saved."""
    lines = [l for l in text.splitlines() if l.strip()]
    code = lines[0] if lines and lines[0].startswith("(exit code") else "(exit code unknown)"
    last = lines[-1][:140] if lines else "no output"
    return f"run failed {code}: {last}" + (f"; full output in {saved_to}" if saved_to else "")


def why_not_same(base, files, base_text, text, noisy=frozenset()):
    """One line or a few saying how a run differs from the baseline."""
    if files is None:
        return "the run failed " + "\n".join(text.rstrip().splitlines()[:1] + ["  ..."] + text.rstrip().splitlines()[-12:])
    changed = sorted(n for n in set(base) | set(files) if n not in noisy and base.get(n) != files.get(n))
    if changed:
        return f"{len(changed)} saved files differ, e.g. {', '.join(changed[:5])}"
    return f"it prints {count_nan(text)} NaN, the baseline {count_nan(base_text)}"


def main(argv=None, run=subprocess.run, root=ROOT, out=sys.stdout):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("program", help="a .tl file, relative to the repository root")
    ap.add_argument("--repeat", type=int, default=1, help="runs per tensor; a tensor that is read in only some is 'flaky'")
    ap.add_argument("--only", help="comma-separated tensor names to test instead of every candidate")
    a = ap.parse_args(argv)
    if not (Path(root) / a.program).is_file():
        print(f"no such program: {a.program}", file=sys.stderr)
        return 2

    def say(text):
        print(text, file=out, flush=True)

    base, base_text = run_once(root, a.program, "", run)
    again, _ = run_once(root, a.program, "", run)
    if base is None or again is None or not base:
        say("FAIL the baseline run failed or left no .npy files")
        return 1
    listed, text = run_once(root, a.program, "list", run)
    if listed is None:
        say("FAIL listing the candidates failed: " + why_not_same(base, listed, base_text, text))
        return 1
    # Three runs with nothing poisoned. Whatever differs between them is noise (the cross-entropy loss is summed with
    # atomicAdd, so its last bits vary), and is left out of every comparison below.
    noisy = noisy_files(base, again, listed)
    if len(noisy) * 10 > len(base):                     # more than a tenth of the files
        say(f"FAIL {len(noisy)} of {len(base)} files differ between runs with nothing poisoned ({', '.join(sorted(noisy)[:5])}); "
            "nothing can be compared")
        return 1
    if noisy:
        say(f"ignoring {len(noisy)} files that vary between unpoisoned runs: {', '.join(sorted(noisy)[:5])}")
    if not same(base, listed, base_text, text, noisy):
        say("FAIL listing the candidates changed the results: " + why_not_same(base, listed, base_text, text, noisy))
        return 1
    candidates = {m[1]: (m[2], int(m[3]), int(m[4])) for m in CANDIDATE.finditer(text)}
    if a.only:
        candidates = {n: candidates[n] for n in a.only.split(",") if n in candidates}
    if not candidates:
        say("FAIL the program downloads no float tensors")
        return 1

    rows = []
    for i, (name, (kind, nbytes, calls)) in enumerate(sorted(candidates.items()), 1):
        reads, detail = 0, ""
        for _ in range(max(1, a.repeat)):
            files, text = run_once(root, a.program, name, run)
            if not same(base, files, base_text, text, noisy):
                reads += 1
                if files is None:
                    saved = Path(root) / "build" / "poison_host_failures" / f"{name}_{reads}.txt"
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_text(text)
                    detail = failure_detail(text, saved.relative_to(root))
                else:
                    detail = size_of_difference(base, files, noisy)
        runs = max(1, a.repeat)
        verdict = ("never read" if reads == 0 else
                   f"READ on the host ({detail})" if reads == runs else
                   f"FLAKY: read in {reads} of {runs} runs ({detail})")
        rows.append((name, kind, nbytes * calls, reads))
        say(f"[{i}/{len(candidates)}] {name:<28} {kind:<8} {nbytes * calls / 1e6:8.2f} MB  {verdict}")

    total = sum(r[2] for r in rows)
    for kind in ("params", "forward"):
        part = [r for r in rows if r[1] == kind]
        unread = sum(r[2] for r in part if r[3] == 0)
        say(f"{kind:<8} {len(part):>4} tensors, {sum(r[2] for r in part) / 1e6:8.2f} MB downloaded, "
            f"{unread / 1e6:8.2f} MB of it never read ({sum(1 for r in part if r[3] == 0)} tensors)")
    unread = sum(r[2] for r in rows if r[3] == 0)
    flaky = sum(r[2] for r in rows if 0 < r[3] < max(1, a.repeat))
    say(f"total    {len(rows):>4} tensors, {total / 1e6:8.2f} MB downloaded, {unread / 1e6:8.2f} MB never read "
        f"({100 * unread / total:.0f}%)" if total else "nothing downloaded")
    if flaky:
        say(f"{flaky / 1e6:.2f} MB belongs to tensors whose verdict changed between repeats")
    say("a verdict holds for this program and these settings; a read that changes no saved tensor and prints no NaN is not seen")
    return 0


if __name__ == "__main__":
    sys.exit(main())
