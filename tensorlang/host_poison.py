"""Which host copies of kernel results does a program actually read? (TENSORLANG_POISON_HOST, a diagnostic)

Every kernel result is downloaded to the host right after its kernel (_save_kernel_result). A lazy download would skip those
the host never reads. This finds them by experiment: a poisoned result keeps its shape and dtype on the host, but every
element is NaN. If the program's results do not change, nothing read that tensor's contents on the host (shape and dtype
reads are harmless). The device buffer is untouched, and so is the value saved by --cache-layers, which is written first.

    TENSORLANG_POISON_HOST=list         poison nothing; report each float tensor that is downloaded, with its size
    TENSORLANG_POISON_HOST=all          poison every float kernel result
    TENSORLANG_POISON_HOST=a,b,c        poison only the tensors with these names

tools/poison_host.py drives this, one tensor per run. Integer tensors are never poisoned. A read that changes neither a saved
tensor nor what the program prints is not seen, so a "never read" verdict holds for the programs and settings it was run with.
"""
import atexit
import os

import numpy as np

ENV = "TENSORLANG_POISON_HOST"
TAG = "[HOST POISON]"

CANDIDATES = {}                 # name -> {"class", "bytes", "calls"}
POISONED = {}                   # name -> times
_registered = False


def mode():
    return os.environ.get(ENV, "").strip()


def reset():
    CANDIDATES.clear()
    POISONED.clear()


def kernel_class(op_type):
    """"params" for an optimizer update, "forward" for everything else."""
    return "params" if str(op_type).endswith("_update") else "forward"


def apply(name, op_type, output):
    """The host value to keep for kernel result `name`: `output` itself, or NaNs of its shape and dtype."""
    global _registered
    chosen = mode()
    if not chosen:
        return output
    if not _registered:
        _registered = True
        atexit.register(lambda: print(report()))
    if not np.issubdtype(output.dtype, np.floating):
        return output
    entry = CANDIDATES.setdefault(name, {"class": kernel_class(op_type), "bytes": int(output.nbytes), "calls": 0})
    entry["calls"] += 1
    if chosen == "list" or (chosen != "all" and name not in chosen.split(",")):
        return output
    POISONED[name] = POISONED.get(name, 0) + 1
    return np.full(output.shape, np.nan, dtype=output.dtype)


def report():
    chosen = mode()
    total = sum(e["bytes"] * e["calls"] for e in CANDIDATES.values())
    lines = [f"{TAG} mode {chosen!r}: {len(CANDIDATES)} float tensors downloaded ({total / 1e6:.2f} MB), "
             f"{sum(POISONED.values())} downloads poisoned"]
    if chosen == "list":
        for name, e in sorted(CANDIDATES.items()):
            lines.append(f"{TAG} candidate {name} {e['class']} {e['bytes']} {e['calls']}")
    return "\n".join(lines)
