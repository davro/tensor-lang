"""Are the operands of the GPU backward already on the device? (TENSORLANG_GPU_BACKWARD_CHECK=1, opt-in)

The GPU backward of matmul and gelu uploads its operands from the host. Reading the buffers the forward kernels left on the
device would save those copies, but only if each holds the same bytes as the host array. This check measures that and changes
nothing else: at every backward call the GPU handled, each operand's device buffer is downloaded and compared byte for byte
with the array the call used. One summary is printed at exit.

What a match is worth depends on the backward site. After the backward() of a loop body the host copies are the ones kept
since the forward kernels ran, so the comparison is a real one. A backward() elsewhere first downloads every device buffer, so
its operands match by construction. The same holds for a run with TENSORLANG_HOST_SYNC=full or =check.

TENSORLANG_GPU_BACKWARD_REUSE=1 (opt-in) acts on it: the GPU backward reads an operand's device buffer instead of uploading
the host array, when dtype and shape are the same. With the check also on, the bytes are compared first and anything but a
match is uploaded. Without it the buffer is trusted. A summary is printed at exit.
"""
import atexit
import os

import numpy as np

from tensorlang import device_weights, gpu_backward

ENV = "TENSORLANG_GPU_BACKWARD_CHECK"
TAG = "[OPERAND CHECK]"
OUTCOMES = ("match", "differ", "no device buffer", "other layout", "read failed", "no host copy")
# "no host copy": a TENSORLANG_DEVICE_WEIGHTS placeholder; there are no host bytes to compare, and the buffer is the source

COUNTS = {}                     # (outcome, op, tensor name) -> times
_registered = False

REUSE_ENV = "TENSORLANG_GPU_BACKWARD_REUSE"
REUSE_TAG = "[OPERAND REUSE]"
REUSE = {}                      # (reused: bool, op, tensor name) -> times
_reuse_registered = False


def enabled():
    return os.environ.get(ENV, "") not in ("", "0")


def reset():
    COUNTS.clear()
    REUSE.clear()


def compare(name, host, env, gpu_allocs, np_dtype, cuda):
    """The outcome (one of OUTCOMES) for the operand `name`, whose host array is `host`."""
    if name not in gpu_allocs or name not in env:
        return "no device buffer"
    if device_weights.is_resident(host):
        return "no host copy"
    host = np.ascontiguousarray(host)
    dtype = np_dtype(env, name)
    size = int(np.prod([int(d) for d in env[name]["shape"]]))
    if dtype != host.dtype or size != host.size:
        return "other layout"           # not downloaded: the buffer may be smaller than the host array
    fresh = np.empty(host.shape, dtype=host.dtype)
    try:
        cuda.memcpy_dtoh(fresh, gpu_allocs[name])
    except Exception:                   # noqa: BLE001 - a diagnostic must not end the backward pass
        return "read failed"
    return "match" if fresh.tobytes() == host.tobytes() else "differ"


def arm(env, gpu_allocs, np_dtype, cuda):
    """The hook for ComputationGraph.operand_check during one backward pass, or None when the check is off."""
    global _registered
    if not enabled():
        return None
    if not _registered:
        _registered = True
        atexit.register(lambda: print(report()))
    if not gpu_backward.enabled():
        return None                     # report() says why nothing was checked

    def hook(op, name, host):
        key = (compare(name, host, env, gpu_allocs, np_dtype, cuda), op, name)
        COUNTS[key] = COUNTS.get(key, 0) + 1

    return hook


def report():
    total = {o: sum(n for (outcome, _, _), n in COUNTS.items() if outcome == o) for o in OUTCOMES}
    checked = sum(total.values())
    lines = [f"{TAG} {checked} operands checked: " + ", ".join(f"{total[o]} {o}" for o in OUTCOMES)]
    if not checked:
        why = ("no matmul or gelu backward ran on the GPU" if gpu_backward.enabled()
               else f"the GPU backward is off (set {gpu_backward.ENV}=1)")
        lines.append(f"{TAG}   nothing was checked: {why}")
    if total["no host copy"]:
        lines.append(f"{TAG}   {total['no host copy']} operands had no host copy to compare "
                     f"({device_weights.ENV} kept them on the device): not checked, not a match")
    for (outcome, op, name), n in sorted(COUNTS.items()):
        if outcome not in ("match", "no host copy"):
            lines.append(f"{TAG}   {outcome}: {op} operand '{name}' ({n} times)")
    return "\n".join(lines)


def reuse_enabled():
    return os.environ.get(REUSE_ENV, "") not in ("", "0")


def arm_reuse(env, gpu_allocs, np_dtype, cuda):
    """The hook for ComputationGraph.operand_buffer during one backward pass, or None when reuse is off."""
    global _reuse_registered
    if not reuse_enabled():
        return None
    if not _reuse_registered:
        _reuse_registered = True
        atexit.register(lambda: print(reuse_report()))
    if not gpu_backward.enabled():
        return None

    def find(op, name, host):
        usable = (name in gpu_allocs and name in env
                  and np_dtype(env, name) == host.dtype
                  and tuple(int(d) for d in env[name]["shape"]) == host.shape)
        if usable and enabled():
            usable = compare(name, host, env, gpu_allocs, np_dtype, cuda) in ("match", "no host copy")
        REUSE[(usable, op, name)] = REUSE.get((usable, op, name), 0) + 1
        return gpu_allocs[name] if usable else None

    return find


def reuse_report():
    reused = sum(n for (hit, _, _), n in REUSE.items() if hit)
    uploaded = sum(n for (hit, _, _), n in REUSE.items() if not hit)
    lines = [f"{REUSE_TAG} {reused} operands read from the device, {uploaded} uploaded"]
    if not gpu_backward.enabled():
        lines.append(f"{REUSE_TAG}   the GPU backward is off (set {gpu_backward.ENV}=1)")
    for (hit, op, name), n in sorted(REUSE.items()):
        if not hit:
            lines.append(f"{REUSE_TAG}   uploaded: {op} operand '{name}' ({n} times)")
    return "\n".join(lines)
