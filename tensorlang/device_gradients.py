"""Gradients that stay on the device (TENSORLANG_DEVICE_GRADIENTS=1, opt-in; needs TENSORLANG_GPU_BACKWARD=1).

So far: the `add`, `matmul`, `gelu` and `layer_norm` nodes and the bookkeeping that would otherwise download their results at once. autograd's `gradients` dict
may hold a DeviceGradient: the DeviceResident placeholder of device_weights.py over a buffer of this module's own, so a NumPy
op that reads it downloads it, once. Unlike a weight's buffer, a gradient's buffer is NEVER written after the placeholder
exists. An accumulate writes a new buffer, which lets two tensors share one gradient without a copy and keeps every earlier
reference right. Buffers are released by garbage collection (they come from gpu_backward's pool).

What runs on the device: the results of the GPU backward's `matmul` and `gelu` (their kernels end in + 0.0f), which also
read an incoming device gradient in place; `layer_norm` over the last axis (its per-row mean, std and power stay on
the host, which has x); the sum over rows of a bias gradient (`add` of a (rows, cols) and a (cols,)); the incoming gradient of an `add` node (+ 0.0, so that -0.0 becomes +0.0 as in
the host's `zeros + g`), the sum of two device gradients, the zero-gradient skip test, the overflow scan of the device gradients (one
flag for all of them) and the copy into a `<w>_grad` buffer. Everything else reads the host copy. A NumPy op next to
one of these costs a copy that the host path may not have had, so only a connected chain gains.

Only float32 gradients. Off in debug mode.
"""
import atexit
import os

import numpy as np

from tensorlang import device_weights

ENV = "TENSORLANG_DEVICE_GRADIENTS"
TAG = "[DEVICE GRADIENTS]"

STATS = {"add": 0, "matmul": 0, "gelu": 0, "layer_norm": 0, "column_sum": 0, "downloaded": 0}
_registered = False


def enabled():
    return os.environ.get(ENV, "") not in ("", "0")


def reset():
    for key in STATS:
        STATS[key] = 0


def report():
    return (f"{TAG} on the device: {STATS['add']} add, {STATS['matmul']} matmul, {STATS['gelu']} gelu, "
            f"{STATS['layer_norm']} layer_norm, {STATS['column_sum']} column sums; "
            f"{STATS['downloaded']} gradients downloaded")


def count(kind):
    global _registered
    STATS[kind] += 1
    if not _registered:
        _registered = True
        atexit.register(lambda: print(report()))


class DeviceGradient(device_weights.DeviceResident):
    """A float32 gradient whose values are in a device buffer."""

    __slots__ = ()

    def fetch(self):
        if self._host is None:
            host = np.empty(self.shape, dtype=self.dtype)
            self._cuda.memcpy_dtoh(host, self._buffer)
            self._host = host
            STATS["downloaded"] += 1
        return self._host


def is_gradient(x):
    return type(x) is DeviceGradient


def usable(x):
    """Can x go to the device path? A float32 device gradient or array with at least one element."""
    return x.dtype == np.float32 and x.size > 0


def wrap(dev, name, shape, buffer):
    return DeviceGradient(name, shape, np.float32, buffer, dev.cuda)


def _buffer(dev, x):
    return x.device_buffer if is_gradient(x) else dev.upload(np.ascontiguousarray(x, dtype=np.float32))


def contribution(dev, name, grad):
    """`0 + grad` as a device gradient: what the first accumulate into a zero-filled host gradient gives."""
    out = dev.alloc(grad.nbytes)
    dev.grad_plus_zero(_buffer(dev, grad), out, grad.size)
    return wrap(dev, name, grad.shape, out)


def add(dev, name, a, b):
    """a + b for two device gradients of one shape, in a new buffer."""
    out = dev.alloc(a.nbytes)
    dev.grad_add(a.device_buffer, b.device_buffer, out, a.size)
    return wrap(dev, name, a.shape, out)


def any_nonzero(dev, grad):
    """np.asarray(grad).any() (NaN counts as non-zero) with a 4-byte download."""
    return dev.grad_flag(dev.grad_nonzero, [(grad.device_buffer, grad.size)])


def all_finite(dev, grads):
    """np.isfinite(g).all() over every g in `grads`, with one 4-byte download for all of them."""
    unique = {id(g.device_buffer): (g.device_buffer, g.size) for g in grads}
    return not dev.grad_flag(dev.grad_not_finite, list(unique.values()))


def release(gradients):
    """Replace every device gradient in the dict by its values. Call at the end of a run, while the context exists."""
    for name, value in list(gradients.items()):
        if is_gradient(value):
            gradients[name] = value.fetch()
