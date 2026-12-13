"""Keep optimizer results on the device (TENSORLANG_DEVICE_WEIGHTS=1, opt-in).

After every sgd/adam update the executor downloads the updated parameter into the host copy, `tensors[name]`. On the
micro-GPT that is 13.2 MB per step, and the values of most of those copies are never read on the host (tools/poison_host.py).
With this switch on, the executor stores a DeviceResident placeholder instead of downloading. The placeholder knows its shape
and dtype without a copy, which is all most readers need (autograd sizes its gradients from it, the GPU backward checks it and
then reads the device buffer). Anything that needs the numbers (NumPy conversion, arithmetic, indexing, copy(), printing, any
other ndarray attribute) downloads the buffer once, at that moment, and keeps the result. A reader nobody thought of therefore
costs one copy; it never sees an old value.

The download reads the buffer the parameter had when the update ran. Adam writes the same buffer in place each step and stores
a new placeholder each step, so a placeholder fetched during step t+1's backward holds the weights step t's update produced,
which is what the old download held.

Resolve every placeholder (resolve_all) before the device buffers are freed. The executor also writes the --cache-layers file
of a skipped update at that point, since each step would only have overwritten the same file.

A summary is printed at exit: updates kept on the device, and which parameters were downloaded later and how often. A
parameter downloaded at every step moved its copy to that later reader rather than saving it.
"""
import atexit
import operator
import os

import numpy as np

ENV = "TENSORLANG_DEVICE_WEIGHTS"
TAG = "[DEVICE WEIGHTS]"

STATS = {"kept": 0, "fetched": {}}      # fetched: name -> downloads made by placeholders
_registered = False


def enabled():
    return os.environ.get(ENV, "") not in ("", "0")


def reset():
    STATS["kept"] = 0
    STATS["fetched"] = {}


def report():
    fetched = STATS["fetched"]
    lines = [f"{TAG} {STATS['kept']} optimizer results kept on the device; "
             f"{sum(fetched.values())} downloaded later, for {len(fetched)} parameters"]
    for name, n in sorted(fetched.items(), key=lambda kv: (-kv[1], kv[0]))[:12]:
        lines.append(f"{TAG}   downloaded: '{name}' ({n} times)")
    return "\n".join(lines)


def _register():
    global _registered
    if not _registered:
        _registered = True
        atexit.register(lambda: print(report()))


def is_resident(x):
    return isinstance(x, DeviceResident)         # DeviceGradient (device_gradients.py) is one too


class DeviceResident:
    """A host copy that has not been downloaded. Shape and dtype are known; the values are fetched on first use."""

    __slots__ = ("name", "shape", "dtype", "_buffer", "_cuda", "_host")
    __array_priority__ = 100            # ndarray <op> placeholder defers to the reflected method below

    def __init__(self, name, shape, dtype, buffer, cuda):
        self.name = name
        self.shape = tuple(int(d) for d in shape)
        self.dtype = np.dtype(dtype)
        self._buffer = buffer           # the allocation object itself: a later rebind of `name` does not move it
        self._cuda = cuda
        self._host = None

    @classmethod
    def keep(cls, name, shape, dtype, buffer, cuda):
        """A placeholder for an optimizer result that was not downloaded (counted for the exit summary)."""
        _register()
        STATS["kept"] += 1
        return cls(name, shape, dtype, buffer, cuda)

    # metadata, without a copy
    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def nbytes(self):
        return self.size * self.dtype.itemsize

    @property
    def device_buffer(self):
        return self._buffer

    @property
    def fetched(self):
        return self._host is not None

    # the values
    def fetch(self):
        if self._host is None:
            host = np.empty(self.shape, dtype=self.dtype)
            self._cuda.memcpy_dtoh(host, self._buffer)
            self._host = host
            STATS["fetched"][self.name] = STATS["fetched"].get(self.name, 0) + 1
        return self._host

    def __array__(self, dtype=None, copy=None):
        arr = self.fetch()
        if dtype is not None and np.dtype(dtype) != arr.dtype:
            return arr.astype(dtype)
        return arr.copy() if copy else arr

    def __getattr__(self, attr):        # only for names not defined here: swapaxes, astype, reshape, T, flags, ...
        if attr.startswith("__"):
            raise AttributeError(attr)
        return getattr(self.fetch(), attr)

    def copy(self):
        return self.fetch().copy()

    def __len__(self):
        return len(self.fetch())

    def __iter__(self):
        return iter(self.fetch())

    def __getitem__(self, key):
        return self.fetch()[key]

    def __setitem__(self, key, value):  # writes the host copy only, as writing the downloaded array did
        self.fetch()[key] = value

    def __float__(self):
        return float(self.fetch())

    def __int__(self):
        return int(self.fetch())

    def __bool__(self):
        return bool(self.fetch())

    def __repr__(self):
        return repr(self.fetch())

    def __str__(self):
        return str(self.fetch())

    def __format__(self, spec):
        return format(self.fetch(), spec)

    def __reduce__(self):               # pickling gives the values
        return (np.asarray, (self.fetch(),))


def _binary(op):
    def forward(self, other):
        return op(self.fetch(), np.asarray(other) if is_resident(other) else other)

    def reflected(self, other):
        return op(np.asarray(other) if is_resident(other) else other, self.fetch())
    return forward, reflected


for _name, _op in (("add", operator.add), ("sub", operator.sub), ("mul", operator.mul),
                   ("truediv", operator.truediv), ("floordiv", operator.floordiv), ("mod", operator.mod),
                   ("pow", operator.pow), ("matmul", operator.matmul), ("and", operator.and_),
                   ("or", operator.or_), ("xor", operator.xor)):
    _f, _r = _binary(_op)
    setattr(DeviceResident, f"__{_name}__", _f)
    setattr(DeviceResident, f"__r{_name}__", _r)

for _name, _op in (("lt", operator.lt), ("le", operator.le), ("gt", operator.gt), ("ge", operator.ge),
                   ("eq", operator.eq), ("ne", operator.ne)):
    setattr(DeviceResident, f"__{_name}__", _binary(_op)[0])

for _name, _op in (("neg", operator.neg), ("pos", operator.pos), ("abs", operator.abs), ("invert", operator.invert)):
    setattr(DeviceResident, f"__{_name}__", (lambda op: lambda self: op(self.fetch()))(_op))

DeviceResident.__hash__ = None          # like ndarray


def zeros_for(value, dtype=None):
    """np.zeros_like(value, dtype) without downloading a placeholder."""
    if is_resident(value):
        return np.zeros(value.shape, dtype=value.dtype if dtype is None else dtype)
    return np.zeros_like(value, dtype=dtype)


def resolve_all(tensors, cache_file_dir=None, pending_cache=()):
    """Download every placeholder in `tensors` and put the array in its place. Call before the device buffers are freed.
    `pending_cache` names parameters whose --cache-layers file was deferred; each is written from its final value."""
    for name, value in list(tensors.items()):
        if is_resident(value):
            tensors[name] = value.fetch()
    if cache_file_dir is not None:
        for name in pending_cache:
            if name in tensors:
                np.save(cache_file_dir / f"{name}.npy", np.asarray(tensors[name]))
