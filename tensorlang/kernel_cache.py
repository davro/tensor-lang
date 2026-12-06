"""Cache directories and the shared kernel build for data-parallel (--ddp) runs. Standard library only.

An ordinary run keeps everything in cache/<program>/ exactly as before. A run with WORLD_SIZE > 1 splits it:

    cache/<program>/ws{N}/            kernel.cu, kernel.so, .lock: one kernel, shared by every rank
    cache/<program>/ws{N}/rank{r}/    this rank's tensor outputs, save() targets and layer caches

The kernel is built once. Every rank takes the same exclusive file lock; whichever gets it first builds, the others
find the kernel finished when their turn comes and reuse it. (The lock is a file lock because no communicator exists
yet at compile time, and the operating system drops it if the holder dies, so a crashed build never blocks the run.)

A build is written to temporary names and moved into place, the library first and the source last, so "kernel.cu matches
the generated code and kernel.so exists" can only be true once the library is complete. Ordinary runs build the same way
(`build_kernel`, without the lock): before v0.5.11 they wrote kernel.cu first, so a failed nvcc left a new source next to
an old library, and an interrupted one left a source that no longer described the library.

A program is mapped to a directory under cache/ by `cache_key`: a path relative to the working directory keeps its own
name (cache/tests/p.tl/), an absolute path inside the working directory maps to the same name as its relative form, and
a path outside it goes under cache/__external__/ with its full path, so that no program path can name a directory
outside cache/ or the program file itself.

Generated kernels may depend on world_size but must never depend on rank: one artifact has to be valid for every rank.
The launcher gives all ranks of a run the same TENSORLANG_DDP_RUN_ID, and the build records which code it was built from.
A rank that generates different code during the same run is stopped with an error instead of silently rebuilding.
"""
import hashlib
import os
from pathlib import Path

try:
    import fcntl
except ImportError:                                        # not POSIX
    fcntl = None

RUN_ID_ENV = "TENSORLANG_DDP_RUN_ID"


class KernelCacheError(RuntimeError):
    """The kernel cache cannot be used safely (ranks generated different code, or no file locking here)."""


EXTERNAL_DIR = "__external__"


def cache_key(file_path, cwd=None):
    """The path under cache/ that holds the artifacts of a program file.

    A relative path without '..' is used as it is (cache/tests/p.tl/). Any other path is made absolute first: inside the
    working directory it becomes its relative form, so `tests/p.tl` and `/repo/tests/p.tl` share one directory; outside
    it, it goes under __external__/ with its whole path, which keeps two programs of the same name apart.
    (`Path("cache") / "/abs/p.tl"` is just "/abs/p.tl": the cache directory used to become the program file.)"""
    path = Path(file_path)
    if not path.is_absolute() and ".." not in path.parts:
        return path
    cwd = Path(os.getcwd() if cwd is None else cwd)
    absolute = Path(os.path.abspath(path if path.is_absolute() else cwd / path))
    for base, target in ((cwd, absolute), (Path(os.path.realpath(cwd)), Path(os.path.realpath(absolute.parent)) / absolute.name)):
        try:
            return target.relative_to(base)
        except ValueError:
            pass
    return Path(EXTERNAL_DIR) / absolute.relative_to(absolute.anchor)


def cache_dirs(base, file_path, rank=0, world_size=1, cwd=None):
    """Return (kernel_dir, output_dir) for a program.

    Ordinary runs (world_size 1): both are base/<cache_key>, as always for a relative path. Data-parallel runs: the kernel
    directory is base/<cache_key>/ws{world_size} and the output directory is that directory's rank{rank} subdirectory."""
    root = Path(base) / cache_key(file_path, cwd)
    if world_size <= 1:
        return root, root
    kernel_dir = root / f"ws{world_size}"
    return kernel_dir, kernel_dir / f"rank{rank}"


def _digest(cuda_code):
    return hashlib.sha256(cuda_code.encode()).hexdigest()[:16]


FAILED_SOURCE = "kernel.failed.cu"


def kernel_is_current(kernel_dir, cuda_code):
    """True if kernel_dir holds a finished kernel built from exactly this source."""
    cu, so = Path(kernel_dir) / "kernel.cu", Path(kernel_dir) / "kernel.so"
    return so.exists() and cu.exists() and cu.read_text() == cuda_code


def _install(kernel_dir, cuda_code, compile_fn, keep_failed=False):
    """Compile cuda_code to temporary names in kernel_dir, then move the library and the source into place.

    The library goes first and the source last, so a kernel.cu that matches the code can only sit next to a complete
    kernel.so. A failure leaves the previous kernel.cu and kernel.so untouched and removes the temporary files; with
    keep_failed, the source that failed to compile is kept as kernel.failed.cu (nvcc's messages name the temporary file,
    kernel.tmp<pid>.cu, whose lines are the same), and a later success removes it."""
    kernel_dir = Path(kernel_dir)
    cu, so = kernel_dir / "kernel.cu", kernel_dir / "kernel.so"
    pid = os.getpid()
    tmp_cu, tmp_so = kernel_dir / f"kernel.tmp{pid}.cu", kernel_dir / f"kernel.tmp{pid}.so"
    try:
        tmp_cu.write_text(cuda_code)
        try:
            compile_fn(str(tmp_cu), str(tmp_so))
        except BaseException:
            if keep_failed:
                os.replace(tmp_cu, kernel_dir / FAILED_SOURCE)
            raise
        os.replace(tmp_so, so)                              # library first,
        os.replace(tmp_cu, cu)                              # then the source that vouches for it
        if keep_failed:
            try:
                (kernel_dir / FAILED_SOURCE).unlink()
            except FileNotFoundError:
                pass
    finally:
        for tmp in (tmp_cu, tmp_so):
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


def build_kernel(kernel_dir, cuda_code, compile_fn):
    """Make kernel_dir/kernel.so match `cuda_code` for an ordinary (single-process) run. Returns True if it compiled,
    False if the kernel was already there.

    The same atomic install as build_kernel_shared, without the file lock. compile_fn(cu_path, so_path) must raise if the
    compile fails; it receives temporary paths (the .cu name ends in .cu, as nvcc requires). If it raises, the old
    kernel stays and the failing source is kept as kernel.failed.cu."""
    kernel_dir = Path(kernel_dir)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    if kernel_is_current(kernel_dir, cuda_code):
        return False
    _install(kernel_dir, cuda_code, compile_fn, keep_failed=True)
    return True


def build_kernel_shared(kernel_dir, cuda_code, compile_fn, run_id=None):
    """Make kernel_dir/kernel.so match `cuda_code`, building it at most once across all processes.

    compile_fn(cu_path, so_path) must compile cu_path to so_path and raise if it fails; it is called with temporary
    paths (the .cu name must end in .cu for nvcc). Returns True if this call built the kernel, False if it was already
    there. `run_id` defaults to $TENSORLANG_DDP_RUN_ID; without one, the different-code check is skipped."""
    if fcntl is None:
        raise KernelCacheError("--ddp needs POSIX file locking (fcntl), which is not available on this platform")
    kernel_dir = Path(kernel_dir)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    run_id = os.environ.get(RUN_ID_ENV) if run_id is None else run_id
    digest = _digest(cuda_code)
    marker = kernel_dir / ".built_by"

    with open(kernel_dir / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if run_id and marker.exists():
            try:
                built_run, built_digest = marker.read_text().split()
            except ValueError:
                built_run = built_digest = None
            if built_run == run_id and built_digest != digest:
                raise KernelCacheError(
                    "ranks generated different kernel code during the same run (this rank's differs from the code "
                    f"already built in {kernel_dir}); generated code must not depend on the rank")
        if kernel_is_current(kernel_dir, cuda_code):
            return False
        _install(kernel_dir, cuda_code, compile_fn)
        if run_id:
            marker.write_text(f"{run_id} {digest}")
        return True
