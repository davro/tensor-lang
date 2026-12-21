"""GPU kernels for the backward pass of matmul and gelu (stage 1 of a GPU backward).

Off by default. Switch on with the environment variable  TENSORLANG_GPU_BACKWARD=1  (it is inherited by the test
runner's subprocesses, so  TENSORLANG_GPU_BACKWARD=1 python3 tensorlang.py --test  runs the whole suite through it).
TENSORLANG_GPU_BACKWARD=2 does the same and prints one summary line at exit ("[GPU BACKWARD] used for N matmul and M gelu
backward calls"), which also shows up in the test runner's per-test logs, so a suite run can be checked for really using it.
TENSORLANG_GPU_BACKWARD_MIN=<n> skips the GPU for operands smaller than n elements (default 0: always use it).
TENSORLANG_GPU_BACKWARD_POOL=0 turns off the device-memory pool (default on). Every call used to cudaMalloc and cudaFree its five
buffers, about 260 microseconds per matmul backward; the pool reuses them. Results are identical either way.

Stage 1 keeps autograd's host-side bookkeeping: the operands go up, the gradients come back as NumPy arrays and are
accumulated by the existing code. Every function returns None whenever it cannot handle a case (non-float32 operands,
broadcast batch dimensions, no usable device); the caller then runs the original NumPy code, which stays the reference.

Kernels are generic (shapes are arguments) and compiled once per process by pycuda; pycuda caches the binary on disk.
"""
import atexit
import os
import numpy as np

from tensorlang import device_gradients, device_weights

ENV = "TENSORLANG_GPU_BACKWARD"
MIN_ENV = "TENSORLANG_GPU_BACKWARD_MIN"
POOL_ENV = "TENSORLANG_GPU_BACKWARD_POOL"
TILE = 16

SOURCE = r"""
#define TILE 16
// C[b] (M x N) = op(A[b]) (M x K) @ op(B[b]) (K x N); A and B are row-major with leading dimensions lda and ldb.
// transA: A is stored K x M (op(A)[m][k] = A[k*lda + m]); transB: B is stored N x K (op(B)[k][n] = B[n*ldb + k]).
__global__ void gemm(const float* A, const float* B, float* C, int M, int N, int K,
                     int lda, int ldb, int ldc, int transA, int transB,
                     long long strideA, long long strideB, long long strideC) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int batch = blockIdx.z;
    A += (size_t)batch * strideA;
    B += (size_t)batch * strideB;
    C += (size_t)batch * strideC;
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    int tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < tiles; ++t) {
        int ka = t * TILE + threadIdx.x;      // k index this thread loads for A
        int kb = t * TILE + threadIdx.y;      // k index this thread loads for B
        float av = 0.0f, bv = 0.0f;
        if (row < M && ka < K) av = transA ? A[(size_t)ka * lda + row] : A[(size_t)row * lda + ka];
        if (kb < K && col < N) bv = transB ? B[(size_t)col * ldb + kb] : B[(size_t)kb * ldb + col];
        As[threadIdx.y][threadIdx.x] = av;
        Bs[threadIdx.y][threadIdx.x] = bv;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    // + 0.0f: never -0.0, so a result kept on the device is bit for bit what `zeros + result` gives on the host
    if (row < M && col < N) C[(size_t)row * ldc + col] = acc + 0.0f;
}

// d gelu(x) / dx = Phi(x) + x * phi(x)   (exact erf form, as the forward kernel), times the incoming gradient
__global__ void gelu_backward(const float* x, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float cdf = 0.5f * (1.0f + erff(v * 0.70710678118654752f));
        float pdf = expf(-0.5f * v * v) * 0.39894228040143268f;
        dx[i] = dy[i] * (cdf + v * pdf) + 0.0f;      // + 0.0f: as in gemm
    }
}

// TENSORLANG_DEVICE_GRADIENTS (tensorlang/device_gradients.py)
__global__ void grad_plus_zero(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + 0.0f;
}

__global__ void grad_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// both only ever write 1 to the flag, so the unsynchronised writes are harmless
__global__ void grad_nonzero(const float* x, int* flag, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] != 0.0f) *flag = 1;        // NaN != 0: non-zero, as np.any
}

__global__ void grad_not_finite(const float* x, int* flag, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(x[i])) *flag = 1;
}

// TENSORLANG_DEVICE_GRADIENTS: layer_norm backward over the last axis, byte for byte the NumPy expression in autograd.py.
// The __f*_rn intrinsics are never fused into a multiply-add, and the sums add in np.sum's pairwise order.
__device__ float pairwise0(const float* a, int n) {
    if (n < 8) {
        float res = -0.0f;
        for (int i = 0; i < n; ++i) res = __fadd_rn(res, a[i]);
        return res;
    }
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    int i = 8;
    for (; i < n - n % 8; i += 8)
        for (int j = 0; j < 8; ++j) r[j] = __fadd_rn(r[j], a[i + j]);
    float res = __fadd_rn(__fadd_rn(__fadd_rn(r[0], r[1]), __fadd_rn(r[2], r[3])),
                          __fadd_rn(__fadd_rn(r[4], r[5]), __fadd_rn(r[6], r[7])));
    for (; i < n; ++i) res = __fadd_rn(res, a[i]);
    return res;
}
__device__ float pairwise1(const float* a, int n) {
    if (n <= 128) return pairwise0(a, n);
    int m = n / 2;
    m -= m % 8;
    return __fadd_rn(pairwise0(a, m), pairwise0(a + m, n - m));
}
__device__ float pairwise2(const float* a, int n) {
    if (n <= 128) return pairwise0(a, n);
    int m = n / 2;
    m -= m % 8;
    return __fadd_rn(pairwise1(a, m), pairwise1(a + m, n - m));
}
__device__ float pairwise3(const float* a, int n) {
    if (n <= 128) return pairwise0(a, n);
    int m = n / 2;
    m -= m % 8;
    return __fadd_rn(pairwise2(a, m), pairwise2(a + m, n - m));
}
__device__ float pairwise4(const float* a, int n) {
    if (n <= 128) return pairwise0(a, n);
    int m = n / 2;
    m -= m % 8;
    return __fadd_rn(pairwise3(a, m), pairwise3(a + m, n - m));
}
__device__ float pairwise5(const float* a, int n) {
    if (n <= 128) return pairwise0(a, n);
    int m = n / 2;
    m -= m % 8;
    return __fadd_rn(pairwise4(a, m), pairwise4(a + m, n - m));
}

// one thread per row. mean, sd and pw = (var + eps) ** -1.5 come from the host, per row: they depend only on x, and a GPU
// powf does not round as NumPy's does. scratch is rows * n floats.
__global__ void layer_norm_backward(const float* x, const float* dy, const float* mean, const float* sd, const float* pw,
                                    float* scratch, float* dx, int rows, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    size_t at = (size_t)row * n;
    x += at; dy += at; scratch += at; dx += at;
    float m = mean[row], s = sd[row], p = pw[row], count = (float)n;
    for (int i = 0; i < n; ++i)
        scratch[i] = __fmul_rn(__fmul_rn(__fmul_rn(dy[i], __fsub_rn(x[i], m)), -0.5f), p);
    float grad_var = pairwise5(scratch, n);
    for (int i = 0; i < n; ++i) scratch[i] = __fdiv_rn(__fmul_rn(dy[i], -1.0f), s);
    float from_std = pairwise5(scratch, n);
    for (int i = 0; i < n; ++i) scratch[i] = __fmul_rn(-2.0f, __fsub_rn(x[i], m));
    float centred = pairwise5(scratch, n);
    float grad_mean = __fadd_rn(from_std, __fdiv_rn(__fmul_rn(grad_var, centred), count));
    float shift = __fdiv_rn(grad_mean, count), twice = __fmul_rn(grad_var, 2.0f);
    for (int i = 0; i < n; ++i) {
        float a = __fdiv_rn(dy[i], s);
        float b = __fdiv_rn(__fmul_rn(twice, __fsub_rn(x[i], m)), count);
        dx[i] = __fadd_rn(__fadd_rn(a, b), shift) + 0.0f;      // + 0.0f: as in gemm
    }
}
// end layer_norm

// TENSORLANG_DEVICE_GRADIENTS: a.sum(axis=0) for a of shape (rows, cols), cols >= 2: NumPy adds the rows in order, starting
// from the first. (A single column is summed pairwise instead, so it stays on the host.)
__global__ void column_sum(const float* a, float* out, int rows, int cols) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) return;
    float acc = a[j];
    for (int i = 1; i < rows; ++i) acc = __fadd_rn(acc, a[(size_t)i * cols + j]);
    out[j] = acc + 0.0f;                                       // + 0.0f: as in gemm
}
// end column_sum
"""


STATS = {"matmul": 0, "gelu": 0, "layer_norm": 0, "column_sum": 0}
_atexit_registered = False


def enabled():
    return os.environ.get(ENV, "") not in ("", "0")


def _count(kind):
    global _atexit_registered
    STATS[kind] += 1
    if os.environ.get(ENV) == "2" and not _atexit_registered:
        _atexit_registered = True
        atexit.register(lambda: print(f"[GPU BACKWARD] used for {STATS['matmul']} matmul and {STATS['gelu']} gelu backward calls"))


class _Device:
    """The only code that touches pycuda. Tests replace it with a NumPy stand-in."""

    def __init__(self):
        import pycuda.autoinit  # noqa: F401  (the process's context; the same one the program's kernels use)
        import pycuda.driver as cuda
        from pycuda.compiler import SourceModule
        self.cuda = cuda
        self.pool = None
        if os.environ.get(POOL_ENV, "1") != "0":
            from pycuda.tools import DeviceMemoryPool
            self.pool = DeviceMemoryPool()
            atexit.register(self.pool.stop_holding)   # runs before pycuda.autoinit destroys the context
        mod = SourceModule(SOURCE)
        self._gemm = mod.get_function("gemm")
        self._gelu_bw = mod.get_function("gelu_backward")
        self._layer_norm_bw = mod.get_function("layer_norm_backward")
        self._column_sum = mod.get_function("column_sum")
        self._grad = {name: mod.get_function(name)
                      for name in ("grad_plus_zero", "grad_add", "grad_nonzero", "grad_not_finite")}

    def upload(self, arr):
        ptr = self.alloc(arr.nbytes)
        self.cuda.memcpy_htod(ptr, arr)
        return ptr

    def alloc(self, nbytes):
        # pooled: free() hands the block back to the pool instead of calling cudaFree
        return self.pool.allocate(nbytes) if self.pool else self.cuda.mem_alloc(nbytes)

    def download(self, ptr, shape):
        out = np.empty(shape, dtype=np.float32)
        self.cuda.memcpy_dtoh(out, ptr)
        return out

    def free(self, *ptrs):
        for p in ptrs:
            p.free()

    def gemm(self, a, b, c, M, N, K, lda, ldb, ldc, ta, tb, sa, sb, sc, batch):
        i32, i64 = np.int32, np.int64
        self._gemm(a, b, c, i32(M), i32(N), i32(K), i32(lda), i32(ldb), i32(ldc), i32(ta), i32(tb),
                   i64(sa), i64(sb), i64(sc),
                   block=(TILE, TILE, 1), grid=((N + TILE - 1) // TILE, (M + TILE - 1) // TILE, batch))

    def gelu_backward(self, x, dy, dx, n):
        self._gelu_bw(x, dy, dx, np.int32(n), block=(256, 1, 1), grid=((n + 255) // 256, 1))

    def layer_norm_backward(self, x, dy, mean, sd, pw, scratch, dx, rows, n):
        self._layer_norm_bw(x, dy, mean, sd, pw, scratch, dx, np.int32(rows), np.int32(n),
                            block=(64, 1, 1), grid=((rows + 63) // 64, 1))

    def column_sum(self, a, out, rows, cols):
        self._column_sum(a, out, np.int32(rows), np.int32(cols), block=(64, 1, 1), grid=((cols + 63) // 64, 1))

    def _launch(self, name, n, *args):
        self._grad[name](*args, np.int32(n), block=(256, 1, 1), grid=((n + 255) // 256, 1))

    def grad_plus_zero(self, a, out, n):
        self._launch("grad_plus_zero", n, a, out)

    def grad_add(self, a, b, out, n):
        self._launch("grad_add", n, a, b, out)

    def grad_nonzero(self, x, flag, n):
        self._launch("grad_nonzero", n, x, flag)

    def grad_not_finite(self, x, flag, n):
        self._launch("grad_not_finite", n, x, flag)

    def grad_flag(self, kernel, buffers):
        """Run `kernel` over every (buffer, n) with one shared flag, and say whether any of them set it."""
        flag = self.alloc(4)
        self.cuda.memcpy_htod(flag, np.zeros(1, dtype=np.int32))
        for buf, n in buffers:
            kernel(buf, flag, n)
        out = np.empty(1, dtype=np.int32)
        self.cuda.memcpy_dtoh(out, flag)
        self.free(flag)
        return bool(out[0])


_device = None
_device_failed = False


def _get_device():
    global _device, _device_failed
    if _device is None and not _device_failed:
        try:
            _device = _Device()
        except Exception as exc:  # no pycuda, no context, nvcc missing...: fall back to NumPy, say so once
            _device_failed = True
            print(f"[GPU BACKWARD] unavailable ({exc}); using the NumPy backward")
    return _device


def _too_small(*arrays):
    return max(a.size for a in arrays) < int(os.environ.get(MIN_ENV, "0") or 0)


def _host(x):
    """x as an ndarray, except a TENSORLANG_DEVICE_WEIGHTS placeholder, kept so that a resident operand is not downloaded."""
    return x if device_weights.is_resident(x) else np.asarray(x)


def _operand(dev, arr, find, owned):
    ptr = find() if find else None
    if ptr is None:
        ptr = dev.upload(np.ascontiguousarray(arr, dtype=np.float32))     # a placeholder is downloaded here, if at all
        owned.append(ptr)
    return ptr


def _incoming(x):
    """The incoming gradient: an ndarray, or a device gradient left where it is."""
    return x if device_gradients.is_gradient(x) else np.asarray(x)


def _gradient_buffer(dev, og, owned):
    """A device pointer to the incoming gradient. A device gradient's own buffer is only read, and never freed here."""
    if device_gradients.is_gradient(og):
        return og.device_buffer
    ptr = dev.upload(np.ascontiguousarray(og, dtype=np.float32))
    owned.append(ptr)
    return ptr


def matmul_backward(a, b, og, device=None, resident=None, keep=False):
    """(grad_a, grad_b) for C = a @ b, or None if this case is not handled. a (..,M,K), b (..,K,N), og (..,M,N).

    `resident`, if given, is one callable per forward operand (a, b), returning a device pointer that already holds that
    operand's row-major bytes, or None to upload it as usual. Such a buffer is only read, and is never freed here.

    `keep` (TENSORLANG_DEVICE_GRADIENTS) returns the two results as device gradients instead of downloading them."""
    a, b, og = _host(a), _host(b), _incoming(og)
    if a.dtype != np.float32 or b.dtype != np.float32 or og.dtype not in (np.float32, np.float64):
        return None
    if a.ndim != b.ndim or a.ndim != og.ndim or a.ndim not in (2, 3):
        return None
    if a.shape[:-2] != b.shape[:-2] or a.shape[:-2] != og.shape[:-2]:
        return None                                     # broadcast batch dimensions: NumPy path
    M, K = a.shape[-2:]
    K2, N = b.shape[-2:]
    if K2 != K or og.shape[-2:] != (M, N) or min(M, N, K) == 0:
        return None
    if _too_small(a, b, og):
        return None
    dev = device or _get_device()
    if dev is None:
        return None
    batch = int(np.prod(a.shape[:-2])) if a.ndim == 3 else 1
    find_a, find_b = resident or (None, None)
    owned = []                                          # what this call allocated, and therefore frees
    pa, pb = _operand(dev, a, find_a, owned), _operand(dev, b, find_b, owned)
    pg = _gradient_buffer(dev, og, owned)
    ga = dev.alloc(a.nbytes)            # a and b are float32 (checked above), so these are too
    gb = dev.alloc(b.nbytes)
    if not keep:
        owned += [ga, gb]
    try:
        # grad_a (M x K) = og (M x N) @ b^T : op(B)[n][k] = b[k][n] with b stored K x N  -> transB
        dev.gemm(pg, pb, ga, M, K, N, N, N, K, 0, 1, M * N, K * N, M * K, batch)
        # grad_b (K x N) = a^T @ og            : op(A)[k][m] = a[m][k] with a stored M x K  -> transA
        dev.gemm(pa, pg, gb, K, N, M, K, N, N, 1, 0, M * K, M * N, K * N, batch)
        if keep:
            result = (device_gradients.wrap(dev, "matmul grad a", a.shape, ga),
                      device_gradients.wrap(dev, "matmul grad b", b.shape, gb))
        else:
            result = dev.download(ga, a.shape), dev.download(gb, b.shape)
        _count("matmul")
        return result
    finally:
        dev.free(*owned)


def gelu_backward(x, og, device=None, resident=None, keep=False):
    """og * gelu'(x) as float32, or None if not handled. `resident` and `keep` as for matmul_backward, with one
    callable (for x)."""
    x, og = _host(x), _incoming(og)
    if x.dtype != np.float32 or og.dtype not in (np.float32, np.float64) or x.shape != og.shape or x.size == 0:
        return None
    if _too_small(x):
        return None
    dev = device or _get_device()
    if dev is None:
        return None
    owned = []
    px = _operand(dev, x, resident[0] if resident else None, owned)
    pg = _gradient_buffer(dev, og, owned)
    po = dev.alloc(x.nbytes)
    if not keep:
        owned.append(po)
    try:
        dev.gelu_backward(px, pg, po, x.size)
        result = device_gradients.wrap(dev, "gelu grad", x.shape, po) if keep else dev.download(po, x.shape)
        _count("gelu")
        return result
    finally:
        dev.free(*owned)


def column_sum(grad, device=None):
    """grad.sum(axis=0) for a device gradient of shape (rows, cols) as a device gradient, or None if not handled."""
    if grad.dtype != np.float32 or grad.ndim != 2 or grad.shape[1] < 2 or grad.shape[0] < 1:
        return None
    dev = device or _get_device()
    if dev is None:
        return None
    out = dev.alloc(grad.shape[1] * 4)
    dev.column_sum(grad.device_buffer, out, grad.shape[0], grad.shape[1])
    _count("column_sum")
    return device_gradients.wrap(dev, "column sum", grad.shape[1:], out)


LAYER_NORM_MAX = 128 << 5         # what the kernel's ladder of pairwise sums covers


def layer_norm_backward(x, og, eps, device=None):
    """d/dx of layer_norm over x's last axis as a device gradient, or None if not handled. Only for
    TENSORLANG_DEVICE_GRADIENTS: the result is never downloaded here."""
    x, og = _host(x), _incoming(og)
    if x.dtype != np.float32 or og.dtype != np.float32 or x.shape != og.shape or x.size == 0 or x.ndim < 1:
        return None
    n = x.shape[-1]
    if n > LAYER_NORM_MAX or _too_small(x):
        return None
    dev = device or _get_device()
    if dev is None:
        return None
    x = np.ascontiguousarray(x)
    var = x.var(axis=-1, keepdims=True)
    # the same expressions as autograd._backward_layer_norm, so the same bytes
    rows_of = (x.mean(axis=-1, keepdims=True), np.sqrt(var + eps), (var + eps) ** -1.5)
    owned = []
    px = _operand(dev, x, None, owned)
    pg = _gradient_buffer(dev, og, owned)
    scalars = [dev.upload(np.ascontiguousarray(a, dtype=np.float32)) for a in rows_of]
    scratch, out = dev.alloc(x.nbytes), dev.alloc(x.nbytes)
    owned += scalars + [scratch]
    try:
        dev.layer_norm_backward(px, pg, *scalars, scratch, out, x.size // n, n)
        _count("layer_norm")
        return device_gradients.wrap(dev, "layer_norm grad", x.shape, out)
    finally:
        dev.free(*owned)
