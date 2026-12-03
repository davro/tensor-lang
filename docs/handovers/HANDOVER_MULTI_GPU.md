# TensorLang Multi-GPU Design Handover

**Date:** 2026-10-23, revised 2026-11-24 and 2026-12-03
**Status:** Steps 1 to 6 are implemented, verified on two GTX 1080 Ti and measured (sections 11 and 12); steps 7 to 9 (explicit collectives, NCCL, FSDP) are not started. Supersedes the 2026-10-22 draft.
**Goal:** Add opt-in data-parallel training (DDP) across multiple GPUs with **zero change** to single-GPU behaviour. All 319 existing tests must keep passing untouched. Leave a clear path to explicit collectives and, much later, FSDP.

**Revision notes (2026-11-24), after the v0.5.9 / v0.5.10 work.** The design stands; these facts changed or were found:

- **Test count** is 319, not 109.
- **Backward is no longer pure NumPy.** `matmul` and `gelu` can run a GPU backward (`TENSORLANG_GPU_BACKWARD=1`), but every gradient is still a host array when `ComputationGraph.backward` returns, so host-side averaging at that point is still correct and NCCL is still deferred.
- **The two backward sites moved.** They are in `tensorlang/execution.py` (`_execute_for_loop`, around line 985, and the top-level `backward`, around line 1430), not `compiler.py` (section 2 and 6.2 updated).
- **New, a correctness requirement:** the overflow flag must be made identical on every rank (section 6.2). Without it ranks can diverge.
- **The payoff check was run** and is positive (section 1, "Measured").
- The GPU backward's device-memory pool is per process, so each rank has its own; nothing to change.

This document is self-contained. It records what the codebase actually does (verified by reading the sources), the resulting design, and the order to build it.

---

## 1. Summary of the Design

1. **SPMD, one process per GPU.** Every rank runs the same `.tl` program on its own GPU. Tensors are rank-local.
2. **Launcher, not syntax.** `python tensorlang.py --ddp --nproc N file.tl` spawns N workers with torchrun-style env vars and a pinned `CUDA_VISIBLE_DEVICES` each.
3. **v1 adds no new `.tl` syntax.** Under `--ddp` (i.e. `WORLD_SIZE > 1`) the compiler averages gradients inside `backward`. Programs run without `--ddp` take today's code path exactly.
4. **Host-side collectives first.** Backward currently runs on the CPU in NumPy, so gradients are host arrays before they are uploaded. A small TCP/host backend is enough for v1. NCCL is deferred until backward moves to the GPU.
5. **`world_size` is a launch-time constant**, read from the environment before type-checking, so shapes such as `all_gather` outputs can be checked exactly.
6. **Explicit collectives** (`all_reduce`, `broadcast`, `all_gather`) are a second step, added as host-op nodes with a small grammar extension.

**Naming, relative to HANDOVER.md section 18 and the README.** *Tier-A* = independent processes, one pinned GPU each (implemented). *Tier-B* = one program spanning several GPUs (not started; **this design does not do it**). This design is **Tier-C**: N cooperating processes, one GPU each, exchanging gradients through collectives. It builds directly on Tier-A pinning and leaves the single-context execution engine alone. Use these three names consistently.

**Expected payoff (confirm before investing heavily).** Backward runs on the host in NumPy, and section 18.3 of HANDOVER.md measured the machine as already close to CPU-core-bound (about 4.6-5x observed parallelism out of 8 jobs). Two ranks therefore run two host backward passes, so scaling is limited by CPU cores and per-step host/device copies, not by GPU count. Before building steps 5 onward, measure one real training workload: what fraction of an iteration is host backward plus the device-to-host and host-to-device copies? If it dominates, moving backward onto the GPU is worth more than DDP, and it is also the precondition for NCCL being useful (section 6.6). Steps 1 to 4 are cheap and low-risk either way.

**Measured (2026-11-24, two GTX 1080 Ti).** Two independent processes, one pinned to each card, each running the 4-layer micro-GPT perf program (20 Adam steps, GPU backward on): `TOTAL wall` 1.99 s and 2.05 s. One process alone took 1.85 s with the same tool; the later `backward()` trimming brought a single run to about 1.75 s (measured with a different tool). So each process is 7-11% slower than the 1.85 s run (14-17% against 1.75 s), and two cards do about 1.7-1.8x the work of one in that time, before any gradient exchange. The two runs overlapped for about 85% of their length (their CUDA contexts started 0.28 s apart), so full overlap may cost a little more. At this scale the CPU is not the bottleneck. The gradient exchange adds to it: about 3.5 MB per step for this model (867K float32 parameters), an estimated 5-10% per step over the host backend, so the expectation for DDP on two cards is roughly 1.5-1.7x. That exchange cost is an estimate; step 6 should measure it.
**Measured with the gradient exchange (2026-12-03, two GTX 1080 Ti).** Two workers do 1.69x, 1.34x and 0.99x the work of one process on the micro-GPT at 0.47, 3.47 and 13.75 MB of gradients (ceilings for two independent processes: 1.85x, 1.60x, 1.33x), so the 1.5-1.7x expectation above holds for small and medium models and not for the largest; the exchange costs about 4.2 to 4.5 ms per MB, not the 5-10% estimated. Section 12 has the table.

---

## 2. What the Codebase Does Today (verified facts)

These drive every decision below.

| Area | Fact | Consequence |
|---|---|---|
| Entry (`tensorlang.py`) | `compiler.compile_and_execute(file)` parses, type-checks, generates CUDA, runs `nvcc`, loads the `.so` and executes, all in one process. | "Specialise at launch" is nearly free: read env, then compile. |
| GPU binding | `pycuda.autoinit` is imported lazily in the execution phase, after `nvcc`. The context binds to whatever `CUDA_VISIBLE_DEVICES` was at that moment, for the life of the process. | Pinning must be in the worker's environment at exec time. Inside a worker the device is always index 0. |
| `gpu.py` | Never imports pycuda; shells out to `nvidia-smi`. `pin_env()` / `pin_current_process()` set `CUDA_VISIBLE_DEVICES`. | Safe for a launcher parent process to import. |
| Backward | `ComputationGraph.backward` runs mostly in NumPy; `matmul` and `gelu` can use a GPU backward (`TENSORLANG_GPU_BACKWARD=1`), but every gradient is a host array when it returns. Per iteration the compiler copies tensors device-to-host, runs backward, then uploads `NAME_grad` tensors with `memcpy_htod` (`tensorlang/execution.py`: `_execute_for_loop` around line 985, top-level `backward` around line 1430). | Gradient averaging fits between `comp_graph.backward(...)` and the upload. No NCCL needed. |
| Kernel cache | Every run writes `cache/<file>/kernel.cu`, `kernel.so` and `*.npy` outputs into one shared directory. `nvcc` is skipped only if the generated source is byte-identical to the cached copy. | N ranks would race on `kernel.so` and on output files. See section 6. |
| Kernel generation | `kernel_generator.py` emits one CUDA kernel per op. Collectives are not CUDA kernels. | No kernel-generator changes. |
| Non-kernel nodes | `backward`, `save`, `rebind` are skipped by the kernel loops; for-loop `_flat_items` carries `None` as the kernel index for them. | Explicit collectives slot in as host-op nodes of the same kind. |
| Type checker | `type_checker(ast, env, DEBUG_INFO, DEBUG_MODE)`; `env` maps `name -> {dtype, shape}`. The `for` branch recurses with positional args. `load` reads the file at compile time to infer shape. | `world_size` must be a new keyword argument, not an env key. Placeholders in `load` paths must be resolved before type-checking. |
| Grammar (`tensorlang.lark`) | LALR. `shape` accepts only `NUMBER` literals. Reductions take `NAME` args, not `inline_expr`. No device-placement syntax exists. `for NAME in range(NUMBER)` only. | No `world_size()` in shapes. No placement syntax needed. |
| Language limits | No lists, lambdas, `map`, module objects, or `next_batch`. `fn` bodies are inlined with tensor params. For bodies support `let`, rebind, `backward`, `save`. | The earlier draft's `ddp_wrap`, `ddp_average_grads(grads: [Tensor])`, `model.weights` cannot be expressed. Dropped. |
| Test runner | Spawns `python3 tensorlang.py <test>` per test with `pin_env()`, round-robined across GPUs, in parallel. | DDP tests need their own serial category. `pin_env()` should drop `RANK`, `LOCAL_RANK`, `WORLD_SIZE`. |

### Known issues found along the way (not DDP-specific)

- `if_statement` is in the grammar (`statement` and `for_body_statement`) but neither `ast_builder.py` nor `compiler.py` appears to handle it, so `if` blocks look silently dropped. **Unconfirmed; verify.** It rules out rank-gated logic such as `if rank == 0`, which is one reason this design uses path placeholders and launcher-level output handling instead.
- `for` is limited to a literal iteration count and four statement kinds. Both `if` and `for` need substantial work independent of this feature.
- The type checker does not register tensors whose declared shape contains string (generic) dims.

---

## 3. Execution Model: SPMD

- Every process runs the same program, owns one GPU, and holds its own copy of every tensor. A tensor `w` on rank 0 and `w` on rank 1 are different buffers.
- Data crosses ranks only through collectives, never implicitly.
- Single-process multi-device (pipeline or manual model parallelism) is **out of scope**.
- No placement syntax in v1. The earlier `@ gpu(N)`, `@ gpu(local)` and `device default` are dropped. If single-process multi-device is ever wanted, `@ gpu(N)` is reserved for it.

---

## 4. Launcher

`python tensorlang.py --ddp --nproc N file.tl`

**Parent process:** spawns N workers and waits. It must never import `pycuda.autoinit` (that would create a context on GPU 0).

**Worker environment** (torchrun convention):

| Var | Value |
|---|---|
| `RANK` | 0..N-1 |
| `LOCAL_RANK` | same as `RANK` (single node) |
| `WORLD_SIZE` | N |
| `MASTER_ADDR` / `MASTER_PORT` | `127.0.0.1` / free port (default 29500) |
| `CUDA_VISIBLE_DEVICES` | physical GPU for this rank, set via `pin_env()` |

**GPU selection:** if the parent's `CUDA_VISIBLE_DEVICES` is set, rank r takes its r-th entry; otherwise the r-th index from `detect_gpus()`. If N exceeds available GPUs, fail before spawning, unless `--ddp-same-gpu` is given (see section 9).

**Argv:** workers receive the parent's argv unchanged. The guard is `RANK in os.environ`; workers skip the launcher. Warn if `--ddp` is given while `RANK` is already exported.

**Failure:** `compiler.py` calls `sys.exit(1)` on nvcc, import and execution errors. If any worker exits non-zero, the launcher terminates the rest (survivors would hang waiting on a peer). Exit code is the max of the children's. `Ctrl-C`/`SIGTERM` in the parent terminates all children.

**Output:** rank 0 stdout is forwarded live; other ranks' stdout goes to `cache/ddp_logs/rank{r}.log`; all stderr is forwarded. Done in the launcher because `compiler.py` has many bare `print` calls.

```python
# tensorlang/launcher.py  (no pycuda imports)
import os, sys, signal, socket, subprocess, time
from tensorlang.gpu import detect_gpus, pin_env

def _physical_gpus():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        return [int(x) for x in cvd.split(",") if x.strip()]
    return [g["index"] for g in detect_gpus()]

def _free_port(default=29500):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", default)); return default
        except OSError:
            s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

def launch_ddp(nproc, argv, same_gpu=False):
    gpus = _physical_gpus()
    if same_gpu:
        gpus = [gpus[0]] * nproc if gpus else []
    if len(gpus) < nproc:
        print(f"--nproc {nproc} but only {len(gpus)} GPU(s) available"); sys.exit(2)

    port = _free_port()
    os.makedirs("cache/ddp_logs", exist_ok=True)
    procs = []
    for r in range(nproc):
        env = pin_env(gpus[r])
        env.update(RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE=str(nproc),
                   MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        out = None if r == 0 else open(f"cache/ddp_logs/rank{r}.log", "w")
        procs.append(subprocess.Popen([sys.executable, *argv], env=env, stdout=out))

    def _kill_all(*_):
        for p in procs:
            if p.poll() is None: p.terminate()
    signal.signal(signal.SIGINT, _kill_all)
    signal.signal(signal.SIGTERM, _kill_all)

    while True:
        codes = [p.poll() for p in procs]
        if any(c not in (None, 0) for c in codes):
            _kill_all(); break
        if all(c == 0 for c in codes):
            break
        time.sleep(0.2)
    for p in procs: p.wait()
    sys.exit(max(p.returncode for p in procs))
```

`tensorlang.py` `main()`, before any GPU work:

```python
if getattr(args, "ddp", False) and "RANK" not in os.environ:
    from tensorlang.launcher import launch_ddp
    launch_ddp(args.nproc, sys.argv, same_gpu=getattr(args, "ddp_same_gpu", False))
# Workers: RANK is set and CUDA_VISIBLE_DEVICES is already pinned. No pin_current_process call.
```

`tensor_lang.py` `parse_arguments` needs `--ddp` (store_true), `--nproc` (int, default 2, requires `--ddp`) and `--ddp-same-gpu` (store_true, dev/CI only). `--ddp` combined with `--test`, `--app` or `--gpu` is a parser error in v1 (the launcher chooses each rank's GPU itself).

---

## 5. Language Surface

### 5.1 v1: no new syntax

A DDP program is ordinary TensorLang:

```tl
let w  = load("w0.npy") with grad      // same file on every rank, so identical init
let x  = load("x_{rank}.npy")          // per-rank data shard
let y  = load("y_{rank}.npy")
let lr: Tensor[f32, (1, 1)] = [[0.01]]

for step in range(100) {
    let pred = matmul(x, w)
    let loss = mse_loss(pred, y)
    backward(loss)                     // under --ddp: all w_grad averaged across ranks here
    let w_updated = minus(w, mult(lr, w_grad))
    w = w_updated
}
```

- **Opt-in** is the launcher flag. Without `--ddp`, `WORLD_SIZE` is unset (treated as 1) and no new code runs.
- **Path placeholders:** `{rank}` and `{world_size}` inside the `STRING` of `load(...)` and `save(...)` are substituted with the run's values. Resolve them in `ast_builder.py` when building those nodes: the `load_call` branch returns `{'type': 'load', 'file_path': ...}`, and both the type checker (shape inference from the file) and `compiler.py` (`_load_data_file`) read `expr['file_path']`, so one substitution there covers both. No grammar change.
- **No `rank()`, `local_rank()`, `world_size()` builtins in v1.** Shapes cannot contain expressions, and `if` is not usable for rank-gating (section 2).
- **No `ddp_init()` / `ddp wrap` / `fsdp wrap` constructs.** The environment plus launcher replaces `ddp_init`; backward replaces `wrap`.
- **Naming constraint still applies.** Tensor names used inside a `for` body cannot be reused at the top level (README, "Naming Constraints"); DDP programs follow the same rule.
- **Printed loss is per-rank.** Rank 0 reports the loss of its own shard only. A global loss needs the explicit `all_reduce(loss, mean)` from step 7; gradients are unaffected.
- **Equal shards and mean losses:** gradient averaging equals the single-process full-batch gradient only when every rank has the same shard size and the loss is mean-reduced (e.g. `mse_loss`). Document this.

### 5.2 Step 2: explicit collectives

Tested against the real grammar under LALR (`start='program'`), no conflicts:

```lark
// add to expr:  | all_reduce_call | broadcast_call | all_gather_call   (before user_function_call)
all_reduce_call:  "all_reduce" "(" NAME ["," reduce_op] ")"
reduce_op:        "sum" | "mean" | "max" | "min"
broadcast_call:   "broadcast" "(" NAME ["," "src" "=" NUMBER] ")"
all_gather_call:  "all_gather" "(" NAME ["," "axis" "=" NUMBER] ")"
```

- Args are `NAME` (like `sum_call`), reusing the existing `sum`/`mean`/`max`/`min` terminals.
- `all_reduce`, `broadcast`, `all_gather` become reserved words. **Grep `tests/` and `apps/` for tensors with these names first.**
- `src=` would reserve `src`. Positional `broadcast(w, 0)` avoids that and should parse equally, but only the `src=` form was tested.

Semantics:

| Op | Result shape | Notes |
|---|---|---|
| `all_reduce(t, op)` | same | Returns a fresh tensor; input unchanged. Default `sum`. `mean` = sum / `world_size`. |
| `broadcast(t, src)` | same | Rank `src`'s value on every rank. |
| `all_gather(t, axis)` | `S[axis] * world_size` | Concatenated in rank order. Equal shapes required in v1. |
| `reduce_scatter` | `S[axis] / world_size` | Reserved for FSDP. Requires divisibility (compile error otherwise). |

At `world_size == 1` every collective is the identity, so the same program runs unchanged on one GPU.

**Collective contract:** every rank must call the same collectives in the same order with the same dtype and shape. The host backend checks a hash of `(op, shape, dtype)` per call and fails loudly on mismatch, and every wait has a timeout with a clear error.

**Differentiability:** collectives are **not** differentiable in v1 (not recorded in the autograd graph; gradient sync happens on gradient tensors after the local backward). Rules needed later for FSDP or tensor parallelism: `all_reduce(sum)` backward is `all_reduce(sum)`; `all_gather` backward is `reduce_scatter(sum)`; `reduce_scatter(sum)` backward is `all_gather`; `broadcast(src)` backward is sum-reduce to `src` and zeros elsewhere.

---

## 6. Runtime Behaviour

### 6.1 Specialisation

`TensorCompiler.__init__` reads `WORLD_SIZE`, `RANK`, `LOCAL_RANK` once (defaults 1, 0, 0). `world_size` is passed to the type checker as a **keyword argument** (`world_size=1`), threaded through the recursive `for` call. Do not add a reserved key to `env`.

A literal in source (if ever added) is an assertion that must match the environment, never an override. The environment is the single source of truth.

### 6.2 Gradient averaging at `backward`

At both backward sites in `tensorlang/execution.py` (for-loop and top-level), after `comp_graph.backward(loss_name)` and before the executor reads `comp_graph.overflow_detected` and before the `memcpy_htod`:

1. Collect `NAME` for the declared parameters (the `with grad` tensors; in the code, the `requires_grad` names that have a `<name>_grad` variable at the first exchange, kept for the run) that have an entry in `comp_graph.gradients`, **sorted by name** so every rank uses the same order.
2. Flatten to one float32 buffer and **append this rank's overflow flag as the last element** (1.0 if `comp_graph.overflow_detected`, else 0.0).
3. Send one message per backward, receive the summed buffer, divide the gradient part by `world_size`, unpack.
4. **Set `comp_graph.overflow_detected = (flag_sum > 0)`**, so every rank sees the same flag.
5. Continue with the existing upload.

Guarded by `world_size > 1`; otherwise the code path is unchanged.

**Why step 4 is required.** `overflow_detected` is computed inside `ComputationGraph.backward` from this rank's local gradients, and the executor acts on it straight away: on overflow it skips the optimizer step and halves the loss scale (`_current_scale`, `_scale_growth_counter`), in every run, not only FP16 ones. If one rank sees a non-finite gradient and another does not, one skips the step and the other applies it, the weights silently differ, and the ranks have diverged. Sharing the flag keeps single-process semantics exactly (any rank overflowing means all skip) and keeps the loss-scale state identical across ranks, since it evolves only from the flag. The flag travels in the same message as the gradients, so it costs one extra float. Scanning the averaged buffer instead would be simpler but is not equivalent: the existing flag also covers non-parameter gradients, which the averaged buffer does not contain.

### 6.3 Host backend (`tensorlang/dist.py`)

Star topology over `MASTER_ADDR`/`MASTER_PORT`: rank 0 listens, others connect; rank 0 sums (or reduces), then returns the result. Rank-0 gather and sum is O(world_size) traffic, which is fine for 2 to 4 GPUs on one node. API: `init()`, `all_reduce(np_array, op)`, `broadcast(np_array, src)`, `all_gather(np_array, axis)`, `barrier()`. It uses the Python standard library plus NumPy only.

Initialise after `pycuda.autoinit` has run, at the start of execution (not at the top of `compile_and_execute`, where no context exists yet).

### 6.4 Initial parameters

Identical init across ranks is the user's job in v1 (same file). Recommended addition: at the start of execution, broadcast rank 0's values of all `with grad` tensors, so ranks can never start out of sync.

### 6.5 Cache and artifacts (DDP runs only)

When `WORLD_SIZE > 1`, and only then:

- Kernel directory: `cache/<file>/ws{N}/`, so different world sizes never overwrite each other. Non-DDP runs keep `cache/<file>/` exactly as today.
- Rank 0 runs `nvcc` to a temp name and `os.replace`s it into place; other ranks wait on a file lock (`fcntl.flock` on `ws{N}/.lock`), then use the existing "kernel unchanged" check. A file lock is used because no collective backend is up yet.
- Generated code may depend on `world_size` (via `all_gather` shapes) but **never on `rank`**; rank stays a runtime value. This is what makes one artifact valid for every rank. Test it by diffing each rank's generated `kernel.cu`.
- Tensor outputs (`{name}.npy`, `.grad.npy`, `save` targets) go to `ws{N}/rank{r}/`, so ranks never overwrite each other's files.

### 6.6 NCCL (deferred)

NCCL is only worthwhile once backward runs on the GPU. At that point:
- pycuda has no NCCL binding; use `ctypes` against `libnccl` or `cupy.cuda.nccl`.
- NCCL ops run on their own streams; add event synchronisation so later kernels see results and the allocator does not recycle in-flight buffers.
- The 2x GTX 1080 Ti machine has no NVLink, so peer-to-peer goes over PCIe and may be disabled by the platform; NCCL then falls back to host staging. CUDA 13 may have dropped Pascal, so check the toolkit version before planning on NCCL here. The host backend avoids all of this for v1.

---

## 7. Implementation Order

| # | Step | Files | Risk to existing tests |
|---|---|---|---|
| 1 | Launcher + `--ddp`, `--nproc`, `--ddp-same-gpu` args | new `launcher.py`, `tensorlang.py`, `tensor_lang.py` | None (new flags only) |
| 2 | Read env in `TensorCompiler.__init__`; `world_size=1` kwarg in `type_checker` | `compiler.py`, `type_checker.py` | None (default 1) |
| 3 | `{rank}` / `{world_size}` path placeholders | `ast_builder.py` | None unless a path contains literal braces |
| 4 | Host backend | new `dist.py` | None |
| 5 | DDP cache layout (section 6.5) | `compiler.py` | None (gated on `WORLD_SIZE > 1`) |
| 6 | Gradient averaging at both backward sites; optional initial broadcast | `compiler.py` | None (gated) |
| 7 | Explicit collectives: grammar, `build_expression`, type-checker branches, host-op nodes in both execution paths | `.lark`, `ast_builder.py`, `type_checker.py`, `compiler.py` | Reserved words; grep for name clashes |
| 8 | NCCL backend (when backward is on GPU) | `dist.py` | None |
| 9 | FSDP | see section 8 | Large |

---

## 8. Path to FSDP

Collectives are the easy part. FSDP additionally needs per-layer parameter lifecycle (gather, use, free), flat parameter buffers and prefetching, which does touch the memory manager. It also needs `reduce_scatter` and collective gradient rules (section 5.2). Treat it as a separate design, not an extension of this one.

---

## 9. Testing

- **Dev/CI without two GPUs:** `--ddp --nproc 2 --ddp-same-gpu` runs both ranks on one GPU with the host backend. Collective logic and the DDP code paths are exercised on a single card.
- **Concrete equivalence fixture:** the README's `y = 2x` example (`x = [1,2,3,4]`, `lr = 0.1`, `w` starting at 0.5) has a published trajectory (`w` after each update: 2.75, 1.625, 2.1875, 1.90625, 2.046875). Split `x`/`y` into two shards of two rows (`x_0.npy`, `x_1.npy`, and so on) and run `--ddp --nproc 2`. The averaged gradient equals the full-batch gradient (first step: shard gradients -7.5 and -37.5 average to the full-batch -22.5), so `w` must follow the same table. Per-rank printed losses will differ (5.625 and 28.125 in step 1), which is expected.
- **Equivalence test (the key one):** train N ranks on equal shards, and compare final weights against a single-process run on the concatenated full batch. They should match to float tolerance, given equal shards and a mean loss.
- **Ordering and mismatch:** a test where ranks disagree on a collective's shape must fail fast with the hash-mismatch message, not hang.
- **Overflow agreement:** put a NaN in one rank's shard. Every rank must skip that optimizer step, and the weights must still be identical across ranks afterwards (and equal to a single-process run that skips the same step).
- **Failure propagation:** a test where one rank exits non-zero must make the launcher terminate the others.
- **Separate category:** DDP tests run serially and are excluded from the parallel pool, since they occupy all GPUs. `pin_env()` should remove `RANK`, `LOCAL_RANK` and `WORLD_SIZE` so stray DDP variables never leak into ordinary tests.
- **Plain-Python unit tests:** put `dist.py` and `launcher.py` tests in `tests/python/` (the plain-`unittest` convention from HANDOVER.md section 18.1, run with `python3 -m unittest discover -s tests/python -v`). The host backend can be tested with subprocesses and no GPU; the launcher with a mocked `Popen`.
- **GPU-free shape checks:** `check.py` (parse + type-check) and `verify.py` (NumPy-interpret a `.tl` AST) already exist at the repo root. They were not reviewed for this design, but are the natural way to test `world_size`-dependent shape inference (`WORLD_SIZE=2 python check.py file.tl`) and to simulate N-rank averaging in NumPy for the equivalence test.
- **Regression:** the existing 319 tests, run without `--ddp`, must pass unchanged. Steps 1 to 4 should be verifiable by that alone.

---

## 10. Open Questions

1. Initial broadcast of `with grad` tensors (6.4): include in v1? Recommended yes.
2. `all_gather` with unequal shapes: require equal in v1 (recommended), or add a variable-size variant later?
3. Per-rank `save`: with placeholders available, is `save("out_{rank}.npy")` enough, or should unplaceholdered saves default to rank 0 only?
4. Timeout default for host-backend waits (suggest 120 s) and whether it is configurable.
5. Do the `if`/`for` upgrades planned separately change anything here? Rank-gated logic would become possible if `if` is implemented and a `rank` value is exposed.

---

**End of Multi-GPU Design Handover**

---

## 11. Implementation Status (2026-11-24)

Steps 1 to 6 are implemented, tested on the CPU (313 Python tests in the repository, 303 of them for this work, none needing a GPU) and verified on two GTX 1080 Ti with `python3 tools/ddp_check.py` and `tools/ddp_bench.py` (section 12). Steps 7 to 9 are not started.

| Step | State | Where |
|---|---|---|
| 1. Launcher, `--ddp`, `--nproc`, `--ddp-same-gpu` | Done: launcher, flags, the `maybe_launch(args)` call in `tensorlang.py`, and `pin_env()` removing the distributed variables (`gpu.DDP_ENV_VARS`) | `tensorlang/launcher.py`, `tensorlang/tensor_lang.py`, `tensorlang.py`, `tensorlang/gpu.py` |
| 2. Environment and `world_size` keyword | Done | `tensorlang/compiler.py`, `tensorlang/type_checker.py` |
| 3. `{rank}` / `{world_size}` placeholders | Done | `tensorlang/ast_builder.py`, `tensorlang/dist.py` (`expand_placeholders`) |
| 4. Host backend | Done: `init`, `all_reduce` (sum, mean, max, min), `broadcast`, `all_gather`, `barrier`, plus `average_gradients` | `tensorlang/dist.py` |
| 5. Cache layout | Done: `cache_dirs()` and `build_kernel_shared()`; `compile_and_execute` uses them when `world_size > 1` and is unchanged for ordinary runs | `tensorlang/kernel_cache.py`, `tensorlang/compiler.py` |
| 6. Gradient averaging at both backward sites, and the start-up broadcast | Done and verified on GPUs. `dist.sync_gradients(comm, graph, reached, only=...)` and `dist.broadcast_parameters(comm, tensors, names)` are called from `execution.py` (both backward sites, directly after `reachable_tensors` and before the overflow flag is read) and from `compiler.py` (after the kernel library loads, before any upload), all guarded by `world_size > 1`. The exchange is limited to the declared parameters (`TENSORLANG_DDP_ALL_GRADIENTS=1` exchanges every gradient). A `DistError` is reported as `[COMPILER] Data-parallel error on rank N: ...` | `tensorlang/dist.py`, `tensorlang/execution.py`, `tensorlang/compiler.py` |
| Equivalence check | `tools/ddp_check.py` generates a two-layer GELU regression problem, runs it on one process (whole batch) and on N ranks (shards, with different initial weights on every rank but 0), and compares the final weights, with the NumPy and the GPU backward | `tools/ddp_check.py` |

**Where the code differs from the text above**

- `--nproc` defaults to `None` and becomes 2 when `--ddp` is given, so that `--nproc` without `--ddp` can be rejected. `--ddp` is also rejected together with `--list-apps` and `--list-gpus`, and it requires a file.
- The launcher adds `TENSORLANG_DDP_WORKER=1` to every worker. A worker gets the parent's argv unchanged, `--ddp` included, so without a marker it could not tell itself from a parent that happens to have `RANK` exported. `maybe_launch` is silent for a marked worker and prints a note for an unmarked `RANK`.
- `{rank}` and `{world_size}` are expanded in every run, with 0 and 1 when not distributed, so one program can be run both ways. Only those two exact tokens are replaced.
- `TensorCompiler.__init__` exits with `[COMPILER] Error: invalid distributed environment: ...` when `RANK` and `WORLD_SIZE` disagree (for example a stale `RANK=3` left exported in a shell with no `WORLD_SIZE`). A stale `RANK=0` alone is harmless.
- `compiler.py` imports `pycuda.autoinit` at module level (line 22), not lazily as section 6.3 assumed. The launcher parent must therefore never import `tensorlang.compiler`, and `tensorlang.py` must import it only after `maybe_launch`. `dist.py` and `launcher.py` import no CUDA code. `dist.init()` can run anywhere, but it should still be called at the start of execution so that the wait for peers includes their compile time (the 120 s default timeout covers an `nvcc` run).
- The host backend computes sums in rank order on rank 0, so results are bit-identical on every rank. A mismatch, a dead peer or a timeout raises `DistError` on every live rank with a message naming the rank and the collective.
- **`tensorlang.py` now imports the compiler, the test runner and the app runner inside the branches that use them.** Before, it imported `TensorCompiler` at the top of the script, and `compiler.py` imports `pycuda.autoinit` at module level, so every invocation created a CUDA context on GPU 0 before `main()` ran. For `--ddp` that would have given the parent a context of its own. A side effect, which I believe but have not confirmed on a GPU, is that `--gpu N` on a single file used to take effect too late (the context already existed) and now takes effect before the compiler is imported; `--test` and `--app` were not affected because they pin their child processes through `pin_env()`. `--list-gpus` no longer needs pycuda at all. A sandbox run of the real script confirmed that with `--ddp --nproc 2` only the two workers import `pycuda.autoinit` (with ranks 0 and 1) and the parent imports nothing CUDA.
- `pin_env()` removes `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` and `TENSORLANG_DDP_WORKER`, so a stale or inherited rank can never reach a test or app subprocess; the launcher sets them again for each worker after calling it.
- **Step 5 differs from section 6.5 in three ways.** Any rank may build the kernel, not only rank 0: every rank takes the same exclusive file lock and the first one in builds while the others reuse the result. This needs no assumption about which rank is ready first. The build writes temporary names and moves the library into place before the source, so "kernel.cu matches the generated code and kernel.so exists" can only be true once the library is complete (the ordinary path writes the source first and can leave a new source next to an old library after a failed `nvcc`; it was left as it is). And a same-run guard: the launcher gives every rank one `TENSORLANG_DDP_RUN_ID`, the build records which code it was built from, and a rank that generates different code during the same run stops with "generated code must not depend on the rank" instead of silently rebuilding. The WGSL transpile output goes to the shared kernel directory.
- **Layout:** `cache/<file>/ws{N}/` holds `kernel.cu`, `kernel.so`, `.lock` and `.built_by`; `cache/<file>/ws{N}/rank{r}/` is that rank's `cache_file_dir`, so tensors, `.grad.npy` files, layer caches and `save()` targets (resolved relative to it) never collide. Ordinary runs still use `cache/<file>/`.
- **The launcher caps BLAS threads per worker** (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` = cores // nproc, at least 1, unless already set). Measured on 8 cores, 2 ranks, `micro_gpt_perf.tl`, NumPy backward: 15.8 s and 16.0 s per rank with each rank using every core, 5.76 s with one BLAS thread each, against 4.7 s for a single process. With `TENSORLANG_GPU_BACKWARD=1` the two ranks took 1.84 s and 2.03 s, within 5 to 10% of one process alone, so both cards work concurrently. The launcher also adds `TENSORLANG_DDP_RUN_ID` (one per launch), which `pin_env()` strips like the other distributed variables.
- **Step 6 as built.** The gradients exchanged are those of the declared `with grad` tensors that have a gradient and are not kept from an earlier pass, sorted by name (the set is taken at the first exchange and kept: after every backward pass the executor adds a `<name>_grad` for every tracked tensor, so deriving it afresh each time exchanged 184 tensors instead of 69 on the micro-GPT), packed into one buffer with the rank's overflow flag as the last element, summed, divided by the world size and unpacked with their original shapes and dtypes. The averaged gradients replace `comp_graph.gradients` and the flag becomes "any rank overflowed", so the executor's existing logic (skip the optimizer step, halve the loss scale) runs identically everywhere. Averaging happens before the loss scale is divided out, which is correct because the scale evolves only from the shared flag. The start-up broadcast covers `requires_grad_tensors` present in the loaded tensors, and runs before uploads and before master weights are initialised. The communicator is created on first use, which is that broadcast.
- **What the CPU tests establish:** with the real autograd on 2 and 4 simulated ranks, gradients averaged over shards equal the whole-batch gradients (to float32 rounding) and are bit-identical on every rank; five SGD steps on shards match single-process training and keep the ranks identical; without the broadcast ranks that start apart stay apart; an overflow on one rank is seen by all. **What they cannot establish** is the wiring inside the GPU execution path; the source-reading tests only guard that the calls sit where they must.

### Verifying on the GPUs

```bash
python3 tools/ddp_check.py                  # 2 ranks, NumPy backward then GPU backward
python3 tools/ddp_check.py --ranks 4 --same-gpu   # 4 ranks on one card, for a quick second opinion
```

Expect `PASS ranks identical`, `PASS ddp vs single` (observed relative differences around 5e-8, against tolerances of 1e-6 to 1e-4 set in `tools/ddp_check.py`) and `PASS weights moved`. `--optimizer adam` and `--model gpt` check Adam and a micro-GPT the same way. `vs float64 reference` is only a note. A failure of `ranks identical` means the ranks applied different updates (a missed averaging or broadcast); a failure of `ddp vs single` with identical ranks means the averaged gradient is not the whole-batch gradient (unequal shards, a loss that is not a mean, or a lost rank). Use `--keep` to inspect `build/ddp_check/` and `cache/build/ddp_check/`.
## 12. Results (v0.5.10, 2026-12-03)

Measured on two GTX 1080 Ti (a PCIe 2.0 board, both cards behind one host bridge), micro-GPT with Adam and the GPU backward. The work ratio is twice the single-process step time divided by the `--ddp` step time; the ceiling is the same ratio for two independent processes at once.

| Model (layers, d, sequence) | Gradients | One process | Two independent | `--ddp` | Work ratio | Ceiling | Exchange cost |
|---|---|---|---|---|---|---|---|
| 2, 64, 32 | 0.47 MB | 20.9 ms | 22.6 ms | 24.7 ms | 1.69x | 1.85x | 2.1 ms |
| 4, 128, 64 | 3.47 MB | 61.4 ms | 76.8 ms | 91.4 ms | 1.34x | 1.60x | 14.6 ms |
| 4, 256, 64 | 13.75 MB | 111.0 ms | 166.4 ms | 225.1 ms | 0.99x | 1.33x | 58.7 ms |

With the NumPy backward at 4, 128, 64: 117.4, 127.9 and 149.2 ms, 1.57x against a ceiling of 1.84x.

**Verification.** Every rank ended bit-identical in every run (2 ranks on 2 GPUs, 4 on one GPU, NumPy and GPU backward). The two-layer network, sharded, differed from one process by 3.6e-08 to 7.1e-08 (SGD and Adam); the micro-GPT's gradients differed from a float64 reference by 8.1e-07 (2 ranks) and 1.3e-06 (4 ranks). Not covered: realistic model sizes, an f16 run where only one worker overflows, more than 2 GPUs.

**What the measurements changed.**

- The exchange sends the declared parameters' gradients only. Deriving the set afresh from the executor's bookkeeping exchanged every tensor computed from a parameter (184 tensors, 8.15 MB against 69 and 3.47 MB); the set is now taken at the first exchange and kept.
- Gradients of derived tensors are not uploaded to the GPU on every step (no kernel reads them), in any run.
- The host backend costs about 4.2 to 4.5 ms per MB of gradient on this machine. At d256 two GPUs are no faster than one: two independent processes reach only 1.33x, because both copy about 76 MB per step through ordinary host memory, and the exchange adds about 59 ms to a 111 ms step.
- NCCL (section 6.6) would not help here before gradients stay on the device: with both cards behind one host bridge it would stage through host memory too. Stage 2 comes first.

**Open questions (section 10), answered.** (1) The start-up broadcast of `with grad` tensors is in. (2) `all_gather` is not built; step 7 is open. (3) Per-rank `save()` uses `{rank}` in the path, and an unplaceholdered path lands in the rank's own directory `cache/<file>/ws{N}/rank{r}/`. (4) The wait timeout is 120 s, set with `TENSORLANG_DIST_TIMEOUT`. (5) Unchanged.

**Tools.** `tools/ddp_check.py` (`--optimizer adam`, `--model gpt`), `tools/ddp_bench.py`, `tools/bench_dist.py`, `tools/count_copies.py`, `tools/pcie_bandwidth.py`, and `TENSORLANG_DIST_PROFILE=1`; see `docs/data_parallel.md`.

