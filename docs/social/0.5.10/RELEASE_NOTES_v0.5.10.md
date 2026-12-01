# TensorLang v0.5.10

Theme: **data-parallel training, checked and measured.** Data-parallel training across GPUs with one flag, a cheaper GPU backward, and the tools and
tests that measured and checked it. 319 `.tl` tests and 313 Python tests pass on 2x GTX 1080 Ti (Pascal, sm_61); 303 of the
Python tests are new.

## New

* **Data-parallel training: `--ddp`.** `python3 tensorlang.py --ddp --nproc 2 train.tl` starts one worker per GPU on the same
  program (`--ddp-same-gpu` puts several on one card, for development). Each worker trains on its own shard. After every
  `backward()`, in loops and at top level, the workers average the gradients of their `with grad` tensors and agree on the
  overflow flag, so they all take the same optimizer step, skip the same steps and keep the same loss scale. At start-up every
  `with grad` tensor takes rank 0's value, before anything is uploaded. Guide: `docs/data_parallel.md`.
* **`{rank}` and `{world_size}` in `load()` and `save()` paths.** The program chooses its shard:
  `load("data/x_{rank}.npy")`. In an ordinary run they become `0` and `1`, so the same program also runs on one process. Only
  those two exact tokens are replaced.
* **A host-side communicator, `tensorlang/dist.py`.** `all_reduce` (sum, mean, max, min), `broadcast`, `all_gather` and
  `barrier` over TCP, standard library plus NumPy only, with sums taken in rank order so every rank gets identical bits. Ranks
  that call different collectives, a peer that dies, and a timeout all raise `DistError` on every live rank with a message
  naming the rank and the call, instead of leaving the others waiting. The collectives are Python-level for now; the language
  does not expose them yet.
* **A shared kernel build and per-rank output directories.** A `--ddp` run keeps one `kernel.cu` / `kernel.so` in
  `cache/<file>/ws{N}/` and each rank's tensors, `save()` targets and layer caches in `ws{N}/rank{r}/`. Every rank takes the
  same file lock and the first one in compiles; the library is moved into place before its source, so a half-finished build is
  never mistaken for a good one. The launcher gives all ranks of a run one id, and a rank that generates different code than
  the one that built the kernel stops with `generated code must not depend on the rank`.
* **A launcher, `tensorlang/launcher.py`.** Each worker gets `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` and
  its own `CUDA_VISIBLE_DEVICES`. If one worker fails, the others are stopped and the exit code is that worker's (128 plus the
  signal number for a crash by signal); Ctrl-C and `SIGTERM` stop them all. Rank 0 keeps the terminal and the others log to
  `cache/ddp_logs/rank{r}.log`. More workers than GPUs is an error before anything starts.
* **Tools:** `tools/ddp_check.py` (below; `--optimizer adam` and `--model gpt` check Adam and a micro-GPT),
  `tools/ddp_bench.py` (one process against two independent processes against `--ddp`: step times and the work ratio),
  `tools/bench_dist.py` (the gradient exchange alone, between processes, no GPU), `tools/count_copies.py` (the host-device
  copies of a run, by size and by call site), `tools/pcie_bandwidth.py` (copy bandwidth of each GPU, alone and together),
  `tools/profile_backward_ops.py` (backward time by op type, and the work `backward()` does outside the nodes) and
  `tools/bench_gpu_backward.py` (one GPU `matmul` backward call split into allocation, copies and kernels).
  `TENSORLANG_DIST_PROFILE=1` makes each `--ddp` worker print, when it exits, its exchange size and the pack, `all_reduce`
  and unpack time per exchange. The collector gains presets for the new modules and for `tests/python`.
* **Tests (303 new, 313 in `tests/python`):** host backend 36 (real sockets, a real child process that crashes mid-run),
  launcher 33 (real worker processes, signals, a worker that ignores `SIGTERM`), flags, placeholders and the type-checker
  keyword 17, the entry point and `pin_env` 17, shared kernel cache 20 (processes racing for one build, a build that dies
  holding the lock), data-parallel training on the real autograd 15, the check tool 26 and its Adam and micro-GPT modes 40,
  the gradient exchange in `dist.py` (averaging, `only`, the profiler) 26, the executor's gradient selection and upload
  filter 13, the measuring tools 60. None needs a GPU (the executor tests need `pycuda` to import and skip without it).

## Verified

`tools/ddp_check.py` trains a two-layer GELU network (mean-squared error, plain SGD, five steps) on the whole batch in one
process and on shards across N workers, and compares the final weights. Rank 1 onwards start from deliberately different
weights, so the start-up broadcast is part of what is checked.

| Run | Workers identical | Sharded against whole batch |
|---|---|---|
| 2 ranks, 2 GPUs, NumPy backward | bit for bit | 5.4e-08 |
| 2 ranks, 2 GPUs, GPU backward | bit for bit | 5.6e-08 |
| 4 ranks, 1 GPU, NumPy backward | bit for bit | 4.4e-08 |
| 4 ranks, 1 GPU, GPU backward | bit for bit | 5.7e-08 |

The tolerance is 1e-4; the single-process result agrees with a NumPy float64 reference to about 7e-08. The check can fail: the
tests run it against simulated runs that skip the averaging, skip the broadcast, let one rank drift, fail, or never write
their outputs, and each is caught. The unit tests also check, on the CPU with the real autograd and 2 and 4 simulated ranks,
that gradients averaged over shards equal the whole-batch gradients and that five SGD steps stay in lockstep.

**Adam and a transformer.** `tools/ddp_check.py --optimizer adam` repeats the check above with Adam, and `--model gpt` trains
the 2-layer micro-GPT of `tools/make_micro_gpt_train.py` (`embedding`, `layer_norm`, `softmax`, `gelu`,
`softmax_cross_entropy`, five Adam steps, one sequence per worker) and compares it with the float64 reference of that file,
which averages the per-sequence gradients. The gradients are compared after one step without an optimizer, the workers after
five Adam steps, and the last-step loss of every worker against the reference.

| Run | Workers identical | Adam network, sharded against whole batch | Micro-GPT gradients against float64 | Micro-GPT last-step loss against float64 |
|---|---|---|---|---|
| 2 ranks, 2 GPUs, NumPy backward | bit for bit | 4.7e-08 | 8.7e-07 | 4e-08 to 7e-08 |
| 2 ranks, 2 GPUs, GPU backward | bit for bit | 4.9e-08 | 8.1e-07 | 7e-08 |
| 4 ranks, 1 GPU, NumPy backward | bit for bit | 3.6e-08 | 1.3e-06 | 1e-07 |
| 4 ranks, 1 GPU, GPU backward | bit for bit | 7.1e-08 | 1.3e-06 | 1e-07 |

The two key biases of the micro-GPT (`l0_bk`, `l1_bk`) have a gradient that is zero in theory and are not compared. Not
covered: an f16 run where only one worker overflows, and models beyond this toy size.

## Faster

* **The GPU backward reuses its device buffers.** Each `matmul` backward allocated and freed five device buffers, about 0.26 ms
  per call whatever the size. A pool brings that to about 7 microseconds. Per call on the 1080 Ti, for operands of
  64x128x128, 64x128x512 and 64x512x128: 549 to 287, 748 to 467 and 780 to 527 microseconds. The 20-step Adam run of the
  4-layer micro-GPT of `docs/training.md`: 2.03 s to 1.85 s. `TENSORLANG_GPU_BACKWARD_POOL=0` turns the pool off.
* **A cheaper autograd pass.** `backward()` zero-fills with `np.zeros`, tests for a zero gradient with `.any()` and checks for
  overflow with an array method. Results are identical on 600 random graphs (NaN, infinities, FP16 overflow, Fortran-ordered
  and non-contiguous tensors among them). The time outside the nodes fell from 12.0 to 9.7 ms per pass and the backward from
  40.5 to 37.8 ms per pass.
* **Two NumPy-backward workers share the CPU.** With the NumPy backward every process starts one BLAS thread per core, and two
  of them on 8 cores each took 15.8 s for a run that takes 4.7 s on one process. The launcher now sets `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to cores divided by workers (unless already set): 4.5 s per worker.
* **The gradient exchange sends parameter gradients only and copies less.** It used to average the gradients of every tensor
  computed from a `with grad` tensor: 184 tensors and 8.15 MB per step for the micro-GPT of `tools/ddp_bench.py`, against 69
  tensors and 3.47 MB for the parameters. The executor now takes the parameter set at the first exchange and keeps it
  (`TENSORLANG_DDP_ALL_GRADIENTS=1` averages everything again). Packing writes each gradient straight into one buffer, the
  sum is done in place and unpacking returns views, with results identical bit for bit to the earlier code on 2, 3 and 4
  ranks: pack and unpack together fell from 18 ms to 10 ms for the same 8.15 MB, and take 3 ms at 3.47 MB. At d128 the
  exchange fell from about 52 ms to 13 to 18 ms per step.
* **Derived gradients are no longer uploaded to the GPU on every step.** After each `backward()` the executor gave the
  gradient of every tracked tensor a GPU buffer and uploaded it: 179 uploads per step for the micro-GPT, although only the
  gradients of the 69 tensors declared `with grad` are read by a kernel (the optimizers). A gradient with no buffer when the
  program is compiled can be an argument of no kernel, so it now stays on the host (`TENSORLANG_GRAD_UPLOAD=all` restores the
  old behaviour). At d256 that is 8.75 MB and 110 copies fewer per step, 85.6 to 76.5 MB, and about 4% off a single-process
  step (114.5 ms to 111.0 ms). The 319 `.tl` tests pass both with and without the GPU backward.

**Data-parallel speed-up, with the gradient exchange included.** Two GTX 1080 Ti, micro-GPT with Adam, GPU backward. The work
ratio is twice the single-process step time divided by the `--ddp` step time; the ceiling is the same ratio for two
independent processes running at once; the `--ddp` step time is the median interval between gradient exchanges, read from the
run (`tools/ddp_bench.py`).

| Model (layers, d, sequence) | Gradients | One process | Two independent | `--ddp` | Work ratio | Ceiling | Exchange cost |
|---|---|---|---|---|---|---|---|
| 2, 64, 32 | 0.47 MB | 20.9 ms | 22.6 ms | 24.7 ms | 1.69x | 1.85x | 2.1 ms |
| 4, 128, 64 | 3.47 MB | 61.4 ms | 76.8 ms | 91.4 ms | 1.34x | 1.60x | 14.6 ms |
| 4, 256, 64 | 13.75 MB | 111.0 ms | 166.4 ms | 225.1 ms | 0.99x | 1.33x | 58.7 ms |

With the NumPy backward at 4, 128, 64: 117.4 ms, 127.9 ms and 149.2 ms, a ratio of 1.57x against a ceiling of 1.84x. The
exchange costs 4.2 to 4.5 ms per MB of gradient with the GPU backward (6.1 with the NumPy backward). At the largest size two
GPUs are no faster than one: two independent processes already reach only 1.33x, because both copy operands and results
through host memory (below).


## What the profile says about what is next

* **Per op, the GPU backward wins where the NumPy cost is large.** Per call, NumPy against the GPU: `matmul` 2,917 against 517
  microseconds, `gelu` 13,246 against 387. A GPU call still costs about 300 to 400 microseconds in copies and launches, so
  `layer_norm` (about 500) and the small ops (`add` 46, `mult` 82) would gain little until data stays on the device.
* **Where a 38 ms backward pass goes** (before the autograd trimming): `matmul` 42%, work outside the nodes 30%, `layer_norm`
  11.5%, `add` 5.5%, `gelu` 3.9%. Copies are about a quarter of a step and the GPU wait about 1%, so making the per-launch
  synchronisation optional is not worth doing. Stage 2 (gradients resident on the device) is next, and NCCL for data-parallel
  runs follows from it.

* **Where the host-device copies go.** `tools/count_copies.py` on the micro-GPT at d256 with the GPU backward: 76.5 MB per
  step in 502 copies (36.2 up, 40.3 down), about 47 ms of a 111 ms step inside the copy calls, at 1.4 to 2.5 GB/s. Ordinary
  (pageable) host memory copies at about 2 GB/s from one GPU and about 1 GB/s each when both copy, against 6 GB/s pinned
  (`tools/pcie_bandwidth.py`, a PCIe 2.0 board). By call site, per step: the matmul backward uploads its operands (19.2 MB)
  and downloads its gradients (16.4 MB); the parameters are downloaded after every optimizer step (13.75 MB) and their
  gradients uploaded (13.75 MB); forward results are downloaded (9.1 MB); gelu backward moves 3.2 MB. Most of the operands
  and all of the parameters already sit on the device. That volume, and the doubling of copy time when two processes copy at
  once, is why two independent processes reach only 1.33x at d256, and why stage 2 (gradients and activations resident on the
  device) comes before NCCL, which on this machine would also stage through host memory because the two GPUs sit behind one
  host bridge.

## Fixed

* **The compiler created its CUDA context on import.** `tensorlang.py` imported it at the top of the script, so every
  invocation created a context on whichever GPU `CUDA_VISIBLE_DEVICES` named at that moment (GPU 0 by default) before `--gpu`
  was applied, and a `--ddp` parent would have held a context of its own. Importing the compiler and then setting
  `CUDA_VISIBLE_DEVICES=1` left the context on GPU 0 (bus id `0000:01:00.0`). The compiler, the test runner and the app runner
  are now imported where they are used. `--list-gpus` no longer needs pycuda.
* **`pin_env()` removes the distributed variables** (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` and the
  launcher's two markers), so a stale or inherited rank never reaches a test or app subprocess.
* **An inconsistent `RANK` / `WORLD_SIZE` is an error.** The compiler stops with `invalid distributed environment: RANK=3,
  WORLD_SIZE=1` instead of running as a rank that does not exist.

## Known issues and limits

* **Data parallelism is verified on toy models.** A two-layer GELU network with SGD and with Adam, and a 2-layer micro-GPT
  (d8, sequence 6) with Adam, with 2 workers on 2 GPUs and 4 on one GPU. Not run: realistic model sizes, f16 with an overflow
  on one worker only, more than 2 GPUs. The speed-up was measured on one machine (an X58 board with PCIe 2.0, two GTX 1080 Ti
  behind one host bridge, the second card's link seen at gen 1 while idle), and 4 workers on one GPU test the logic, not the
  speed.
* **One machine, host memory, POSIX.** Gradients travel through host memory over TCP with rank 0 doing the summing; there is no
  NCCL. The shared kernel build uses file locking, so `--ddp` needs a POSIX system, and it is tested on Linux only.
* **Equal shards and a mean loss.** The averaged gradient is the whole-batch gradient only then. Unequal shards or a summed loss
  train, but not on the gradient you meant.
* **No explicit collectives in the language yet.** Averaging happens automatically after `backward()`.
* **The NumPy `gelu` backward is slow.** It calls `math.erf` per element (`np.vectorize`): 13 ms for 32K elements, 34 times the GPU
  path, and 30% of the NumPy-backward run. It matters for runs without `TENSORLANG_GPU_BACKWARD=1`.
* **An absolute program path fails.** The compiler builds `cache/<path>` from the path as given, so an absolute path makes the
  cache directory the program file (`File exists`). Use a path relative to the repository.
* **The ordinary kernel build writes the source before running `nvcc`**, so a failed `nvcc` can leave a new `kernel.cu` beside an
  old `kernel.so`. The `--ddp` build does not (it writes temporary files and moves them into place); the ordinary path was left
  as it is.
* **`tools/make_micro_gpt_train.py` writes into `tests/` by default.** A gradient-check run overwrote the committed probe test
  (restored). Use `--out-tl` and `--weights` for check runs.
* **The GPU backward is still opt-in and stage 1.** Operands go up and gradients come back per op; stage 2 will keep them on the
  device. A training loop still sees one fixed batch per worker: `load()` cannot yet be indexed by the loop counter.
* **Derived gradients are not averaged.** Only the gradients of tensors declared `with grad` are exchanged; the gradient of a
  tensor computed from them stays as each worker computed it. It shows only in their `.grad.npy` files under
  `--cache-layers`. `TENSORLANG_DDP_ALL_GRADIENTS=1` averages every gradient again.
* **`--ddp` is no faster than one process at d256.** At 13.75 MB of gradients the exchange costs about 59 ms per step on top
  of a 111 ms step, and two independent processes reach only 1.33x on this machine because both copy through host memory.
  Stage 2 and NCCL are the fix.
* **The start-up of a `--ddp` run varies by a second or more**, which is why `tools/ddp_bench.py` reads the `--ddp` step time
  from inside the run and does not subtract the times of two whole runs.
