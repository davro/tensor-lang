# Data-parallel training

`--ddp` trains one model on several GPUs by giving each GPU its own shard of the data. Every worker runs the same program; after each `backward()` the workers average their gradients, so they all take the same optimizer step and stay identical.

```bash
python3 tensorlang.py --ddp --nproc 2 train.tl                    # one worker per GPU (default --nproc is 2)
python3 tensorlang.py --ddp --nproc 4 --ddp-same-gpu train.tl     # several workers on one GPU: development and tests
```

`--ddp` needs a `.tl` file and cannot be combined with `--test`, `--app`, `--list-apps`, `--list-gpus` or `--gpu` (the launcher chooses each worker's GPU).

## A program for it

The only change to a training program is where its data comes from. `{rank}` and `{world_size}` in a `load()` or `save()` path are replaced by the worker's values (and by `0` and `1` in an ordinary run, so the same program also runs on one process). Inside the training loop the loop variable can be added to the path, so that every step of every worker reads its own batch: `load("data/rank{rank}/batch_{step}.npy")` reads `batch_0.npy` of this worker's directory at step 0, `batch_1.npy` at step 1, and so on. The files must all have the declared shape.

```text
let x: Tensor[f32, (32, 8)] = load("data/x_{rank}.npy")        # this worker's shard
let y_true: Tensor[f32, (32, 1)] = load("data/y_{rank}.npy")
let w1: Tensor[f32, (8, 16)] = load("w1.npy") with grad
let w2: Tensor[f32, (16, 1)] = load("w2.npy") with grad

for step in range(5) {
    let h = gelu(matmul(x, w1))
    let pred = matmul(h, w2)
    let loss = mse_loss(pred, y_true)
    backward(loss)
    sgd(w1, w1_grad, 0.1)
    sgd(w2, w2_grad, 0.1)
}

save(w1, "w1_final.npy")        # lands in cache/<program>/ws2/rank0/ and .../rank1/
```

`tools/ddp_check.py` generates exactly this kind of program, with its data, if you want a working example.

## What is synchronised

* **At start-up**, every `with grad` tensor that was loaded takes rank 0's value, before anything is uploaded to the GPU. Workers cannot begin apart; a shape that differs between ranks is an error.
* **After every `backward()`**, the gradients of the `with grad` tensors are averaged across workers, and the overflow flag becomes "any worker overflowed". The executor's existing logic (skip the optimizer step, halve the loss scale) then runs identically everywhere, so dynamic loss scaling stays in step too.
* **Only the declared parameters are exchanged.** The gradients of tensors computed from them (activations and the like) stay as each worker computed them: no kernel reads them, and exchanging them cost 2.35 times the bytes on the micro-GPT (184 tensors and 8.15 MB against 69 and 3.47 MB). The set is taken at the first exchange and kept for the run. The difference shows only in the `.grad.npy` files of the other tensors under `--cache-layers`. `TENSORLANG_DDP_ALL_GRADIENTS=1` averages every gradient again.
* **Derived gradients are not uploaded to the GPU on every step**, in any run, not only `--ddp`: a gradient buffer that does not exist when the program is compiled cannot be read by a kernel, so such a gradient stays on the host. `TENSORLANG_GRAD_UPLOAD=all` restores uploading every gradient.


## What the program has to guarantee

* **Equal shards and a mean loss.** The average of the shard gradients is the gradient of the whole batch only if every shard has the same number of rows and the loss is a mean over them (`mse_loss`, `softmax_cross_entropy`, `mean`). Otherwise training still runs, but not on the gradient you meant.
* **The same program everywhere.** All workers run the same command. If data-dependent control flow makes one worker call `backward()` a different number of times, the run stops with a "ranks disagree" error instead of hanging.
* **Generated code must not depend on the rank.** Only file paths may differ; shapes and literals may not.

## What the launcher does

The parent process starts the workers and waits. If any worker fails, it stops the others and exits with that worker's code (128 plus the signal number for a crash by signal); Ctrl-C or `SIGTERM` stops them all. Rank 0 keeps the terminal; the other workers write their output to `cache/ddp_logs/rank{r}.log`.

| Variable | Value for each worker |
|---|---|
| `RANK`, `LOCAL_RANK` | `0 .. N-1` |
| `WORLD_SIZE` | `N` |
| `MASTER_ADDR` | `127.0.0.1` (a value in the parent's environment wins) |
| `MASTER_PORT` | 29500 if it is free, otherwise any free port (a value in the parent's environment wins) |
| `CUDA_VISIBLE_DEVICES` | this worker's GPU: the parent's `CUDA_VISIBLE_DEVICES` entries in order if set, otherwise the detected GPUs |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | CPU cores divided by `N`, at least 1, unless already set |
| `TENSORLANG_DDP_WORKER`, `TENSORLANG_DDP_RUN_ID` | set by the launcher: a marker, and one random id per launch |
| `TENSORLANG_DIST_TIMEOUT` | read, not set: seconds to wait to connect and for each peer (default 120) |

Asking for more workers than GPUs is an error before anything starts, unless `--ddp-same-gpu` is given.

**Why the thread cap.** With the NumPy backward, each process starts one BLAS thread per core. On 8 cores, two workers that each used all of them took 15.8 s per worker for a run that takes 4.7 s on one process; with the cap, 4.5 s per worker.

## Where the files go

An ordinary run keeps everything in `cache/<program>/`. A `--ddp` run splits it:

```text
cache/<program>/ws{N}/             kernel.cu, kernel.so, .lock, .built_by: one kernel for every worker
cache/<program>/ws{N}/rank{r}/     this worker's tensors, save() targets, .grad.npy files and layer caches
```

The kernel is built once: every worker takes the same file lock, the first one in compiles, and the others reuse the result. The library is moved into place before its source, so a half-finished build is never mistaken for a good one, and a worker that generates different code than the one that built it stops with an error.

## Speed

Measured with the gradient exchange included, on two GTX 1080 Ti (a PCIe 2.0 board), for the micro-GPT of `tools/make_micro_gpt_train.py` with Adam and the GPU backward. The work ratio is twice the single-process step time divided by the `--ddp` step time; the ceiling is the same ratio for two independent processes running at once.

| Model (layers, d, sequence) | Gradients | One process | Two independent | `--ddp` | Work ratio | Ceiling | Exchange cost |
|---|---|---|---|---|---|---|---|
| 2, 64, 32 | 0.47 MB | 20.9 ms | 22.6 ms | 24.7 ms | 1.69x | 1.85x | 2.1 ms |
| 4, 128, 64 | 3.47 MB | 61.4 ms | 76.8 ms | 91.4 ms | 1.34x | 1.60x | 14.6 ms |
| 4, 256, 64 | 13.75 MB | 111.0 ms | 166.4 ms | 225.1 ms | 0.99x | 1.33x | 58.7 ms |

With the NumPy backward at 4, 128, 64 the times are 117.4, 127.9 and 149.2 ms, a ratio of 1.57x against a ceiling of 1.84x.

* **The exchange costs about 4.2 to 4.5 ms per MB of gradient** with the GPU backward (6.1 with the NumPy backward). Rank 0 sums everything and sends the result back through host memory over TCP.
* **At the largest size two GPUs are no faster than one.** Two independent processes already reach only 1.33x there, because both copy operands and results through ordinary host memory (76 MB per step at that size, at about 2 GB/s from one GPU and about 1 GB/s each when both copy), and the exchange adds about 59 ms to a 111 ms step. Keeping gradients and activations on the device (Stage 2 in Future Work) comes before NCCL for that reason; with the two cards behind one host bridge, NCCL here would also stage through host memory.
* **How the numbers are made.** `tools/ddp_bench.py` times one process, two independent processes and `--ddp`; the `--ddp` step time is the median interval between gradient exchanges, read from the run, which leaves out start-up (the start-up of a `--ddp` run varies by a second or more). `tools/bench_dist.py` times the exchange alone between processes, `tools/count_copies.py` lists the host-device copies of a run by call site, and `tools/pcie_bandwidth.py` measures the copy bandwidth of each GPU alone and together.

```bash
python3 tools/ddp_bench.py --steps 5 65 --repeats 5
python3 tools/ddp_bench.py --layers 4 --dim 256 --seq 64 --vocab 512 --steps 5 65 --repeats 5
TENSORLANG_DIST_PROFILE=1 python3 tensorlang.py --ddp --nproc 2 train.tl      # per-worker exchange timings at exit
```

`TENSORLANG_DIST_PROFILE=1` makes every worker print, when it exits, the size of its exchange, the pack, `all_reduce` and unpack time per exchange, and the step interval; the size is shown as a range if it changed during the run. Rank 0's line goes to the terminal and the other workers' to `cache/ddp_logs/rank{r}.log`. A rank whose `all_reduce` is long while the other's is short was waiting for it.


## Checking that it works

```bash
python3 tools/ddp_check.py                          # two-layer network, SGD, 2 ranks: NumPy backward, then GPU backward
python3 tools/ddp_check.py --optimizer both         # SGD, then Adam
python3 tools/ddp_check.py --model gpt              # 2-layer micro-GPT with Adam, one sequence per worker
python3 tools/ddp_check.py --ranks 4 --same-gpu     # four workers on one card
python3 tools/ddp_check.py --model f16-overflow     # f16 with dynamic loss scaling, one worker overflows at one step
```

`--model f16-overflow` checks what the unit tests cannot: that a worker which did *not* overflow still skips the step and halves the loss scale because another one did. It runs a small f16 regression with `# loss_scale: dynamic 64 1000`, each worker loading its own batch at every step (`load("x_{rank}_{step}.npy")`). At one step worker 1 gets a batch whose scaled gradient is about 2.5 times the f16 limit, so it becomes `inf`; every other batch on every worker stays far below it. The check passes if every worker reports exactly one overflow, at that iteration, with the scale going 64 → 32 (it reads the `--debug` output of each worker: worker 0's from the terminal, the others' from `cache/ddp_logs/rank{r}.log`), if the scale is 64, 64, 64, 32, 32, 32 over the six iterations on every worker, if the workers end with bit-identical weights, and if those weights match a float64 run that does not take the skipped step (to 5e-3, which is about ten times the f16 rounding). Without the shared flag, worker 0 would average an `inf` into its weights. It runs the NumPy backward only, since the GPU backward's f16 behaviour is not part of the question.

The program updates with the built-in `sgd`, which an overflow step skips. A hand-written update (`w = minus(w, mult(lr, w_grad))`) still runs on such a step, on a zero gradient since v0.5.12. Before that it ran on the previous iteration's gradient; the first version of the check used one and failed in the final-weights comparison by 1.6e-2, exactly one stale step, while the three checks about the flag itself passed on two GTX 1080 Ti.

The two-layer network is trained on the whole batch and on shards, and the final weights are compared. The micro-GPT (`embedding`, `layer_norm`, `softmax`, `gelu`, `softmax_cross_entropy`) has no batch dimension, so there is no whole-batch run: every worker trains on its own sequence and the result is compared with a float64 NumPy reference that averages the per-sequence gradients, with the gradients after one step, the workers after five Adam steps and the last-step loss of every worker as the checks.

On two GTX 1080 Ti the workers ended bit-identical in every run (2 workers on 2 GPUs, 4 on one GPU, NumPy and GPU backward). The sharded network differed from one process by 3.6e-08 to 7.1e-08 (SGD and Adam), the micro-GPT gradients differed from float64 by 8.1e-07 (2 workers) and 1.3e-06 (4 workers), and its last-step loss by 4e-08 to 1e-07. Not covered by these runs: realistic model sizes and more than 2 GPUs (the f16 run where only one worker overflows is the separate check above).

The unit tests (`python3 -m unittest discover -s tests/python`) check the same equivalence on the CPU with the real autograd, the exchange itself (averaging, which gradients are exchanged, the profiler), the executor's gradient selection and upload filter, and the tools.


## Messages

| Message | Meaning |
|---|---|
| `only N of M ranks connected within T s; missing rank(s) [...]` | A worker died or took longer than the timeout to get ready (a cold compile counts). Look at `cache/ddp_logs/rank{r}.log`, or raise `TENSORLANG_DIST_TIMEOUT`. |
| `ranks disagree on collective #K: rank 0 called all_reduce(float32 [..]) but rank 1 called ...` | The workers do not have the same parameters or shapes, or ran a different number of backward passes. |
| `lost the connection to rank r during ...` / `rank r did not reach ... within T s` | That worker exited, crashed or is stuck. Its log says why. |
| `ranks generated different kernel code during the same run` | Something other than a file path differs between workers. |
| `rank 0 cannot listen on host:port ...` | Set `MASTER_PORT` to a free port. |
| `--nproc N but only M GPU(s) available` | Use fewer workers, set `CUDA_VISIBLE_DEVICES`, or add `--ddp-same-gpu`. |
| `CUDA_VISIBLE_DEVICES contains entries that are not GPU indices` | GPU UUIDs are not supported here; use numeric indices. |
| `invalid distributed environment: RANK=3, WORLD_SIZE=1` | A stale `RANK` in your shell. Run `unset RANK LOCAL_RANK WORLD_SIZE`. |

A data-parallel failure is reported as `[COMPILER] Data-parallel error on rank N: ...`.

## Limits

* One machine: the launcher starts local processes and the workers meet on `MASTER_ADDR` (127.0.0.1 by default).
* Gradients travel through host memory over TCP, not NCCL. NCCL becomes sensible once gradients stay on the device (the Stage 2 item in Future Work).
* POSIX only (the shared kernel build uses file locking), and tested on Linux.
* No explicit collectives in the language yet: averaging happens automatically after `backward()`.
* Verified on toy models (a two-layer network and a 2-layer micro-GPT); realistic sizes and more than 2 GPUs are not covered, and f16 with an overflow on one worker only is checked by `--model f16-overflow`, run so far on two GPUs (see the paragraph under *Checking that it works*). The speed-up was measured on one machine.
* Gradients of tensors computed from `with grad` tensors are not averaged (see What is synchronised).
* On a model whose gradients are around 14 MB (the d256 micro-GPT) two GPUs were no faster than one on that machine (see Speed).


The design and the implementation status are in `docs/handovers/HANDOVER_MULTI_GPU.md`.
