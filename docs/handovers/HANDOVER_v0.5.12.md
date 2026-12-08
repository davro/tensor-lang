# Handover: starting v0.5.12 (training that stays on the GPU)

Written at the end of the v0.5.11 session. Read `HANDOVER_MULTI_GPU.md` for how data parallelism was built; this file is what
happened after it, and how to begin the next release. Anything marked **not checked** is a fact I did not verify.

## Where things stand

* v0.5.11 is tagged and pushed (`82cdb27..1fc5da7`, tag `v0.5.11`). On 2x GTX 1080 Ti: 326/326 `.tl` tests, 435 Python unit
  tests (456 pytest cases), and the one expected tensor warning (`probe_causal_mask.tl`: its `-1e9` mask is above the verifier's
  1e6 threshold; harmless).
* v0.5.11 delivered: `load()` indexed by the loop variable (`{step}`, `tensorlang/loop_vars.py`), the f16 one-worker-overflow check
  (`tools/ddp_check.py --model f16-overflow`), a vectorised CPU `gelu` backward (`tensorlang/special.py`), absolute program
  paths and `cache_key`, an atomic ordinary kernel build (`kernel_cache.build_kernel`), and `make_micro_gpt_train.py` writing
  to `build/`. Details are in `RELEASES.md` and `docs/social/0.5.11/`.

## The v0.5.12 plan, as the README states it

* Stage 2 of the GPU backward (gradients and activations resident on the device), then NCCL for data-parallel runs.
* Why: two independent processes reach only 1.33x at d256 because every op round-trips through host memory (76 MB per step),
  and the gradient exchange costs about 4.3 ms per MB on top.
* Explicit collectives in the language (`all_reduce`, `all_gather`).

## Open items carried over

1. **The real `gelu` timing.** The vectorised CPU `gelu` backward was measured only in my environment (CDF pass 3.96 to
   1.10 ms, whole backward 3.9 to 1.4 ms, 32K elements, one core). The step time of a NumPy-backward run on the 1080 Ti machine
   is not measured; `RELEASES.md` says so. If you have the number, it is a one-line edit.
2. **Dynamic loss scaling skips only built-in optimizers.** On an overflow `sgd`/`adam`/... are skipped and the scale halves, but
   the new gradients are not written, so a hand-written update (`w = minus(w, mult(lr, w_grad))`) runs on the previous
   iteration's gradient. Found by the first GPU run of the f16 check (1.59e-2 error, reproduced to 1.586e-2 by simulation); not
   specific to `--ddp`. Documented in the README; listed under "Not yet scheduled". Candidate fix: write zero gradients on an
   overflow (makes plain SGD-style updates a no-op and covers an overflow on the very first iteration; a rule with state such as
   momentum would still advance). **Not checked:** what a hand-written update does if the very first iteration overflows.
3. **GPU backward and f16.** `gpu_backward.py` covers `matmul` and `gelu` and is opt-in (`TENSORLANG_GPU_BACKWARD`). I did not
   read it in depth, and its f16 behaviour is **not checked**: the f16 overflow check runs the NumPy backward only, because with
   a float32 backward the f16 gradient would not overflow the same way. Stage 2 must decide what f16 means on the device.
4. **The f16 check is 2 workers on 2 GPUs, a toy model.** 4 workers are covered by the simulated run only.

## What I learned about the code that matters for stage 2

(From reading it in this session; line numbers drift, so search by name.)

* **The NumPy autograd does not recompute the forward pass.** `ComputationGraph.backward` uses the tensor values the executor
  registered, so every activation it needs must be on the host first. This is the reason for the per-op round trip, and the
  thing stage 2 changes. Gradients follow the tensors' dtype (f16 gradients are f16), and `overflow_detected` is set when any
  gradient is non-finite.
* **Where the executor calls backward:** a top-level site and a loop-body site (`_run_for_iterations`, with
  `_execute_for_loop` as a wrapper that binds the loop variable). Both unscale by the loss scale, check overflow, exchange
  gradients (`dist.sync_gradients` / `average_gradients`) and upload them. On an overflow the upload block is skipped
  (`if not overflow:`), and `_skip_optimizer` makes built-in optimizer nodes no-ops. `_refresh_host_tensors` pulls GPU values
  back to the host before backward.
* **Every `load()` goes through `_materialize_let_tensor`**, including loads inside `if` branches and after backward.
* **Data parallelism** (`tensorlang/dist.py`): host memory over TCP, star topology with rank 0 summing, gradients averaged in
  float32 and cast back to their dtype; the overflow flag travels in the same exchange. Only gradients of tensors declared
  `with grad` are exchanged; derived gradients are not.
* **Kernel cache** (`tensorlang/kernel_cache.py`): `cache_key` maps a program path to its cache directory; `build_kernel` /
  `build_kernel_shared` install the library first and the source last.

## How I worked, and what carries over

* **I have no GPU.** I cannot run `.tl` tests, `ddp_check` or any profiler. Everything GPU-side is run by you; I verify the logic
  without one and say plainly which claims are measured where. Hard-won rule from this session: do not state a number you did
  not measure on the relevant machine.
* **No-GPU verification that worked:** (1) real parser and type checker in-process (`check.py`, `build_ast` + `type_checker`);
  (2) the real executor with `pycuda` mocked (`tests/python/test_loop_load.py` shows how, restoring `sys.modules` afterwards);
  (3) the real `compile_and_execute` in a subprocess with `pycuda` mocked and a fake `nvcc` on `PATH`
  (`tests/python/test_compile_stubbed.py`; run it from a directory with a `tensorlang.lark` symlink, since the grammar is read
  relative to the working directory); (4) simulated runs with the real autograd and fault switches
  (`tests/python/test_ddp_f16_overflow.py`).
* **A test must be shown to fail on the old code** before it is trusted (I stashed the fix and reran). Several of this release's
  tests were checked that way.
* **Delivery:** patches built against your exact tree (a pristine worktree with every earlier patch applied), verified with
  `git apply --check` and the full unit suite there, and handed over with `present_files`. You apply them, run
  `python3 -m unittest discover -s tests/python` and `bash build.sh --test`, and paste the output. Add files by name when
  committing (never `git add -A`: your tree has working files).
* **Collector:** `python3 tools/collector.py --out code.txt` (core), `--preset pytests`, `--preset tools`, `--preset docs`.

## Suggested start for v0.5.12

1. Upload: `README.md`, this file, `HANDOVER_MULTI_GPU.md`, `tools/collector.py`, then `code.txt`, `pytests.txt`, `tools.txt` and
   `docs.txt` from the collector (the `tools` preset matters here: `ddp_bench.py`, `bench_dist.py`, `pcie_bandwidth.py`, the
   profilers).
2. Read `gpu_backward.py`, the two backward sites in `execution.py`, `autograd.py`'s matmul/gelu backward and `dist.py` properly,
   then **measure a baseline on your machine** (`tools/ddp_bench.py`, the step profiler) before designing: the plan is justified
   by 76 MB per step and 1.33x at d256, so confirm where the step time goes now.
3. Propose a plan and agree its scope before changing code. Questions to settle first: Is NCCL installed and wanted (it is a
   new dependency; `build.sh` currently installs `lark`, `pycuda`, `numpy`, `tqdm`, `pandas`, `tomli`, `plotly`, `dash`)? Which
   ops move to the device first (matmul and gelu, as stage 1 has them, or the whole micro-GPT)? What should f16 do on the
   device? Should the hand-written-update gap (item 2 above) be fixed first, since stage 2 changes how gradients are written?
4. Keep each step small enough to verify on your GPUs, as in v0.5.11.
