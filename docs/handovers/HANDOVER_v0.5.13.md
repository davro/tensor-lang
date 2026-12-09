# Handover: starting v0.5.13 (more of the training step stays on the GPU)

Written at the end of the v0.5.12 session. `HANDOVER_MULTI_GPU.md` says how data parallelism was built; this file is what
happened after it. Anything marked **not checked** is a fact nobody verified.

## Where things stand

* v0.5.12 is released. On 2x GTX 1080 Ti: 326/326 `.tl` tests, 476 Python unit tests, the f16 overflow check, one expected
  tensor warning (`probe_causal_mask.tl`).
* v0.5.12 delivered (details in `RELEASES.md`): gradients written as zeros on an overflow (`_write_gradients`, one method for
  both backward sites); `TENSORLANG_GPU_BACKWARD_REUSE=1` (the GPU backward reads its `matmul`/`gelu` operands from the device)
  with `TENSORLANG_GPU_BACKWARD_CHECK=1` and `tools/compare_reuse.py`; `TENSORLANG_POISON_HOST` with `tools/poison_host.py`;
  the collector's `core` preset completed.
* Measured, d256 micro-GPT, reuse off to on: 74.7 to 57.5 MB copied per step, single-process step 110.5 to 98.3 ms, `--ddp` step
  209.1 to 195.3 ms. The exchange stays near 58 ms, so the `--ddp` work ratio went from 1.06x to 1.01x.

## What is still copied per step (57.5 MB), and what the next release can do

| Copy | MB/step | Note |
|---|---|---|
| Gradient results down (`matmul`, `gelu` backward) | 17.2 | the host NumPy ops after them need them |
| Gradients up for Adam | 13.2 | `_write_gradients` -> `_upload_gradient` |
| Updated weights down after Adam | 13.2 | **never read on the host for 26 of 27 matrices** (below) |
| Forward results down | 9.1 | `_save_kernel_result`; the NumPy backward reads many of them |
| Incoming gradients up | 3.8 | |
| Start-up | 1.1 | |

* **Weights.** `python3 tools/poison_host.py build/ddp_bench/bench_s5.tl --repeat 3 --only <names>`: 26 of 27 weight matrices
  (`l{0..3}_w{q,k,v,o,f1,f2}`, `w_out`, `wte`, `wpe`) were never read on the host in 3 of 3 runs, and `l0_wq`/`l0_wk` in 6 of 6
  more. Ceiling: about 12.9 MB per step, at most about 8.8 ms of a 98 ms step (the post-Adam download, 0.220 s per 25 steps in
  `count_copies`). The idea: skip that download, and refresh the host copy wherever something reads it (loop exit, `save`,
  `print`, `--cache-layers`, a `matmul` that the GPU backward declines, the end-of-program outputs).
  The 27 include the embedding tables (`wte`, `wpe`) and `w_out`. The layer-norm scales and shifts (`g1`, `g2`, `e1`, `e2`),
  the biases and `ef`/`gf`/`hf` were **not** tested with repeats; the single-run pass called most of them read, and that pass is
  unreliable, so test them with `--repeat 3` before relying on either verdict.
* **Forward results (9.1 MB)** are unconfirmed. The first all-tensor pass used single runs and gave verdicts that disagreed
  between identical layers; only the repeated weight runs are relied on. Run `poison_host.py --repeat 3` over the forward names
  before designing anything for them (115 tensors x 3 runs, about 40 minutes).
* **The NumPy backward** was 43 ms of compute and 22 ms of copies in about 65 ms of backward before reuse; `layer_norm` 5.8
  ms/pass, and 16.6 ms/pass outside the nodes (np.zeros of gradients 7.0, np.isfinite 4.4). `profile_backward_ops.py` shows the
  current split. Device versions of the other seven ops (`layer_norm`, `add`, `mult`, `softmax`, `softmax_cross_entropy`,
  `embedding`, `transpose`) are what keeps gradients on the device.
* **NCCL** is not installed on the development machine (`ldconfig -p | grep nccl` finds nothing), the toolkit is CUDA 12.0
  (supports Pascal), and `nvidia-smi topo -m` shows the two cards as PHB, behind one host bridge. **Not checked:** whether
  peer-to-peer works (`nvidia-smi topo -p2p r`); `HANDOVER_MULTI_GPU.md` section 6.6 says NCCL would stage through host memory
  without it. The exchange (58 ms) is now 30% of a `--ddp` step, so it matters more after each copy removed.
* **f16 on the device.** `gpu_backward.py` declines any operand that is not float32 (it returns `None`), so f16 runs use the
  NumPy backward entirely. There is no device f16 behaviour to preserve; stage 2 decides what it should be.

## Findings that carry over

* **`loss.npy` varies from run to run.** The cross-entropy kernel sums row losses with `atomicAdd` (`generators/nn.py`), so the
  loss differs in its last bits while every weight is identical. `tools/poison_host.py` treats files that differ among its
  unpoisoned runs as noise; `tools/compare_reuse.py` does not, and would report a false FAIL (never a false PASS).
* **One unexplained failure.** A poisoned run of `l0_wq` failed in 2 of 3 tries and in none of 12 later ones; the tool now saves
  a failed run's output under `build/poison_host_failures/`. If it recurs, read that file first.
* **`requirements.txt` disappeared from the working tree once** after a test run, with no command in the shell history naming it.
  Not reproduced, cause not found. Run `git status` after test runs; `git restore requirements.txt` fixed it. The committed
  file is a freeze of the whole environment (it includes unrelated packages).
* **A match in the operand check is automatic at some sites.** `_execute_backward_pass` downloads every device buffer first; only
  a loop body's backward compares host copies that date from the forward pass (see `tensorlang/operand_check.py`).
* **Reuse trusts the device buffers unless the check is also on.** It has been verified on the micro-GPT and the `.tl` suite
  (493 operands, none uploaded), not on programs with aliases or rebinds beyond those. **Not checked:** a hand-written update
  across an overflow on a GPU.

## How I worked, and what carries over

* **No GPU in my environment.** Everything GPU-side is run by you; I verify the logic without one and say which numbers were
  measured where. Do not state a number that was not measured on the relevant machine.
* **No-GPU verification:** the real parser and type checker in-process; the real executor with `pycuda` mocked
  (`tests/python/test_loop_load.py` has the harness: `executor_module`, `make_harness`); the real `compile_and_execute` with a
  fake `nvcc` (`test_compile_stubbed.py`); simulated runs with the real autograd (`test_ddp_f16_overflow.py`); a NumPy stand-in
  for the device (`test_operand_reuse.py`); fake runners for the tools.
* **Clone the public repository.** `https://github.com/davro/tensor-lang` has the whole tree, so a new session can run the
  unit suite (476 tests; 13 are skipped without `pycuda`, and a stub `pycuda` package makes all of them run). The collector's
  `core` preset now lists every tracked module, so `code.txt` is importable too.
* **Method that paid off:** a diagnostic first (check, poison), then the change behind its own switch (reuse), then a tool that
  compares saved tensors byte for byte (`compare_reuse.py`), then the suite with the switch on. Each step was small enough to
  run on your GPUs. A test must be shown to fail on the old code before it is trusted.
* **Delivery:** patches built against your exact tree, verified with `git apply --check` and the unit suite on a fresh clone,
  handed over with `present_files`; you apply them, run `python3 -m unittest discover -s tests/python` and
  `bash build.sh --test`, and paste the output. Add files by name when committing (never `git add -A`).
* **Baseline commands** (from the repository root): `python3 tools/ddp_bench.py --layers 4 --dim 256 --seq 64 --backward both
  --keep` (leaves `build/ddp_bench/bench_s5.tl` and `bench_s25.tl`), `python3 tools/count_copies.py --steps 25
  build/ddp_bench/bench_s25.tl`, `python3 tools/profile_train_step.py ...`, `python3 tools/profile_backward_ops.py ...`, all with
  `TENSORLANG_GPU_BACKWARD=1` exported, and `python3 tools/compare_reuse.py build/ddp_bench/bench_s25.tl`.

## Suggested start for v0.5.13

1. Upload `README.md`, this file, `HANDOVER_MULTI_GPU.md`, `tools/collector.py`, then `code.txt`, `pytests.txt`, `tools.txt`,
   `docs.txt` from the collector (or let the session clone the repository).
2. Re-measure the baseline on your machine with the commands above (v0.5.12 numbers: 57.5 MB per step, 98.3 ms single, 195.3 ms
   `--ddp`).
3. Agree the scope: the weight downloads first (smallest, best evidence, about 12.9 MB per step), or the device backward ops
   (bigger, removes gradients' round trip and the NumPy compute). Keep NCCL for after the copies, and check peer-to-peer first.
4. For the weight downloads: build an eligibility rule (a parameter whose only consumers are kernels, the built-in optimizer and
   the reused `matmul`/`gelu` backward), test it without a GPU, put the skip behind its own switch, compare saved tensors with
   it off and on, then run the `.tl` suite with it on. The risk is a stale host copy read later without an error.
