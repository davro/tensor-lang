# Handover: starting v0.5.14 (gradients stay on the device)

Written at the end of the v0.5.13 session. `HANDOVER_MULTI_GPU.md` says how data parallelism was built; `HANDOVER_v0.5.13.md`
is the session before this one. Anything marked **not checked** is a fact nobody verified.

## Where things stand

* v0.5.13 is released (`RELEASES.md`, `docs/social/0.5.13/`). On 2x GTX 1080 Ti: 326/326 `.tl` tests (also with
  `TENSORLANG_DEVICE_WEIGHTS=1`), 503 Python unit tests (520 pytest cases), one expected tensor warning (`probe_causal_mask.tl`).
* v0.5.13 delivered: `TENSORLANG_DEVICE_WEIGHTS=1` (`tensorlang/device_weights.py`: a `DeviceResident` placeholder instead of
  the download after every `sgd`/`adam` update); `tools/compare_reuse.py --switch device-weights`; the phase split in
  `tools/profile_backward_ops.py`; two test modules that no longer break when GPU backward switches are exported.
* Measured, d256 micro-GPT, device weights off to on (GPU backward and reuse on): copied per step 57.53 to 44.84 MB, time in copy
  calls 34.8 to 29.4 ms, single-process step 102.6 ms (range 97.0 to 115.3) to 88.4 / 94.7 / 89.2 / 98.5 ms in four runs,
  `--ddp` step 197.6 ms to 191.7 / 183.4 / 188.7 / 188.0 ms.

## The profile that sets v0.5.14 (bench_s5.tl, switches on, 4 timed passes, one run each way)

A backward pass is about 55 to 56 ms of an 89 to 98 ms step:

| | ms per pass | what |
|---|---|---|
| `matmul`, `gelu` nodes (GPU backward) | 27.3 | kernels plus their copies (the profiler cannot separate them) |
| seven NumPy ops | 11.7 | `layer_norm` 5.75, `add` 2.5, `mult` 1.5, `softmax_cross_entropy` 0.75, `embedding` 0.5, `transpose` 0.25, `softmax` 0.25 |
| outside the nodes, in `backward()` | 16.7 | before the first node 7.6, between nodes 2.7, after the last node 5.9, timer overhead 0.5 |

* 115 graph nodes per pass, 115 run, **0 skipped**: on this program the zero-skip test saves nothing. Its `.any()` replay is
  2.36 ms per pass; the loop itself is about 0.4 ms.
* Before the first node: the zero-filled gradient for every tensor in the graph (memory-bound; the profiler's `np.zeros` row
  says 3.0 ms but see "not checked"). After the last node: `np.isfinite(grad).all()` on every gradient, including intermediates.
* All of it is memory traffic on host-resident gradients. An exact `min`/`max` rewrite of the overflow scan was tried in a
  sandbox and was slower there; do not propose it without measuring on the GPU machine.
* Gradient copies still left per step: results down 17.2 MB (`matmul` 16.1, `gelu` 1.1), up for Adam 13.2, incoming up 3.8:
  about 18 ms inside copy calls. Forward results down 9.1 MB are a separate question.
* Ceiling if everything moved: about half of an 89 ms step. New kernels cost something; expect a third to a half of that.
* **Porting one op alone gains nothing**: its neighbours would download the result at once. The gain comes with a connected
  chain. Backward order through a block: loss, `softmax_cross_entropy`, `matmul` (output projection), `layer_norm`, `add`
  (residual), `matmul`, `gelu`, `matmul`, `layer_norm`, `add`, attention (`matmul`, `softmax`, `transpose`), `embedding` last.

## Design to start from

* Hold gradients as `DeviceResident` placeholders in autograd's `self.gradients`, the mechanism v0.5.13 uses for weights: shape,
  dtype and `nbytes` without a copy; values downloaded through `__array__`, arithmetic, indexing, `copy()`, `repr`, or any other
  ndarray attribute (`__getattr__`). A NumPy op that still reads a device gradient then downloads it, so correctness holds while
  ops move one at a time. Gradients belong to autograd's dict, not to the executor's `tensors`.
* Device ops needed: `add`, `mult`, `layer_norm`, `softmax`, `softmax_cross_entropy`, `embedding` (scatter-add into the table
  gradient), `transpose`, and a device accumulate for `gradients[x] += g` (today a NumPy `+=` in `_accumulate_grad`).
* Bookkeeping on the device: lazy zero fill (cudaMemset, or allocate on first contribution, with a zeros fallback for a
  `requires_grad` tensor that never receives one), an any-non-zero test, one overflow flag per step (a 4-byte download).
* Let Adam read the device gradient: `_write_gradients` -> `_upload_gradient` (13.2 MB per step up) goes away for gradients that
  are already on the device. The overflow case must still write zeros (`_write_gradients`, one method for both backward sites).
* Same method as before: each port behind its own switch, `tools/compare_reuse.py`-style byte comparison off against on, then the
  `.tl` suite with it on. Put every new env switch in `tools/compare_reuse.py`'s `SWITCHES` table and in the cleared lists of
  `tools/poison_host.py` and of any test that runs the real autograd in threads.

## What must not change (read before touching `backward()`)

* The zero-skip test (`np.asarray(output_grad).any()`) exists partly so a node with a zero output gradient does not turn
  `0 * inf` into NaN. A device version needs the same answer, not "run the node anyway".
* The overflow scan covers every gradient in `self.gradients`, intermediates included, and `overflow_detected` drives both the
  skipped optimizer and the zero gradients written afterwards (f16 dynamic loss scaling). Scanning only parameter gradients
  changes when an overflow is reported.
* NaN counts as non-zero in the zero-skip test, as in `np.all(g == 0)`.
* The GPU backward declines any operand that is not float32 (returns `None`), so f16 runs use the NumPy backward entirely.
* In data-parallel runs the gradient exchange (`dist`, 13.2 MB per step, about 60 ms of a 188 ms `--ddp` step) reads host
  gradients; a device gradient is simply downloaded there until the exchange itself moves (NCCL).

## NCCL

* Peer-to-peer works: `nvidia-smi topo -p2p r` shows OK both ways; `topo -m` shows PHB (behind one host bridge). So NCCL would
  not need to stage through host memory (`HANDOVER_MULTI_GPU.md` section 6.6). NCCL is **not installed** on the development
  machine (`ldconfig -p | grep nccl` finds nothing); the toolkit is CUDA 12.0.
* With device gradients and NCCL the exchange can run device to device with no host traffic; that is the reason to do the
  device backward first.
* The "exchange + synchronisation" line of `tools/ddp_bench.py` is the `--ddp` step minus the two-independent-process step, and
  the latter varied from 115.6 to 150.1 ms over three runs. Compare `--ddp` steps directly.

## Findings that carry over

* **Exported switches leak into tests and tools.** `TENSORLANG_GPU_BACKWARD=1` in the shell sent `test_ddp_training`'s rank
  threads to pycuda (context belongs to one thread: `LogicError ... no currently active context`), and
  `TENSORLANG_GPU_BACKWARD_REUSE=1` broke `test_operand_check`. `ddp_bench.py` sets the GPU backward itself but takes reuse from
  the shell; `count_copies.py` sets nothing (without exports it measures the NumPy backward). A bare
  `VAR=1 VAR=1` line sets shell variables and exports nothing; use `export`. `env -u VAR ...` runs without one.
* **`ddp_bench.py` deletes its programs unless `--keep` is given**; `profile_backward_ops.py`, `count_copies.py` and
  `compare_reuse.py` need `build/ddp_bench/bench_s5.tl` or `bench_s25.tl`.
* **The autograd registers every host tensor each step** (`execution.py`, the loop's `tensors.items()` registration), reads
  every parameter's shape and dtype, and `matmul` backward passes both operands to the reuse hook. Anything that converts such an
  operand (`np.asarray`, `np.zeros_like`, `np.ascontiguousarray`) downloads a placeholder; v0.5.13 moved those conversions
  (`zeros_for` in autograd, the upload step in `gpu_backward._operand`). Expect the same for gradients.
* **End of run:** device memory is freed before the output tensor is printed, and `interop` reads the compiler's `tensors`
  after the run; placeholders are resolved (`device_weights.resolve_all`) just before the free. Any new placeholder needs the
  same.
* **`loss.npy` varies from run to run** (`atomicAdd` in the cross-entropy kernel). `tools/poison_host.py` treats files that
  differ among its unpoisoned runs as noise; `tools/compare_reuse.py` does not and would report a false FAIL (never a false PASS).
* **One unexplained failure** of a poisoned run (`l0_wq`, 2 of 3 tries, none of 12 later ones); failed outputs are saved under
  `build/poison_host_failures/`. **`requirements.txt` disappeared from the working tree once** after a test run; run
  `git status` after tests, `git restore requirements.txt` fixed it.
* Only 9 of the 326 `.tl` tests use a built-in optimizer, so they are all that exercise `TENSORLANG_DEVICE_WEIGHTS`.

## Not checked

* **Why the single-process step gains about twice the copy-call time removed** (v0.5.12 and v0.5.13 both: about 13 ms against
  5.4 ms in v0.5.13). Not measured.
* **The profiler's `np.zeros` row** (476 calls over 4 passes, 119 per pass) is the same before and after v0.5.13, although
  weights are placeholders from the second step and go through `zeros_for`, whose `np` the profiler's proxy does not replace.
  The count should have dropped; it did not. Either the placeholders are not what autograd sees at that point, or the count
  comes from somewhere else. The 3.0 ms and the 7.6 ms "before the first node" may therefore hide more zero filling than shown.
* A hand-written update across an overflow on a GPU. Reuse and device weights on programs with aliases or rebinds beyond the
  `.tl` suite and the micro-GPT.
* How much of the step the forward results down (9.1 MB) are worth: `poison_host.py --repeat 3` over the forward names has not
  been run (115 tensors x 3 runs, about 40 minutes).

## How I worked, and what carries over

* **No GPU in my environment.** Everything GPU-side is run by you; I verify the logic without one and say which numbers were
  measured where. Do not state a number that was not measured on the relevant machine (a sandbox microbenchmark is not one).
* **No-GPU verification:** the real parser and type checker in-process; the real executor with `pycuda` mocked
  (`tests/python/test_loop_load.py`: `executor_module`, `make_harness`); a NumPy stand-in for the device
  (`test_operand_reuse.py`: `Device`, `Buffer`; `test_device_weights.py`: `Alloc`, `Cuda` with counted downloads); the real
  autograd with a fake compiler (`test_profile_backward_ops.py`); fake runners for the tools. A stub `pycuda` package (empty
  `__init__`, `autoinit`, a `driver` and `compiler` whose calls raise) makes the 13 skipped tests run.
* **Clone the public repository:** `https://github.com/davro/tensor-lang`. `pip install lark pandas` is needed for the whole
  suite without the repository's environment.
* **Method that paid off:** a diagnostic first (check, poison, profile), then the change behind its own switch, then a tool that
  compares saved tensors byte for byte, then the suite with the switch on. A test must be shown to fail on the old code before
  it is trusted. Build every patch on a clone that already has the earlier patches committed (a plain `git diff` compares with
  the index, not with what you applied), and verify the whole sequence with `git apply --check` on a fresh clone.
* **Delivery:** patches against your exact tree, handed over with `present_files`; you apply them, run
  `python3 -m unittest discover -s tests/python` and `bash build.sh --test`, and paste the output. Add files by name when
  committing (never `git add -A`).
* **Baseline commands** (from the repository root, after
  `export TENSORLANG_GPU_BACKWARD=1 TENSORLANG_GPU_BACKWARD_REUSE=1 TENSORLANG_DEVICE_WEIGHTS=1`):
  `python3 tools/ddp_bench.py --layers 4 --dim 256 --seq 64 --backward gpu --keep`,
  `python3 tools/count_copies.py --steps 25 build/ddp_bench/bench_s25.tl`,
  `python3 tools/profile_backward_ops.py build/ddp_bench/bench_s5.tl`,
  `python3 tools/compare_reuse.py --switch device-weights build/ddp_bench/bench_s25.tl`.
  v0.5.13 numbers: 44.84 MB per step, single step about 89 to 98 ms, `--ddp` 183 to 192 ms, backward 56.2 ms per pass.

## Suggested start for v0.5.14

1. Upload `README.md`, this file, `HANDOVER_MULTI_GPU.md`, then let the session clone the repository (or `code.txt`,
   `pytests.txt`, `tools.txt`, `docs.txt` from `tools/collector.py`).
2. Re-measure the baseline with the commands above; check the profile still reads 55 to 56 ms per pass.
3. Resolve the `np.zeros` count in "not checked" first; it decides how large the zero-fill share really is.
4. Build the gradient placeholder and the device accumulate with one op ported end to end (`add`, the simplest), behind its own
   switch, with tests against the NumPy stand-in. Then `layer_norm`, `mult`, `softmax`, the rest. Measure only once a connected
   chain is on the device.
5. Keep NCCL for after the gradients are on the device.
