# TensorLang v0.5.12

Theme: **fewer copies, and the tools that show where the rest are.** The opt-in GPU backward can now read its `matmul` and
`gelu` operands from the device instead of uploading them again, and two diagnostics show which device buffers are current and
which host copies nothing reads. 326 `.tl` tests and 476 Python tests pass on 2x GTX 1080 Ti (Pascal, sm_61); v0.5.11 had
326 and 435.

## Faster

* **`TENSORLANG_GPU_BACKWARD_REUSE=1`** (with `TENSORLANG_GPU_BACKWARD=1`): `matmul` and `gelu` backward read their forward
  operands from the buffers the forward kernels left on the device. Measured on the d256 micro-GPT (4 layers, sequence 64,
  Adam), reuse off to on:

  | | off | on |
  |---|---|---|
  | Copied per step | 74.7 MB | 57.5 MB |
  | Time inside copy calls | 45.5 ms | 39.2 ms |
  | Single-process step | 110.5 ms (106.7 to 117.6) | 98.3 ms (94.9 to 98.9) |
  | Two independent processes | 151.2 ms | 137.2 ms |
  | `--ddp`, two GPUs | 209.1 ms | 195.3 ms |

  Every saved tensor is byte-identical with reuse off and on (372 files, `tools/compare_reuse.py`), and the `.tl` suite passes
  with it on. The step gained about twice the copy-call time removed; why was not measured. The gradient exchange stays near
  58 ms, so the `--ddp` work ratio went from 1.06x to 1.01x: the step got shorter and the exchange did not.

## New

* **`TENSORLANG_GPU_BACKWARD_CHECK=1`**: downloads each operand's device buffer at every backward call and compares it with the
  host array, one summary at exit. 1750 of 1750 operands matched on the benchmark and 493 of 493 across the `.tl` suite.
* **`TENSORLANG_POISON_HOST` and `tools/poison_host.py`**: replace the host copy of a kernel result with NaN, one tensor per
  run, to find which host copies a program never reads. On the d256 micro-GPT 26 of 27 weight matrices were never read on the
  host in 3 of 3 runs each (about 12.9 MB per step), the ceiling for v0.5.13.
* **`tools/compare_reuse.py`** compares a program's saved tensors with reuse off and on.

## Fixed

* **An overflow now writes zero gradients.** With dynamic loss scaling an overflow skipped only the built-in optimizers, so a
  hand-written update (`w = minus(w, mult(lr, w_grad))`) ran on the previous iteration's gradient. It now runs on zeros, which
  leaves `w` alone for plain SGD. A rule with state (momentum) or weight decay still changes `w`, and one that divides by the
  gradient norm without an epsilon gives NaN. `w_grad` reads as zero after such a step, including in `save`.
* **The collector's `core` preset** lacked five modules of the package; a test now checks it against `git ls-files`.

## Known issues and limits

* **Opt-in.** The GPU backward and reuse are both off by default. Reuse trusts the device buffers unless the check is also on.
* **Still copied per step (57.5 MB):** gradient results down 17.2 MB, gradients up for Adam 13.2, updated weights down 13.2,
  forward results down 9.1, incoming gradients up 3.8. Seven backward ops still run in NumPy.
* **The cross-entropy loss is summed with `atomicAdd`**, so the loss differs in its last bits between runs (weights do not).
* **f16** uses the NumPy backward: the GPU backward declines operands that are not float32.
* **Not measured:** the step time of the vectorised `gelu` backward in isolation; a hand-written update across an overflow on a
  GPU. One poisoned diagnostic run failed once for a reason not found.
* Data parallelism is still host memory over TCP, one machine, toy-to-d256 models; no NCCL.
