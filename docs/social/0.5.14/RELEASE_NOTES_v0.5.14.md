# TensorLang v0.5.14

Theme: **gradients stay on the device.** With one new switch, the backward pass keeps its gradients in GPU memory from one op
to the next instead of copying each one down to the host and back up. On the d256 micro-GPT the data copied between host and
GPU per step goes from 44.8 MB to 14.4 MB, and every saved tensor stays byte-identical. 326 `.tl` tests and 549 Python tests
pass on 2x GTX 1080 Ti (Pascal, sm_61), with the new switch on; v0.5.13 had 326 and 520.

## Faster

* **`TENSORLANG_DEVICE_GRADIENTS=1`** (with `TENSORLANG_GPU_BACKWARD=1`): the gradients of `add`, `matmul`, `gelu` and
  `layer_norm` stay on the device, and so does the bias-gradient sum of an `add`. A NumPy op that still reads one downloads
  it, once, so results are right while ops move over one at a time. The zero-gradient skip test and the overflow scan run on
  the device (4-byte flags), and Adam copies the gradient into its buffer device to device. Measured on the d256 micro-GPT
  (4 layers, sequence 64, Adam, GPU backward, reuse and device weights on), switch off to on:

  | | off | on |
  |---|---|---|
  | Copied per step | 44.84 MB | 14.40 MB (2.98 up, 11.43 down) |
  | Time inside copy calls | 29.4 ms | 18.7 ms |
  | Single-process step | 83.3, 89.9 ms | 85.3, 83.1 ms |
  | `--ddp`, two GPUs | 170.7, 175.1 ms | 163.1, 168.7 ms |
  | Two independent processes | 120.0, 123.4 ms | 87.7, 90.4 ms |

  Two runs of each, in one session. **The single-process step did not change measurably** (the ranges overlap; switch-off
  runs alone have ranged from 78 to 90 ms on this machine), although 14.4 ms less is spent in copy calls. The `--ddp` step is
  about 7 ms faster in both pairs. Two processes running side by side are about 33 ms faster each; I suspect they were
  competing for host-to-GPU copy bandwidth, but did not check.

  The results are exact, not close: all 372 saved tensors are byte-identical with the switch off and on
  (`tools/compare_reuse.py --switch device-gradients`). The `layer_norm` kernel adds in NumPy's pairwise order with
  round-to-nearest intrinsics that are never fused into multiply-adds, and takes the one operation a GPU rounds differently
  (`** -1.5`) from the host, which has `x`. Its CUDA source is also compiled for the host in a unit test and compared with
  NumPy byte for byte, for row lengths 1 to 4096.

* **A gradient the executor threw away is no longer built.** The executor registered every tensor with autograd, which
  zero-filled a gradient for each of the 184 `with grad` tensors (22.3 MB per step), and then emptied the table before
  `backward()` filled its own. Removed at both backward sites; this applies to every run, with no switch. One run each way on
  the d256 micro-GPT: single-process step 90.5 to 84.5 ms (ranges 90.3 to 91.7 and 83.6 to 90.3), `--ddp` 184.4 to 181.6 ms.
  Suggestive, not conclusive.

## New

* **`tools/compare_reuse.py --switch device-gradients`** compares a program's saved tensors with the switch off and on.
* **The profiler counts every gradient fill.** `tools/profile_backward_ops.py` did not see the zero fill of a tensor whose
  host copy is a placeholder (13.2 MB of 22.3 per step), so its `np.zeros` row showed 119 calls per pass, and 3.0 ms in the
  v0.5.13 notes. It now shows 188 calls and about 6.5 ms per pass.

## Fixed

* Found before release, in the first device-gradient commits: a gradient that reached a tensor through an alias (`identity`)
  was written past the accumulate step, so a later device gradient replaced it instead of adding to it. Only with the switch
  on, only in programs with an alias; the micro-GPT has none. Fixed, with a test that fails on the earlier code.
* Three test modules passed an exported `TENSORLANG_DEVICE_GRADIENTS` to a stand-in that does not take its arguments
  (`test_operand_check`, `test_operand_reuse`, `test_device_weights`); they clear it now. A stub `pycuda` hides this kind of
  failure, because without a device autograd never takes the new path; the suite was re-run with a stand-in device and every
  switch exported.

## Known issues and limits

* **Opt-in**, and it needs `TENSORLANG_GPU_BACKWARD=1`. Off in debug mode. float32 only: f16 uses the NumPy backward.
* **Ops that stay on the host:** `mult`, `softmax`, `softmax_cross_entropy`, `embedding`, `transpose` (about 1 MB per step of
  gradient downloads); `layer_norm` over any axis but the last or rows longer than 4096; the bias sum for a single column or
  more than two dimensions; a loss scale other than 1 (the unscale runs on the host).
* **Porting one op alone costs time.** With only `add` on the device, copies went up (to 51.5 MB per step in a count with
  stand-in kernels) and the step got slower on the GPU (single 87.8 to 98.7 ms, `--ddp` 171.5 to 181.4 ms). The gain
  comes with a connected chain.
* **Still copied per step (14.4 MB):** forward results down 9.1 MB; gradients read by the NumPy ops above 1.1; gradients made
  on the host and sent up 1.3; layer-norm inputs sent up 0.6; start-up 1.1; end-of-run resolve 1.3 (once per run, spread over the steps).
* **The gradient exchange is still host memory over TCP.** It is about half of a `--ddp` step (the "exchange +
  synchronisation" line read 50 to 78 ms over these runs; it is the `--ddp` step minus the two-independent-process step and
  moves with that step). NCCL is not installed on the development machine; peer-to-peer works between the two cards.
* The backward profile (`tools/profile_backward_ops.py`) was not re-run with the switch on; with it on, per-op times land on
  whichever op next waits for the GPU, so compare totals.
* **The cross-entropy loss is summed with `atomicAdd`**, so the loss differs in its last bits between runs (weights do not).
