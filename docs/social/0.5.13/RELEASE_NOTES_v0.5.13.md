# TensorLang v0.5.13

Theme: **weights stay on the device, and a profile of what the backward pass does besides arithmetic.** After every built-in
optimizer update the executor no longer has to copy the new weights down to the host; the host copy is a placeholder that
downloads when something reads its values. 326 `.tl` tests and 503 Python tests pass on 2x GTX 1080 Ti (Pascal, sm_61);
v0.5.12 had 326 and 476.

## Faster

* **`TENSORLANG_DEVICE_WEIGHTS=1`**: the result of each `sgd` or `adam` update stays on the device. The host copy is a
  placeholder that knows its shape and dtype without a copy and downloads the values the first time anything needs them (a
  NumPy operation, `save`, printing, the NumPy backward of an operand the GPU backward declines). A reader nobody listed costs
  one copy; it never sees an old value. With reuse on, the GPU backward reads a weight from its device buffer, so a weight
  nothing else reads is never copied down during training. Measured on the d256 micro-GPT (4 layers, sequence 64, Adam, GPU
  backward and reuse on), switch off to on:

  | | off | on |
  |---|---|---|
  | Copied per step | 57.53 MB | 44.84 MB |
  | Time inside copy calls | 34.8 ms | 29.4 ms |
  | Single-process step | 102.6 ms (97.0 to 115.3) | 88.4, 94.7, 89.2 ms (three runs) |
  | `--ddp`, two GPUs | 197.6 ms | 191.7, 183.4, 188.7 ms (three runs) |

  Every saved tensor is byte-identical with the switch off and on (372 files, `tools/compare_reuse.py --switch
  device-weights`), and the `.tl` suite passes with it on (9 of the 326 tests use a built-in optimizer). As in v0.5.12, the
  single-process step gained more than the copy-call time removed (about 13 ms against 5.4 ms); why was not measured. The
  `--ddp` step gained less, because the gradient exchange is unchanged at about 60 ms.

## New

* **`tools/profile_backward_ops.py` splits the time outside the nodes by phase**: before the first node that ran, between
  nodes, after the last node that ran; graph nodes against nodes run; the zero-skip `.any()` replayed on the final gradients.
  On the d256 micro-GPT a backward pass is about 55 ms: `matmul` and `gelu` 27 ms, the seven NumPy ops 12 ms, and 17 ms
  outside the nodes (gradient zero fill, the zero-skip test, the overflow scan), more than all seven NumPy ops together. All
  of it is memory traffic on host-resident gradients, which is the case for moving gradients to the device in v0.5.14.
* **`tools/compare_reuse.py --switch device-weights`** compares a program's saved tensors with the switch off and on; every
  run drops switches inherited from the shell.
* The operand check (`TENSORLANG_GPU_BACKWARD_CHECK=1`) reports a placeholder operand as `no host copy`: not compared, and
  not counted as a match.

## Fixed

* Two test modules failed when GPU backward switches were exported in the shell. `test_operand_check` stubbed `matmul_backward`
  without the `resident` argument; `test_ddp_training` runs its ranks as threads with the real autograd, so
  `TENSORLANG_GPU_BACKWARD=1` sent them to pycuda, whose context belongs to one thread (6 failures on the development
  machine). Both now clear the switches they do not set.
* `tools/poison_host.py` drops `TENSORLANG_DEVICE_WEIGHTS`, which would make every weight look unread.

## Known issues and limits

* **Opt-in.** `TENSORLANG_DEVICE_WEIGHTS` is off by default and off in debug mode. `--cache-layers` files of these parameters
  are written once at the end of the run, from the final value, not at every step.
* **A placeholder reads the buffer as it is when it is first read.** Read after the next update and it gives the newer
  weights. Nothing in the suite does that; autograd registers fresh placeholders every step.
* **Still read on the host at every step:** the nine layer-norm scales, by the NumPy `layer_norm` backward (0.2 MB per 25
  steps). The other 60 parameters are downloaded once, at the end of the run.
* **Still copied per step (44.8 MB):** gradient results down 17.2 MB, gradients up for Adam 13.2, forward results down 9.1,
  incoming gradients up 3.8, start-up 1.1, end-of-run resolve 0.5. Seven backward ops still run in NumPy.
* **The "exchange + synchronisation" line of `tools/ddp_bench.py`** is the `--ddp` step minus the two-independent-process
  step, and the latter varied from 115.6 to 150.1 ms over three runs; compare `--ddp` steps directly.
* **f16** uses the NumPy backward. **The cross-entropy loss is summed with `atomicAdd`**, so the loss differs in its last bits
  between runs (weights do not).
* Peer-to-peer works between the two cards (`nvidia-smi topo -p2p r`); NCCL is not installed, and data parallelism is still
  host memory over TCP, one machine, toy-to-d256 models.
