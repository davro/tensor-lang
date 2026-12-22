# Training in TensorLang

How to write a training loop, which loss and optimizer to use, the opt-in speed options, and how to check that a training
program is right. The language reference for loops is in the README ([Training Loops](../README.md#training-loops)); this page
covers what you need to train something real. Numbers were measured on a GTX 1080 Ti (Pascal, sm_61).

## A training step

Mark parameters `with grad`, compute a loss, call `backward(loss)`, and update. The gradient of a parameter `W` is available
as `W_grad`.

```text
let x: Tensor[f32, (4, 3)] = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
let target: Tensor[f32, (4,)] = [0.0, 1.0, 1.0, 0.0]
let W: Tensor[f32, (3, 2)] = [[0.1, -0.2], [0.3, 0.2], [-0.1, 0.4]] with grad
let lr: Tensor[f32, (1,)] = [0.5]

for step in range(3) {
    let logits = matmul(x, W)
    let loss = softmax_cross_entropy(logits, target)
    backward(loss)
    let W_updated = minus(W, mult(lr, W_grad))
    W = W_updated
}
```

This is `tests/softmax_cross_entropy_train.tl`; the loss falls from 0.7996 to 0.6245 over the three steps. The loop count must
be an integer literal, and a rebind needs a name on the right-hand side (`W = W_updated`).

## Losses

| Loss | Takes | Use it for |
|---|---|---|
| `softmax_cross_entropy(logits, targets)` | logits, N-D (last dimension = classes); `f32` class indices of shape `logits.shape[:-1]` | **Classification and language models.** Fused and numerically stable. Gradient `(softmax - onehot) / N`. Result: an f32 scalar, the mean over rows |
| `mse_loss(pred, target)` | same-shaped tensors | Regression. The result is a `(1,1)` tensor |
| `cross_entropy(probs, targets)` | **probabilities**, class-index targets | Evaluation on probabilities. **Not for training after `softmax`** |

**Do not train with `softmax` followed by `cross_entropy`.** `cross_entropy` takes probabilities, but its backward is the
gradient with respect to *logits*, `(p - onehot)/N`. After a `softmax`, that wrong gradient is pushed through the softmax's
backward, and the loss decreases for a while while the weights move the wrong way (about 2.5 times too small on the test
case, and a cosine of 0.71 with the true gradient on a random 5-class example). The loss value is correct, so nothing looks
broken. `softmax_cross_entropy` takes the logits directly. It also survives logits of magnitude 1000, where `softmax` followed
by `-log` would overflow or hit the probability clamp (`tests/softmax_cross_entropy_stable.tl`).

`softmax_cross_entropy` errors: `E-SCE-ARGS` (needs two arguments), `E-SCE-SHAPE` (logits need at least two dimensions;
targets must have `logits.shape[:-1]`), `E-SCE-DTYPE` (targets must be f32, because f16 cannot represent ids above 2048;
logits f32 or f16), and the run-time `E-SCE-TARGET` (a target that is not an integer in `[0, classes)`).

## Optimizers

The optimizer is a statement in the loop body, after `backward()`. Arguments are positional:

```text
sgd(W, W_grad, 0.1)
adam(W, W_grad, 0.001)                        # lr
adam(W, W_grad, 0.001, 0.9, 0.999, 1e-8)      # lr, beta1, beta2, eps (these are the defaults)
```

For the example above, replace the two update lines with `adam(W, W_grad, 0.1)` (and drop `lr`).

* Adam's `m` and `v` buffers are allocated once per parameter and persist across iterations.
* For an `f16` parameter the optimizer keeps float32 master weights and float32 `m` and `v`, and casts back to f16.

**Adam and tight tolerances.** Adam divides each gradient by its own size, so float32 noise on a near-zero gradient becomes a
full-size step. A parameter whose true gradient is exactly zero (for example the key bias in attention: softmax ignores a
constant added to every score) is moved by about `lr` per step in a direction set by rounding noise. So do not compare final
weights element by element at `rtol=1e-5`. Compare the loss, or compare gradients (see below).

## Speed options (opt-in)

These are environment variables; nothing changes unless you set them.

| Variable | Effect |
|---|---|
| `TENSORLANG_GPU_BACKWARD=1` | Runs the `matmul` and `gelu` backward on the GPU. Everything else still runs in NumPy on the CPU. `=2` also prints a usage line at exit. `TENSORLANG_GPU_BACKWARD_MIN=<n>` skips operands smaller than n elements. `TENSORLANG_GPU_BACKWARD_POOL=0` turns off the device-memory pool (on by default; results are identical either way) |
| `TENSORLANG_GPU_BACKWARD_REUSE=1` | With the GPU backward: `matmul` and `gelu` read their forward operands from the device buffers the forward kernels left, instead of uploading the host arrays. Needs the same dtype and shape; anything else is uploaded. Prints `[OPERAND REUSE]` at exit with how many operands were read from the device. The incoming gradient is still uploaded and the results downloaded |
| `TENSORLANG_DEVICE_WEIGHTS=1` | The result of each built-in optimizer update stays on the device; the host copy is a placeholder (shape and dtype, no values) that downloads once when something reads its values. With reuse on, the GPU backward reads such a weight from its buffer, so a weight nothing else reads is never copied down during training. Resolved before device memory is freed at the end; `--cache-layers` files of these parameters are written then. Prints `[DEVICE WEIGHTS]` at exit with how many updates stayed on the device and which parameters were downloaded later. Off in debug mode. With `TENSORLANG_GPU_BACKWARD_CHECK=1` such operands are reported as `no host copy`: not compared, not a match On the d256 micro-GPT only the layer-norm scales are still read on the host at every step (by the NumPy `layer_norm` backward), and copies fall from 57.5 to 44.8 MB per step |
| `TENSORLANG_DEVICE_GRADIENTS=1` | With the GPU backward: gradients stay on the device between backward ops (`add` and its bias sum, `matmul`, `gelu`, `layer_norm` over the last axis), as do the zero-gradient test, the overflow scan and the copy into Adam's buffer. A NumPy op that reads one downloads it once. Byte-identical results (`tools/compare_reuse.py --switch device-gradients`); float32 only, off in debug mode. Prints `[DEVICE GRADIENTS]` at exit. On the d256 micro-GPT copies went from 44.8 to 14.4 MB per step and a `--ddp` step by about 7 ms; a single-process step did not change measurably. With only some of the ops on the device a step is slower, so the switch is for the whole chain, not one op |
| `TENSORLANG_GPU_BACKWARD_CHECK=1` | With the GPU backward: downloads each operand's device buffer at every backward call and compares it byte for byte with the host array; prints `[OPERAND CHECK]` at exit. Slower; results unchanged. With reuse also on, a buffer that does not match is uploaded instead. Where backward first downloads every buffer, a match is automatic, so the evidence is in loop bodies (see `tensorlang/operand_check.py`) |
| `TENSORLANG_POISON_HOST=list\|all\|a,b` | A diagnostic for `tools/poison_host.py`: replaces the host copy of kernel results with NaN (same shape and dtype) so that a program which reads it changes its results. The saved `--cache-layers` values and the device buffers are untouched |
| `TENSORLANG_HOST_SYNC=full` | Restores the old behaviour of re-downloading every tensor before each loop's backward pass. The default downloads only what the host does not have. `=check` does the full download and reports any stale host copy at exit |

On a 4-layer GPT (867K parameters, sequence 64, width 128), 20 Adam steps, warm, measured on a GTX 1080 Ti (v0.5.9 plus the
device-memory pool): **4.8 s with the NumPy backward, 1.85 s** with `TENSORLANG_GPU_BACKWARD=1`. The backward alone went from 3.7 s
to 0.83 s. The GPU backward is "stage 1": operands go up and gradients come back for each `matmul`, which costs about 0.2 s of the
1.85 s run. Counting the forward results that are copied to the host after every kernel as well, copies come to about 0.5 s, more
than a quarter of the run. Before the pool, each `matmul` backward allocated and freed five device buffers, about 0.26 ms per call
(0.17 s per run); the pool reuses them, and the run went from 2.03 s to 1.85 s.
From v0.5.12 `TENSORLANG_GPU_BACKWARD_REUSE=1` removes the operand uploads: on the d256 micro-GPT (4 layers, sequence 64, GTX 1080 Ti) copies went from 74.7 to 57.5 MB per step and a single-process step from 110.5 to 98.3 ms, with every saved tensor byte-identical (`tools/compare_reuse.py`). It is off by default; the GPU backward itself is opt-in too. Gradients agree with a float64 reference to about 1e-6 norm-wise. The backward `matmul` uses a simple tiled kernel, not cuBLAS.

### Where does the time go?

```bash
# generate a program to profile (see "Checking that a training program is right" below)
mkdir -p build
python3 tools/make_micro_gpt_train.py --perf --dim 128 --seq 64 --layers 4 --vocab 256 --ff-mult 4 --steps 20 \
    --out-tl build/micro_gpt_perf.tl --weights build/micro_gpt_perf

# run twice: the first run compiles kernels (about 8.7 s here), so keep the second
TENSORLANG_GPU_BACKWARD=1 python3 tools/profile_train_step.py build/micro_gpt_perf.tl
TENSORLANG_GPU_BACKWARD=1 python3 tools/profile_train_step.py build/micro_gpt_perf.tl --cprofile 25
```

It prints GPU wait, device-to-host and host-to-device copies, and the backward (with its own copies shown underneath); "rest"
is everything else (launches, optimizer kernels, loading, printing). Run with debug flags off. `--cprofile` made this run about
three times slower (6.3 s against about 2 s), so use it to rank functions, not to time phases.

A warm run of the program above (v0.5.9 plus the device-memory pool, GTX 1080 Ti):

```text
phase                seconds    share   calls        MB
GPU wait               0.020     1.1%    3720      0.00
copy GPU->host         0.166     9.0%    3720    163.09
copy host->GPU         0.136     7.4%    5102    170.05
backward (total)       0.828    44.7%      20      0.00
  of which copies      0.200    10.8%    3540    258.21
  of which compute     0.629    33.9%
rest                   0.703    37.9%
TOTAL wall             1.854
```

Without `TENSORLANG_GPU_BACKWARD=1` the same run takes 4.84 s, of which the backward is 3.74 s (77%) and "rest" is 0.77 s, close to
the 0.70 s above. The GPU wait is small because the kernels are short, so GPU arithmetic is not the bottleneck; the time goes to copies,
Python-side launches, and the backward's NumPy ops and bookkeeping.

## Checking that a training program is right

* **`tools/make_micro_gpt_train.py`** generates a training program for a small pre-LN GPT with a float64 NumPy reference that has
  its own hand-written backward. Before it writes anything it checks the reference against finite differences, runs ten
  deliberate bugs (no causal mask, wrong scale, a missing residual, relu for gelu, SGD for Adam, and so on) and refuses to write
  unless each one changes the result, and checks that float32 rounding alone would not fail the runner. The default writes
  `build/micro_gpt_train.tl` and its weights in `build/micro_gpt_train/`, which git ignores; `--update-probe` is the one flag that
  regenerates the committed `tests/probe_micro_gpt_train.tl` and `tests/fixtures/micro_gpt/` (until v0.5.11 the defaults *were* those
  files, so a run without flags overwrote a test). `--perf` writes a larger program without a reference, for profiling:
  `--perf --dim 128 --seq 64 --layers 4 --vocab 256 --ff-mult 4 --steps 20 --out-tl build/micro_gpt_perf.tl --weights build/micro_gpt_perf`.
* **`tools/compare_micro_gpt.py`** compares what the GPU produced with the reference. For gradients, generate with
  `--no-optimizer --steps 1`, run with `--cache-layers`, then `compare_micro_gpt.py --grads`: float32 noise is about 1e-6
  norm-wise, and anything above 1e-4 is a real difference. Delete the cache folder before re-running, because `--cache-layers`
  does not overwrite files that already exist.
* **`tools/check_adam_bias.py`** measures the accuracy of the Adam bias-correction terms on your GPU.

## What runs today, and what does not

* A 162M-parameter, 12-layer GPT (width 768, vocabulary 50,257, sequence 64) with random weights ran three Adam steps on one
  11 GB card at about 10.8 s per step (warm). That is a stress test, not a trained model, and it was not compared with a
  reference at that size. Memory is about 16 bytes per parameter for the weights, gradients and Adam state.
* **One file per iteration.** A `load()` in a loop reads a different batch at each step when its path names the loop variable (`load("batch_{step}.npy")`; see the README's Load section). It reads one file per iteration, each of the declared shape, so a run of N steps needs N files (per worker, with `{rank}` in the path too); there is no shuffling and no wrap-around. A path without the loop variable still reads the same file every iteration.
* **Backward is mostly CPU.** Only `matmul` and `gelu` can run on the GPU, so every other op's backward runs in NumPy.
  Forward results are still copied to the host after each kernel.
* **No multi-head training generator yet.** The generator above uses one head and separate q, k and v; GPT-2 has 12 heads and
  a fused QKV weight, so fine-tuning GPT-2 small needs that extension.
* With `--cache-layers`, the last iteration's loop-body tensors (`loss`, `<param>_grad`) are saved, and that is what the test
  runner compares. In a loop the gradient is `<param>_grad`; `<param>.grad` is only available after a top-level `backward()`.

## Tools

| Tool | Purpose |
|---|---|
| `tools/profile_train_step.py` | Where a run spends its time |
| `tools/profile_backward_ops.py` | Backward time by op type, plus the work `backward()` does outside the nodes |
| `tools/count_copies.py` | Host-device copies of a run, by size and by call site |
| `tools/compare_reuse.py` | Runs a program with operand reuse off, off and on, and compares every saved tensor byte for byte |
| `tools/poison_host.py` | One run per downloaded tensor with its host copy poisoned: which host copies a program never reads (`--repeat N`, `--only a,b`). Use a short program such as `bench_s5.tl` from `tools/ddp_bench.py --keep` |
| `tools/bench_gpu_backward.py` | One GPU `matmul` backward call split into allocation, copies and kernels |
| `tools/make_micro_gpt_train.py` | Training-program generator with a float64 reference and a mutation check |
| `tools/compare_micro_gpt.py` | GPU results against the reference (final weights, or `--grads`) |
| `tools/check_adam_bias.py` | Accuracy of Adam's bias correction on your GPU |
| `tools/ddp_check.py` | Data-parallel training against whole-batch training: same final weights on every rank and as one process (see `docs/handovers/HANDOVER_MULTI_GPU.md`); `--model f16-overflow` checks the shared overflow flag with an f16 run where one worker overflows |
