# TensorLang v0.5.11

Theme: **wider checks and the small gaps.** A data-parallel loop can now read a different batch at every step, the shared
overflow flag is checked on real runs in f16, and four small gaps found while measuring v0.5.10 are closed. 326 `.tl` tests
and 435 Python tests pass on 2x GTX 1080 Ti (Pascal, sm_61); v0.5.10 had 319 and 313.

## New

* **`load()` indexed by the loop variable.** In a `for` loop, the loop variable's name in braces is replaced by its current
  value, so each iteration reads its own file:

  ```text
  for step in range(100) {
      let x: Tensor[f32, (32, 8)] = load("data/rank{rank}/batch_{step}.npy")
      ...
  }
  ```

  Until now every iteration re-read one fixed file, so each worker trained on a single batch. `{rank}` and `{world_size}` are
  still filled in once, when the program is parsed; the loop variable is filled in by the executor at each iteration, from a
  binding that is set per iteration and put back when the loop ends, however it ends. Nested loops work (`load("d/{step}_{k}.npy")`),
  and an inner loop may reuse an outer loop's name. The rules live in `tensorlang/loop_vars.py`.
  * **`[E-LOOP-VAR]`** (type checker): a loop variable used in a `load()` outside its own loop's body, reported for every
    such load, naming the `let` and the path. A `{name}` that no loop declares stays in the path as written, so file names with braces
    keep working, and a loop without placeholders behaves as before.
  * **`[E-LOAD-LOOP]`** (run time): the file of some iteration is missing, or has a shape other than the declared one. The
    message names the path and the iteration (`step = 3`). A loop of N iterations needs N files; there is no wrap-around.
  * Without a declared shape the type checker reads the file of iteration 0 to infer it (`--debug-info` notes it); the files of
    later iterations are checked as they load. `{rank}` and `{world_size}` always mean the worker, so a loop variable of
    that name cannot be used this way.
* **`tools/ddp_check.py --model f16-overflow`.** An f16 regression with `# loss_scale: dynamic 64 1000`, where every worker
  loads its own batch at every step (`x_{rank}_{step}.npy`) and one worker, at one step, gets a batch whose scaled gradient is
  2.6 times the f16 limit and becomes `inf`. The check reads each worker's `--debug` output. See Verified.
* **`tensorlang/special.py`**: `normal_cdf`, a pure-NumPy normal CDF accurate to about 1e-15 (standard library and NumPy only; no
  SciPy). The CPU `gelu` backward uses it (see Faster).
* **Tests (122 new, 435 in `tests/python`; 7 new `.tl`):** the indexed `load()` 29 (the real parser, type checker and executor, with
  `pycuda` mocked: six fail on the v0.5.10 executor), the f16 check 37, `normal_cdf` and the `gelu` backward 18, the
  generator's output location 9, the compiler end to end with a fake `nvcc` 9 (five fail on the v0.5.10 code), and 20 more
  for the kernel cache (`cache_key`, the ordinary build). The `.tl` tests are `for_loop_load_indexed.tl` (three batches that
  sum to something one file could not give), `_f16`, `_nested`, `_rank` (`{rank}` and `{step}` in one path), and three
  diagnostics: a loop variable outside its loop, a loop with one more iteration than files, a file of the wrong shape.
  None of the new Python tests needs a GPU.

## Verified

`python3 tools/ddp_check.py --model f16-overflow` runs a small f16 regression with dynamic loss scaling on 2 workers. Worker 1
overflows at step 2; every other batch on every worker, at every step, stays at least 100 times below the f16 limit (checked with
the real autograd in f16, for 2 and for 4 workers: one overflow, on one worker, at one step). Worker 0 never overflows
locally, so what is checked is that it still skips the step and halves the loss scale because worker 1 did.

| Check | Result on 2 GPUs |
|---|---|
| Workers identical | bit for bit |
| Overflow seen by every worker | one event on each, at iteration 3, scale 64 to 32 |
| Scale agreed | 64, 64, 64, 32, 32, 32 on both workers |
| Final weights against a float64 run that skips the step | 3.65e-04 (tolerance 5e-03; f16 rounding about 4e-04) |
| The check can tell | applying the step instead would put the weights 1.05 off |

Without the shared flag, worker 0 would average an `inf` into its weights. The checks can fail: the tests run them against
simulated runs (the real autograd and the executor's skip-and-halve logic) with a flag that is not shared, a scale that is
not halved, a step applied anyway, ranks that drift or never got rank 0's weights, and empty debug output, and each is caught
by the check that names it. NumPy backward only: the GPU backward covers `matmul` and `gelu`, and its f16 behaviour is not
part of this check.

**The first run failed, and found something.** The three checks about the flag passed, but the final weights were 1.59e-02
from the float64 run (tolerance 5e-03). The cause is in the executor, and is not specific to `--ddp`: an overflow skips only
the built-in optimizers (`sgd`, `adam`, ...) and does not write the new gradients, and the first version of the check updated
with `w = minus(w, mult(lr, w_grad))`, an ordinary statement, which ran once more with the previous iteration's `w_grad`.
One extra update with the previous gradient reproduces the error (1.586e-02). The check now updates with `sgd`, which the
executor does skip, and a test pins the signature. See Known issues.

## Faster

* **The CPU `gelu` backward no longer calls `math.erf` once per element.** `np.vectorize(math.erf)` took 13 ms for 32K elements
  in the v0.5.10 measurements and was 30% of a NumPy-backward run. `normal_cdf` replaces it with a Chebyshev fit of
  `erfc(z) exp(z^2) / t`, `t = 2 / (2 + z)`, evaluated by Horner in a few dozen NumPy passes; its 18 coefficients are computed
  from `math.erfc` the first time they are needed, so there is no table of constants to trust. Both tails are computed from
  `erfc`, so there is no `1 + erf(x)` cancellation. Measured on one CPU core in the development environment, 32K elements:
  the CDF pass 3.96 ms to 1.10 ms, the whole backward 3.9 ms to 1.4 ms. Against `math.erfc` the error is under 1e-15
  absolute and under 1.2e-14 relative in the lower tail down to x = -8.4. The float32 gradient is bit-identical to the old
  code for |x| < 5 and differs by under 1e-14 beyond, where the old form carried 1e-16 of rounding noise. **Not yet measured:**
  the step time of a real NumPy-backward run on the 1080 Ti machine.

## Fixed

* **An absolute program path no longer fails.** `Path("cache") / "/abs/p.tl"` is `/abs/p.tl`, so the cache directory used to be
  the program file (`File exists`). The cache directory of a program is now a function of its path: relative to the working
  directory it is used as it is, an absolute path inside it maps to the same name (so `tests/p.tl` and `/repo/tests/p.tl` share
  one kernel), and a path outside it goes under `cache/__external__/` with its full path. A path that climbed out of `cache/`
  through `..` used to write there too; it no longer can.
* **The ordinary kernel build is atomic.** It wrote `kernel.cu` first and then ran `nvcc`, so a failed `nvcc` left a new source
  beside an old library, and an interrupted one left a source that no longer described the library; the next run trusted the
  pair. It now builds the way the `--ddp` build does, to temporary names, library first and source last, with the same
  install routine for both. A failed build keeps the previous `kernel.cu` and `kernel.so` untouched and keeps the failing
  source as `kernel.failed.cu` until a later build succeeds.
* **`tools/make_micro_gpt_train.py` writes to `build/` by default.** Its defaults used to be the committed probe and its
  fixtures, so a run without `--out-tl` and `--weights` replaced a test (a gradient-check run once did). `--update-probe` is the
  one flag that regenerates the committed probe; regenerating it reproduces the committed files byte for byte. The tool also
  closes the files it writes.

## Known issues and limits

* **An overflow skips only the built-in optimizers.** With dynamic loss scaling, `sgd`, `adam` and the others are skipped and the
  scale is halved, but a hand-written update such as `w = minus(w, mult(lr, w_grad))` still runs, on the previous iteration's
  gradient: one extra step with a stale gradient. Not specific to `--ddp`. With a dynamic loss scale, update with a built-in
  optimizer. What a hand-written update does if the very first iteration overflows has not been checked.
* **The f16 check covers 2 workers on 2 GPUs, NumPy backward, a toy model.** 4 workers are covered by the simulated run only.
* **One file per iteration.** An indexed `load()` reads N files for N iterations, each of the declared shape; no wrap-around, no
  shuffling. `{step}` works in `load()` paths only. The type checker looks at iteration 0, so a file of the wrong shape later in
  the loop stops the run when it is reached.
* **Data parallelism is verified on toy models.** Not run: realistic model sizes, more than 2 GPUs. The speed-up was measured
  on one machine (an X58 board with PCIe 2.0, two GTX 1080 Ti behind one host bridge), and 4 workers on one GPU test the logic,
  not the speed. `--ddp` is still no faster than one process at d256 (13.75 MB of gradients), as in v0.5.10.
* **One machine, host memory, POSIX.** Gradients travel through host memory over TCP with rank 0 doing the summing; there is no
  NCCL.
* **Equal shards and a mean loss.** The averaged gradient is the whole-batch gradient only then.
* **No explicit collectives in the language yet.** Averaging happens automatically after `backward()`.
* **The GPU backward is still opt-in and stage 1.** Operands go up and gradients come back per op; stage 2 will keep them on the
  device.
* **Derived gradients are not averaged.** Only the gradients of tensors declared `with grad` are exchanged.
