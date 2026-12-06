**TensorLang v0.5.11 is out: every step of every worker can now read its own batch, and a check that failed on its first run found a real gap.**

TensorLang is an open-source tensor language: you write the math, it compiles to CUDA kernels. Until now a training loop saw one fixed batch per worker. Now the loop variable can go in the path:

```
for step in range(100) {
    let x: Tensor[f32, (32, 8)] = load("data/rank{rank}/batch_{step}.npy")
    ...
}
```

`{rank}` picks the worker's shard, `{step}` picks the iteration's file. Nested loops work, a missing file or a file of the wrong shape stops the run with a message naming the path and the iteration, and using `{step}` outside its loop is a compile-time error.

**Checking the shared overflow flag on real runs:**
In f16 training with dynamic loss scaling, workers must agree when a step overflows. I built a check where one of two workers gets a batch that overflows at one step, and the other never does. On two GTX 1080 Ti the worker that never overflowed still reported the overflow, skipped the step and halved the loss scale with the other (64 to 32), and the workers ended **bit-identical**, within 3.65e-4 of a float64 run that skips the step.

**The first run failed.** The checks about the flag passed, but the final weights were 1.6e-2 off. The cause was in the executor, not in data parallelism: an overflow skips the built-in optimizers, but a hand-written update like `w = minus(w, mult(lr, w_grad))` still runs, on the previous step's gradient. I reproduced the error to three digits in a simulation, changed the check to use `sgd`, and wrote the gap into the known limits. Second run: all six checks pass.

**Also in this release:**
• The CPU `gelu` backward no longer calls `math.erf` once per element: a pure-NumPy normal CDF, accurate to 1e-15, took the CDF pass from 3.96 to 1.10 ms for 32K elements (one core; not yet measured on the GPU machine)
• Absolute program paths work (the cache directory used to become the program file), and a `..` path can no longer write outside the cache
• The ordinary kernel build is atomic: a failed `nvcc` keeps the previous kernel and leaves the failing source as `kernel.failed.cu`
• The micro-GPT generator writes to `build/` by default instead of over a committed test

**Current limits:** the f16 check covers 2 workers on 2 GPUs, toy model, NumPy backward. An overflow skips only built-in optimizers. An indexed `load()` needs one file per iteration, no wrap-around. Realistic sizes, more than 2 GPUs and NCCL are still ahead; keeping gradients on the GPU is the next release.

**Test suite:** 326/326 language tests + 435 Python unit tests.

Repo & full notes: https://github.com/davro/tensor-lang

Feedback from people working on compilers, distributed training, or CUDA is very welcome.

#TensorLang #CUDA #MachineLearning #DeepLearning #DistributedTraining #GPU #Python #OpenSource #BuildInPublic #Compilers #AIEngineering #HighPerformanceComputing #NVIDIA #MLInfrastructure
