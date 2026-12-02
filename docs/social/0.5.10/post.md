**TensorLang v0.5.10 is out: data-parallel training across GPUs, checked and measured.**

TensorLang is an open-source tensor language: you write the math, it compiles to CUDA kernels. This release adds data-parallel training:

```bash
python3 tensorlang.py --ddp --nproc 2 train.tl
```

One worker per GPU, each on its own shard of the data. After every backward pass the workers average their gradients and agree on whether anything overflowed, so they all take the same optimizer step.

**How it was verified:**
The same small network was trained on the whole batch and on shards. On two GTX 1080 Ti the workers ended with **bit-identical weights** and matched single-process training to ~5e-8.

**Also in this release:**
• Device buffer pool for the GPU backward — 20-step micro-GPT went from 2.03 s → 1.85 s
• Launcher that fairly shares CPU threads between workers
• Fixed a bug where the compiler created its CUDA context before `--gpu` could take effect

**Current limits:** Verified on a small network with plain SGD. Transformer-scale checks with Adam, and measuring the cost of gradient exchange, are next. The exchange currently goes through host memory — NCCL comes after gradients stay resident on the GPU in a future release.

**Test suite:** 319/319 language tests + 313 Python unit tests.

Repo & full notes: https://github.com/davro/tensor-lang

Feedback from people working on compilers, distributed training, or CUDA is very welcome.

#TensorLang #CUDA #MachineLearning #DeepLearning #DistributedTraining #GPU #Python #OpenSource #BuildInPublic #Compilers #AIEngineering #HighPerformanceComputing #NVIDIA #MLInfrastructure
