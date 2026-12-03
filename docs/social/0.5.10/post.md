**TensorLang v0.5.10 is out: data-parallel training across GPUs, checked and measured.**

TensorLang is an open-source tensor language: you write the math, it compiles to CUDA kernels. This release adds data-parallel training:

```bash
python3 tensorlang.py --ddp --nproc 2 train.tl
```

One worker per GPU, each on its own shard of the data. After every backward pass the workers average their gradients and agree on whether anything overflowed, so they all take the same optimizer step.

**How it was verified:**
A small network (SGD and Adam) and a 2-layer micro-GPT with Adam (embedding, layer norm, softmax, GELU) were trained on shards and compared with single-process training and a float64 reference. On two GTX 1080 Ti the workers ended with **bit-identical weights**, and the results matched to ~5e-8 (network) and ~1e-6 (GPT gradients).

**How fast, with the gradient exchange included:**
Two GPUs do **1.69x**, **1.34x** and **0.99x** the work of one at 0.47, 3.47 and 13.75 MB of gradients (micro-GPT, Adam). At the largest size it is no faster than one GPU: both cards copy through host memory, so keeping gradients on the device is the next step.

**Also in this release:**
• The gradient exchange sends parameter gradients only: 8.15 MB → 3.47 MB per step on the micro-GPT
• Gradients of intermediate tensors are no longer uploaded to the GPU every step (any run): 85.6 → 76.5 MB per step at the largest size
• Device buffer pool for the GPU backward — 20-step micro-GPT went from 2.03 s → 1.85 s
• Launcher that fairly shares CPU threads between workers
• Fixed a bug where the compiler created its CUDA context before `--gpu` could take effect

**Current limits:** Checked on small models; realistic sizes, f16 with an overflow on one worker, and more than 2 GPUs are not covered yet. Gradients go through host memory over TCP on one machine — NCCL comes after gradients stay resident on the GPU in a future release.

**Test suite:** 319/319 language tests + 313 Python unit tests.

Repo & full notes: https://github.com/davro/tensor-lang

Feedback from people working on compilers, distributed training, or CUDA is very welcome.

#TensorLang #CUDA #MachineLearning #DeepLearning #DistributedTraining #GPU #Python #OpenSource #BuildInPublic #Compilers #AIEngineering #HighPerformanceComputing #NVIDIA #MLInfrastructure