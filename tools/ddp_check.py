#!/usr/bin/env python3
"""Does data-parallel training give the same result as training on the whole batch?

    python3 tools/ddp_check.py                         # 2 ranks on 2 GPUs, both backward modes
    python3 tools/ddp_check.py --ranks 4 --same-gpu    # development: 4 ranks on one GPU
    python3 tools/ddp_check.py --backward gpu          # only with TENSORLANG_GPU_BACKWARD=1
    python3 tools/ddp_check.py --optimizer adam        # Adam instead of plain SGD (sgd, adam or both)
    python3 tools/ddp_check.py --model gpt             # the micro-GPT of make_micro_gpt_train.py, one sequence per rank
    python3 tools/ddp_check.py --model f16-overflow    # f16 with dynamic loss scaling, one rank overflows at one step
    python3 tools/ddp_check.py --keep                  # leave build/ddp_check and the cache outputs for inspection

It builds a small regression problem (a two-layer network with a GELU, mean-squared-error loss, plain SGD or Adam), writes the
whole batch and its shards to build/ddp_check/, and generates two programs that differ only in file paths and batch size:

    full.tl   one process, the whole batch
    w{N}.tl   N ranks, each loading its own shard with {rank} placeholders (and, deliberately, a different initial weight
              on every rank but the first, so the start-up broadcast of rank 0's parameters is part of what is checked)

It runs both and compares the final weights:

    ranks identical      every rank ends with bit-identical weights (they applied the same averaged gradients)
    ddp vs single        N ranks on shards match one process on the whole batch (float32 rounding only)
    vs float64 reference one process against a NumPy float64 run; informational, since the GELU variant may differ slightly
    weights moved        the training did change the weights, so the comparisons mean something

With equal shards and a mean loss, the average of the shard gradients is exactly the gradient of the whole batch, so any
real difference between the first two means gradients, parameters or the optimizer step went wrong on some rank.
Exit status 0 if every check passes. Run it from the repository root (it changes there itself).

--model f16-overflow checks the one part of the shared overflow flag that unit tests cannot reach: an f16 run with dynamic loss
scaling where a single rank overflows. Every rank loads its own batch at every step (load("x_{rank}_{step}.npy")); at one step
rank 1 gets a batch large enough that its scaled gradient exceeds the f16 range while every other rank's stays small. All ranks
must then skip that optimizer step and halve the loss scale together, and end with identical weights that match a float64
run which skips the same step. See the comment above F16_ROWS for what is checked and from where.
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

N_ROWS, D_IN, D_HID = 64, 8, 16
STEPS, LR = 5, 0.1
SEED = 1234
STEPS_ADAM, LR_ADAM = 5, 0.02     # Adam moves every weight by about lr per step, so a smaller rate than SGD
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8   # the compiler's defaults for adam(param, param_grad, lr)
OPTIMIZERS = ("sgd", "adam")
# norm-wise relative difference between N ranks on shards and one process on the whole batch.
# SGD: float32 rounding only (observed about 5e-8). Adam: not measured yet; it divides by sqrt(v), which amplifies
# rounding differences in elements whose gradient is close to zero, so start loose and tighten it from a real run.
TOL_DDP_VS_SINGLE_BY_OPTIMIZER = {"sgd": 1e-6, "adam": 1e-4}
TOL_DDP_VS_SINGLE = TOL_DDP_VS_SINGLE_BY_OPTIMIZER["sgd"]
TOL_VS_REFERENCE = 5e-3           # looser, and informational: the GPU GELU may be a slightly different approximation

_erf = np.vectorize(math.erf)


# ----------------------------------------------------------------------------------------------------------------
# The problem, and a float64 reference for it
# ----------------------------------------------------------------------------------------------------------------

def make_problem(seed=SEED, n=N_ROWS):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, D_IN)).astype(np.float32)
    true_w = rng.standard_normal((D_IN, 1)) * 0.5
    y = (np.tanh(x @ true_w) + 0.05 * rng.standard_normal((n, 1))).astype(np.float32)
    w1 = (rng.standard_normal((D_IN, D_HID)) * 0.4).astype(np.float32)
    w2 = (rng.standard_normal((D_HID, 1)) * 0.4).astype(np.float32)
    return x, y, w1, w2


def gelu(z):
    return 0.5 * z * (1.0 + _erf(z / math.sqrt(2.0)))


def gelu_grad(z):
    return 0.5 * (1.0 + _erf(z / math.sqrt(2.0))) + z * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def loss_and_gradients(x, y, w1, w2):
    """Mean squared error of gelu(x @ w1) @ w2, and its gradients with respect to w1 and w2."""
    pre = x @ w1
    act = gelu(pre)
    diff = act @ w2 - y
    d_pred = 2.0 * diff / diff.size
    g_w2 = act.T @ d_pred
    g_w1 = x.T @ ((d_pred @ w2.T) * gelu_grad(pre))
    return float((diff ** 2).mean()), g_w1, g_w2


def reference_train(x, y, w1, w2, steps=STEPS, lr=LR, optimizer="sgd"):
    """SGD or Adam in float64 on the whole batch (Adam: bias correction on the host, eps added after the square root)."""
    x, y, w1, w2 = (np.asarray(a, dtype=np.float64) for a in (x, y, w1, w2))
    params = [w1, w2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        _, g1, g2 = loss_and_gradients(x, y, params[0], params[1])
        for i, g in enumerate((g1, g2)):
            if optimizer == "sgd":
                params[i] = params[i] - lr * g
            else:
                m[i] = BETA1 * m[i] + (1.0 - BETA1) * g
                v[i] = BETA2 * v[i] + (1.0 - BETA2) * g * g
                m_hat = m[i] / (1.0 - BETA1 ** t)
                v_hat = v[i] / (1.0 - BETA2 ** t)
                params[i] = params[i] - lr * m_hat / (np.sqrt(v_hat) + EPS)
    return params[0], params[1]


# ----------------------------------------------------------------------------------------------------------------
# Files and programs
# ----------------------------------------------------------------------------------------------------------------

def program_text(directory, rows, steps=STEPS, lr=LR, optimizer="sgd"):
    """A TensorLang program training the network on `rows` rows loaded from `directory` ({rank} placeholders)."""
    return f'''let x: Tensor[f32, ({rows}, {D_IN})] = load("{directory}/x_{{rank}}.npy")
let y_true: Tensor[f32, ({rows}, 1)] = load("{directory}/y_{{rank}}.npy")
let w1: Tensor[f32, ({D_IN}, {D_HID})] = load("{directory}/w1_{{rank}}.npy") with grad
let w2: Tensor[f32, ({D_HID}, 1)] = load("{directory}/w2_{{rank}}.npy") with grad

for step in range({steps}) {{
    let h = gelu(matmul(x, w1))
    let pred = matmul(h, w2)
    let loss = mse_loss(pred, y_true)
    backward(loss)
    {optimizer}(w1, w1_grad, {lr})
    {optimizer}(w2, w2_grad, {lr})
}}

save(w1, "w1_final.npy")
save(w2, "w2_final.npy")
'''


def write_problem(root, ranks, steps=STEPS, lr=LR, optimizer="sgd"):
    """Write data and programs under root/build/ddp_check. Returns (full program path, ddp program path), relative to root."""
    if N_ROWS % ranks:
        raise ValueError(f"{N_ROWS} rows do not split evenly over {ranks} ranks")
    x, y, w1, w2 = make_problem()
    base = Path(root) / "build" / "ddp_check"
    if base.exists():
        shutil.rmtree(base)
    full, sharded = base / "full", base / f"w{ranks}"
    full.mkdir(parents=True)
    sharded.mkdir(parents=True)

    for name, arr in (("x", x), ("y", y), ("w1", w1), ("w2", w2)):
        np.save(full / f"{name}_0.npy", arr)
    rows = N_ROWS // ranks
    rng = np.random.default_rng(SEED + 1)
    for r in range(ranks):
        np.save(sharded / f"x_{r}.npy", x[r * rows:(r + 1) * rows])
        np.save(sharded / f"y_{r}.npy", y[r * rows:(r + 1) * rows])
        # every rank but 0 starts from different weights on purpose: the broadcast must make them rank 0's
        np.save(sharded / f"w1_{r}.npy", w1 if r == 0 else w1 + (0.1 * rng.standard_normal(w1.shape)).astype(np.float32))
        np.save(sharded / f"w2_{r}.npy", w2 if r == 0 else w2 + (0.1 * rng.standard_normal(w2.shape)).astype(np.float32))

    rel = Path("build") / "ddp_check"
    full_tl, ddp_tl = base / "full.tl", base / f"w{ranks}.tl"
    full_tl.write_text(program_text(str(rel / "full"), N_ROWS, steps, lr, optimizer))
    ddp_tl.write_text(program_text(str(rel / f"w{ranks}"), rows, steps, lr, optimizer))
    return rel / "full.tl", rel / f"w{ranks}.tl"


# ----------------------------------------------------------------------------------------------------------------
# Running and comparing
# ----------------------------------------------------------------------------------------------------------------

def rel_diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def load_final(directory):
    return np.load(Path(directory) / "w1_final.npy"), np.load(Path(directory) / "w2_final.npy")


def run_program(root, args, env, run=subprocess.run):
    return run([sys.executable, "tensorlang.py", *args], cwd=root, env=env, capture_output=True, text=True)


def check(root, ranks, same_gpu, backward, run=subprocess.run, base_env=None, optimizer="sgd", tol=None):
    """Run one mode (backward in 'numpy' or 'gpu', optimizer 'sgd' or 'adam') and return a list of
    (label, passed, detail, informational). `tol` overrides the ddp-vs-single tolerance for this optimizer."""
    root = Path(root)
    steps, lr = (STEPS_ADAM, LR_ADAM) if optimizer == "adam" else (STEPS, LR)
    tolerance = tol if tol is not None else (TOL_DDP_VS_SINGLE if optimizer == "sgd"
                                             else TOL_DDP_VS_SINGLE_BY_OPTIMIZER[optimizer])
    full_tl, ddp_tl = write_problem(root, ranks, steps, lr, optimizer)
    env = dict(os.environ if base_env is None else base_env)
    env.pop("TENSORLANG_GPU_BACKWARD", None)
    if backward == "gpu":
        env["TENSORLANG_GPU_BACKWARD"] = "1"
    cache = root / "cache" / "build" / "ddp_check"
    shutil.rmtree(cache, ignore_errors=True)

    results = []
    single = run_program(root, [str(full_tl)], env, run)
    if single.returncode != 0:
        return [("single-process run", False, f"exit code {single.returncode}\n{(single.stdout + single.stderr)[-1500:]}", False)]
    flags = ["--ddp", "--nproc", str(ranks)] + (["--ddp-same-gpu"] if same_gpu else [])
    multi = run_program(root, [*flags, str(ddp_tl)], env, run)
    if multi.returncode != 0:
        return [("data-parallel run", False, f"exit code {multi.returncode}\n{(multi.stdout + multi.stderr)[-1500:]}", False)]

    try:
        want = load_final(cache / "full.tl")
        per_rank = [load_final(cache / f"w{ranks}.tl" / f"ws{ranks}" / f"rank{r}") for r in range(ranks)]
    except FileNotFoundError as exc:
        return [("outputs", False, f"a run exited normally but did not write {exc.filename}; did it reach the "
                                   "save() statements, and did a rank write somewhere else?", False)]

    drift = [r for r in range(1, ranks)
             if any(per_rank[r][i].tobytes() != per_rank[0][i].tobytes() for i in (0, 1))]
    results.append(("ranks identical", not drift,
                    "all ranks ended with identical weights" if not drift else
                    f"rank(s) {drift} differ from rank 0 (max |dw1| "
                    f"{max(float(np.abs(per_rank[r][0] - per_rank[0][0]).max()) for r in drift):.3g})", False))

    worst = max(max(rel_diff(per_rank[r][i], want[i]) for i in (0, 1)) for r in range(ranks))
    results.append(("ddp vs single", worst <= tolerance,
                    f"worst relative difference {worst:.2e} (tolerance {tolerance:.0e})", False))

    x, y, w1, w2 = make_problem()
    ref = reference_train(x, y, w1, w2, steps, lr, optimizer)
    far = max(rel_diff(want[0], ref[0]), rel_diff(want[1], ref[1]))
    results.append(("vs float64 reference", far <= TOL_VS_REFERENCE,
                    f"single-process vs NumPy float64: {far:.2e} (tolerance {TOL_VS_REFERENCE:.0e}); "
                    "a larger value can just mean a different GELU approximation", True))

    moved = min(rel_diff(want[0], w1), rel_diff(want[1], w2))
    results.append(("weights moved", moved > 1e-3, f"smallest relative change from the start: {moved:.2e}", False))
    return results


# ----------------------------------------------------------------------------------------------------------------
# A transformer: the micro-GPT of tools/make_micro_gpt_train.py, one sequence per rank
# ----------------------------------------------------------------------------------------------------------------
#
# That model has no batch dimension (attention is over one sequence), so there is no "whole batch" program to run on one
# process. Instead every rank trains on its own sequence and the reference is float64 NumPy using that file's hand-written
# backward (checked against finite differences by make_micro_gpt_train.py): each step, the mean of the per-sequence
# gradients, then Adam. With equal-length sequences and a mean loss that mean is what data parallelism must produce.
#
# Two programs are run, both with the same code on every rank:
#   gpt_grad   one step, no optimizer: every rank's <param>_grad.npy is the exchanged gradient. This is the clean test of the
#              exchange (embedding rows touched differently by each rank, layer_norm, softmax, gelu), with no Adam in the way.
#   gpt_train  several Adam steps: ranks must end bit-identical, and the last-step loss of each rank must match the reference.

GPT_CONFIG = dict(layers=2, dim=8, seq=6, vocab=12, ff_mult=2, lr=0.02, seed=3, init_std=0.4)
GPT_STEPS = 5
TOL_GPT_GRADIENTS = 1e-4      # norm-wise, per parameter; float32 against float64. Not measured on the GPU yet: tighten from a run.
TOL_GPT_LOSS = 1e-4           # relative, last-step loss of each rank against the reference. Same remark.
GPT_ZERO_GRADIENT = 1e-6      # a parameter whose reference gradient norm is below this fraction of the largest is not compared
                              # (the key bias bk: its gradient is zero in theory, so a norm-wise ratio would judge float noise)


def micro_gpt():
    """The generator module, imported on first use (it lives next to this file)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import make_micro_gpt_train
    return make_micro_gpt_train


def gpt_config(steps=GPT_STEPS):
    return argparse.Namespace(steps=steps, **GPT_CONFIG)


def gpt_sequences(cfg, ranks):
    """One (tokens, targets) pair per rank, all float32 and all the same length; rank 0 gets the generator's own sequence."""
    out = []
    for r in range(ranks):
        seq = np.random.default_rng(cfg.seed + 1000 + r).integers(0, cfg.vocab, cfg.seq + 1)
        out.append((seq[:-1].astype(np.float32), seq[1:].astype(np.float32)))
    return out


def gpt_reference(mg, cfg, params, seqs, steps):
    """float64: each step the gradient is the mean of the per-sequence gradients, then Adam (bias correction, eps 1e-8) as in
    make_micro_gpt_train.train. Returns (mean gradients of the first step, per-step list of per-rank losses, final parameters)."""
    P = {k: v.astype(np.float64).copy() for k, v in params.items()}
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    scale = 1.0 / math.sqrt(cfg.dim)
    first, losses = None, []
    for t in range(1, steps + 1):
        outs = [mg.fwd_bwd(P, tok, tgt, cfg.layers, scale) for tok, tgt in seqs]
        losses.append([o[0] for o in outs])
        G = {k: sum(o[1][k] for o in outs) / len(outs) for k in P}
        if first is None:
            first = {k: g.copy() for k, g in G.items()}
        for k in P:
            M[k] = 0.9 * M[k] + 0.1 * G[k]
            V[k] = 0.999 * V[k] + 0.001 * G[k] * G[k]
            P[k] = P[k] - cfg.lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
    return first, losses, P


def gpt_shard_program(text, wdir, params, optimizer, saves=True):
    """Turn the generator's program into one that every rank can run: its own weights file, tokens and targets per rank
    ({rank} placeholders), the last-step loss saved inside the loop and, after an Adam run, the final parameters.
    saves=False leaves out those save() statements (a benchmark should not time disk writes)."""
    text, n = re.subn(r'load\("%s/([A-Za-z0-9_]+)\.npy"\) with grad' % re.escape(wdir),
                      r'load("%s/\g<1>_{rank}.npy") with grad' % wdir, text)
    if n != len(params):
        raise ValueError(f"expected {len(params)} parameter loads in the generated program, found {n}")
    for name in ("idx", "targets"):
        text, n = re.subn(r"^let %s: Tensor\[f32, \((\d+),\)\] = \[.*\]$" % name,
                          lambda m, name=name: f'let {name}: Tensor[f32, ({m.group(1)},)] = load("{wdir}/{name}_{{rank}}.npy")',
                          text, flags=re.M)
        if n != 1:
            raise ValueError(f"expected one `let {name}` line in the generated program, found {n}")
    if optimizer and saves:
        if text.count("    backward(loss)\n") != 1:
            raise ValueError("expected one backward(loss) in the generated program")
        text = text.replace("    backward(loss)\n", '    backward(loss)\n    save(loss, "loss_final.npy")\n', 1)
        text += "".join(f'save({k}, "{k}_final.npy")\n' for k in params)
    return text


def write_gpt_problem(root, ranks, steps=GPT_STEPS):
    """Write data and the two programs under root/build/ddp_check. Returns (programs by name, config, parameters, sequences)."""
    mg = micro_gpt()
    cfg = gpt_config(steps)
    params = mg.make_params(cfg)
    seqs = gpt_sequences(cfg, ranks)
    base = Path(root) / "build" / "ddp_check"
    if base.exists():
        shutil.rmtree(base)
    data = base / "gpt"
    data.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed + 1)
    for r in range(ranks):
        for k, v in params.items():
            # every rank but 0 starts from different weights on purpose: the start-up broadcast must make them rank 0's
            w = v if r == 0 else v + (0.05 * rng.standard_normal(v.shape)).astype(np.float32)
            np.save(data / f"{k}_{r}.npy", w)
        np.save(data / f"idx_{r}.npy", seqs[r][0])
        np.save(data / f"targets_{r}.npy", seqs[r][1])
    T = cfg.seq
    np.save(data / "mask.npy", np.where(np.arange(T)[:, None] >= np.arange(T)[None, :], 0.0, -1e9).astype(np.float32))

    rel = Path("build") / "ddp_check"
    wdir = (rel / "gpt").as_posix()
    programs = {}
    for name, n_steps, optimizer in (("gpt_grad", 1, False), ("gpt_train", steps, True)):
        text = mg.build(params, seqs[0][0], seqs[0][1], gpt_config(n_steps), wdir, None, optimizer)
        (base / f"{name}.tl").write_text(gpt_shard_program(text, wdir, params, optimizer))
        programs[name] = rel / f"{name}.tl"
    return programs, cfg, params, seqs


def describe_missing(path, limit=40):
    """What is actually on disk where a run should have written `path`: the nearest directory that exists, and a few names
    from it (and, for a rank directory, from the program's cache directory above it)."""
    path = Path(path)
    here = path.parent
    while not here.exists() and here != here.parent:
        here = here.parent
    names = sorted(p.name for p in here.iterdir())
    shown = ", ".join(names[:limit]) + (f", ... ({len(names)} entries)" if len(names) > limit else "") if names else "(empty)"
    note = "" if here == path.parent else f" (the expected directory {path.parent} does not exist; this is the nearest that does)"
    return f"{here}{note} holds: {shown}"


def check_gpt(root, ranks, same_gpu, backward, run=subprocess.run, base_env=None, steps=GPT_STEPS, tol=None):
    """The micro-GPT check for one backward mode; returns a list of (label, passed, detail, informational)."""
    root = Path(root)
    tol_grad = tol if tol is not None else TOL_GPT_GRADIENTS
    programs, cfg, params, seqs = write_gpt_problem(root, ranks, steps)
    mg = micro_gpt()
    env = dict(os.environ if base_env is None else base_env)
    env.pop("TENSORLANG_GPU_BACKWARD", None)
    if backward == "gpu":
        env["TENSORLANG_GPU_BACKWARD"] = "1"
    cache = root / "cache" / "build" / "ddp_check"
    shutil.rmtree(cache, ignore_errors=True)

    flags = ["--ddp", "--nproc", str(ranks)] + (["--ddp-same-gpu"] if same_gpu else [])
    for name, program in programs.items():
        # <param>_grad.npy is only written when layers are cached (compare_micro_gpt.py says the same): the gradient program
        # needs --cache-layers; the Adam program saves what it needs with save() and does not
        extra = ["--cache-layers"] if name == "gpt_grad" else []
        done = run_program(root, [*flags, *extra, str(program)], env, run)
        if done.returncode != 0:
            return [(f"{name} run", False, f"exit code {done.returncode}\n{(done.stdout + done.stderr)[-1500:]}", False)]

    def rank_dirs(name):
        return [cache / f"{name}.tl" / f"ws{ranks}" / f"rank{r}" for r in range(ranks)]

    try:
        grads = [{k: np.load(d / f"{k}_grad.npy") for k in params} for d in rank_dirs("gpt_grad")]
        finals = [{k: np.load(d / f"{k}_final.npy") for k in params} for d in rank_dirs("gpt_train")]
        losses = [float(np.load(d / "loss_final.npy").reshape(-1)[0]) for d in rank_dirs("gpt_train")]
    except FileNotFoundError as exc:
        return [("outputs", False, f"a run exited normally but did not write {exc.filename}\n    "
                                   f"{describe_missing(exc.filename)}\n    "
                                   "the gradient program needs --cache-layers to leave <param>_grad.npy, and the Adam program "
                                   "must reach its save() statements (the loss is saved inside the loop). "
                                   "Run with --keep to inspect the tree.", False)]

    first, ref_losses, ref_final = gpt_reference(mg, cfg, params, seqs, steps)
    biggest = max(float(np.linalg.norm(g)) for g in first.values())
    compared = [k for k in params if float(np.linalg.norm(first[k])) >= GPT_ZERO_GRADIENT * biggest]
    skipped = [k for k in params if k not in compared]
    skip_note = f"; not compared (gradient zero in theory): {', '.join(skipped)}" if skipped else ""

    def identical(per_rank):
        return [r for r in range(1, ranks) if any(per_rank[r][k].tobytes() != per_rank[0][k].tobytes() for k in params)]

    results = []
    drift = identical(grads)
    results.append(("gradients identical", not drift,
                    f"all {len(params)} gradients are bit-identical on every rank" if not drift else
                    f"rank(s) {drift} hold different gradients from rank 0 (are the files the exchanged gradients?)", False))
    worst, worst_k = max((rel_diff(grads[r][k], first[k]), k) for r in range(ranks) for k in compared)
    results.append(("gradients vs float64", worst <= tol_grad,
                    f"worst relative difference {worst:.2e} in {worst_k} (tolerance {tol_grad:.0e}), "
                    f"{len(compared)} of {len(params)} parameters{skip_note}", False))

    drift = identical(finals)
    results.append(("ranks identical", not drift,
                    f"all ranks ended {steps} Adam steps with identical parameters" if not drift else
                    f"rank(s) {drift} differ from rank 0 after {steps} Adam steps", False))
    last = ref_losses[-1]
    gap = max(abs(losses[r] - last[r]) / max(abs(last[r]), 1e-30) for r in range(ranks))
    results.append(("loss vs float64", gap <= TOL_GPT_LOSS,
                    f"last-step loss of each rank, worst relative difference {gap:.2e} (tolerance {TOL_GPT_LOSS:.0e})", False))
    far = max(rel_diff(finals[0][k], ref_final[k]) for k in compared)
    results.append(("params vs float64", far <= TOL_VS_REFERENCE,
                    f"final parameters of rank 0, worst relative difference {far:.2e} (tolerance {TOL_VS_REFERENCE:.0e}); "
                    "informational, because Adam amplifies float32 noise in near-zero gradients", True))
    moved = rel_diff(finals[0]["w_out"], params["w_out"])
    results.append(("weights moved", moved > 1e-3, f"w_out changed by {moved:.2e} (relative) from the start", False))
    return results


# ----------------------------------------------------------------------------------------------------------------
# f16 with dynamic loss scaling, and an overflow on one rank only
# ----------------------------------------------------------------------------------------------------------------
#
# The exchange of the overflow flag is unit-tested (tests/python/test_dist*.py, test_ddp_training.py), but only a real run
# shows that the executor then does the same thing on every rank. One rank must be able to overflow while the others do not:
#
#   data      linear regression in f16 with the built-in sgd, w (2, 1), four rows per rank per step, loaded as
#             x_{rank}_{step}.npy, with the loss
#             scale starting at 64 (# loss_scale: dynamic 64 1000). Ordinary batches have x in [0.5, 2]: their scaled gradient
#             is about 60, far from the f16 limit of 65504. At step F16_BAD_STEP rank F16_BAD_RANK gets x in [30, 45] and
#             y = 0: its scaled gradient is over twice the limit and becomes inf. Every other rank, at every step, stays small.
#   expected  every rank sees the overflow, although all but one did not cause it: at iteration F16_BAD_STEP + 1 the scale goes
#             64 -> 32 on every rank (and nowhere else), the optimizer step is skipped by all, and the weights end identical
#             on every rank and equal (to f16 rounding) to a float64 run of the same steps without the skipped one.
#   evidence  the debug lines of each rank: rank 0 prints to the terminal, the others to cache/ddp_logs/rank{r}.log. Without
#             the shared flag, rank 0 would apply a gradient averaged with an inf, and its weights would be NaN.
#
# Only the NumPy backward is run: the GPU backward covers matmul and gelu and its f16 behaviour is not part of this check.

F16_ROWS, F16_DIM, F16_STEPS = 4, 2, 6
F16_SCALE, F16_PATIENCE = 64.0, 1000          # initial loss scale; steps before it may grow (never reached in 6 steps)
F16_LR = 0.01
F16_BAD_RANK, F16_BAD_STEP = 1, 2
F16_SEED = 11
TOL_F16 = 5e-3                                # norm-wise, f16 weights against float64; the f16 rounding itself is about 5e-4
F16_DIR = "ddp_check_f16"

_NUM = r"([0-9][0-9.]*(?:[eE][+-]?[0-9]+)?)"
OVERFLOW_LINE = re.compile(r"for loop iter (\d+): overflow detected[^\n]*?scale " + _NUM + r" -> " + _NUM)
SCALE_LINE = re.compile(r"for loop iter (\d+): loss=\S+ \(scale=" + _NUM + r"\)")


def f16_batches(ranks, steps=F16_STEPS, seed=F16_SEED):
    """{(rank, step): (x, y)} as float16 arrays; the batch of (F16_BAD_RANK, F16_BAD_STEP) is the one that overflows."""
    if ranks <= F16_BAD_RANK:
        raise ValueError(f"the f16 overflow scenario needs more than {F16_BAD_RANK} rank(s): rank {F16_BAD_RANK} overflows")
    rng = np.random.default_rng(seed)
    out = {}
    for step in range(steps):
        for rank in range(ranks):
            bad = rank == F16_BAD_RANK and step == F16_BAD_STEP
            x = rng.uniform(30, 45, (F16_ROWS, F16_DIM)) if bad else rng.uniform(0.5, 2, (F16_ROWS, F16_DIM))
            y = np.zeros((F16_ROWS, 1)) if bad else rng.uniform(0.5, 3, (F16_ROWS, 1))
            out[(rank, step)] = (x.astype(np.float16), y.astype(np.float16))
    return out


def f16_initial_weights(ranks):
    """Rank 0 starts from [[0.5], [0.5]]; every other rank from different weights, so the start-up broadcast is part of the run."""
    rng = np.random.default_rng(F16_SEED + 1)
    w0 = np.full((F16_DIM, 1), 0.5, dtype=np.float16)
    return [w0] + [(w0.astype(np.float32) + 0.1 * rng.standard_normal(w0.shape)).astype(np.float16) for _ in range(1, ranks)]


def f16_program_text(directory, steps=F16_STEPS):
    """The update is the built-in `sgd`, on purpose: an overflow step skips built-in optimizers, but not a hand-written
    update such as `w = minus(w, mult(lr, w_grad))`, which runs on the gradient of the previous iteration (the first
    version of this check used one and failed by 1.6e-2, exactly one stale step; see RELEASES.md, v0.5.11)."""
    return f"""# loss_scale: dynamic {F16_SCALE:g} {F16_PATIENCE}
let w: Tensor[f16, ({F16_DIM}, 1)] = load("{directory}/w_{{rank}}.npy") with grad

for step in range({steps}) {{
    let x: Tensor[f16, ({F16_ROWS}, {F16_DIM})] = load("{directory}/x_{{rank}}_{{step}}.npy")
    let y_true: Tensor[f16, ({F16_ROWS}, 1)] = load("{directory}/y_{{rank}}_{{step}}.npy")
    let y_pred = matmul(x, w)
    let loss = mse_loss(y_pred, y_true)
    backward(loss)
    sgd(w, w_grad, {F16_LR})
}}

save(w, "w_final.npy")
"""


def write_f16_problem(root, ranks, steps=F16_STEPS):
    """Write data and program under root/build/ddp_check_f16; return the program path relative to root."""
    base = Path(root) / "build" / F16_DIR
    if base.exists():
        shutil.rmtree(base)
    data = base / f"w{ranks}"
    data.mkdir(parents=True)
    for (rank, step), (x, y) in f16_batches(ranks, steps).items():
        np.save(data / f"x_{rank}_{step}.npy", x)
        np.save(data / f"y_{rank}_{step}.npy", y)
    for rank, w in enumerate(f16_initial_weights(ranks)):
        np.save(data / f"w_{rank}.npy", w)
    rel = Path("build") / F16_DIR
    (base / f"w{ranks}.tl").write_text(f16_program_text(str(rel / f"w{ranks}"), steps))
    return rel / f"w{ranks}.tl"


def f16_expected(ranks, steps=F16_STEPS, skip_bad=True):
    """Final weights in float64 for rank 0's starting weights: each step moves by the mean over ranks of the shard gradients
    (2/n) x^T (x w - y) times F16_LR; with skip_bad the step F16_BAD_STEP is not taken (all ranks skip it)."""
    batches = f16_batches(ranks, steps)
    w = f16_initial_weights(ranks)[0].astype(np.float64)
    lr = F16_LR
    for step in range(steps):
        if skip_bad and step == F16_BAD_STEP:
            continue
        grads = []
        for rank in range(ranks):
            x, y = (a.astype(np.float64) for a in batches[(rank, step)])
            grads.append((2.0 / F16_ROWS) * x.T @ (x @ w - y))
        w = w - lr * np.mean(grads, axis=0)
    return w


def parse_overflow_log(text):
    """From one rank's debug output: ([(iteration, old scale, new scale), ...] overflow events, {iteration: scale used})."""
    events = [(int(i), float(a), float(b)) for i, a, b in OVERFLOW_LINE.findall(text)]
    scales = {int(i): float(sc) for i, sc in SCALE_LINE.findall(text)}
    return events, scales


def check_f16_overflow(root, ranks, same_gpu, run=subprocess.run, base_env=None):
    """Run the f16 scenario; return a list of (label, passed, detail, informational), like check()."""
    root = Path(root)
    prog = write_f16_problem(root, ranks)
    env = dict(os.environ if base_env is None else base_env)
    env.pop("TENSORLANG_GPU_BACKWARD", None)
    cache = root / "cache" / "build" / F16_DIR
    shutil.rmtree(cache, ignore_errors=True)
    shutil.rmtree(root / "cache" / "ddp_logs", ignore_errors=True)

    flags = ["--ddp", "--nproc", str(ranks)] + (["--ddp-same-gpu"] if same_gpu else []) + ["--debug"]
    multi = run_program(root, [*flags, str(prog)], env, run)
    if multi.returncode != 0:
        return [("data-parallel run", False, f"exit code {multi.returncode}\n{(multi.stdout + multi.stderr)[-1500:]}", False)]

    out_dir = cache / f"w{ranks}.tl" / f"ws{ranks}"
    try:
        finals = [np.load(out_dir / f"rank{r}" / "w_final.npy") for r in range(ranks)]
    except FileNotFoundError as exc:
        return [("outputs", False, f"the run exited normally but did not write {exc.filename}; did it reach save()?", False)]

    texts = {0: multi.stdout + multi.stderr}
    for r in range(1, ranks):
        log = root / "cache" / "ddp_logs" / f"rank{r}.log"
        texts[r] = log.read_text(errors="replace") if log.exists() else ""

    results = []
    drift = [r for r in range(1, ranks) if finals[r].tobytes() != finals[0].tobytes()]
    results.append(("ranks identical", not drift,
                    "all ranks ended with identical weights" if not drift else
                    f"rank(s) {drift} differ from rank 0: " + "; ".join(f"rank {r} {finals[r].ravel().tolist()}" for r in [0] + drift), False))

    want_event = [(F16_BAD_STEP + 1, F16_SCALE, F16_SCALE / 2)]
    parsed = {r: parse_overflow_log(texts[r]) for r in range(ranks)}
    wrong = {r: parsed[r][0] for r in range(ranks) if parsed[r][0] != want_event}
    detail = (f"every rank reported one overflow, at iteration {want_event[0][0]}, scale {want_event[0][1]:g} -> {want_event[0][2]:g}"
              f" (rank {F16_BAD_RANK} caused it; the others did not)" if not wrong else
              f"expected exactly {want_event} on every rank; got " + "; ".join(f"rank {r}: {ev}" for r, ev in wrong.items())
              + ("" if all(texts[r] for r in wrong) else " (a rank's debug output was empty: is --debug passed through, "
                                                       "and does cache/ddp_logs/rank<r>.log exist?)"))
    results.append(("overflow seen by all", not wrong, detail, False))

    want_scales = {i + 1: (F16_SCALE if i <= F16_BAD_STEP else F16_SCALE / 2) for i in range(F16_STEPS)}
    bad_scale = {r: parsed[r][1] for r in range(ranks) if parsed[r][1] != want_scales}
    results.append(("scale agreed", not bad_scale,
                    f"every rank ran iterations 1-{F16_STEPS} at scales {[want_scales[i] for i in sorted(want_scales)]}" if not bad_scale else
                    f"expected {want_scales}; got " + "; ".join(f"rank {r}: {sc}" for r, sc in bad_scale.items()), False))

    skip, noskip = f16_expected(ranks, skip_bad=True), f16_expected(ranks, skip_bad=False)
    worst = max(rel_diff(finals[r], skip) for r in range(ranks))
    results.append(("skipped step skipped", worst <= TOL_F16,
                    f"worst relative difference from the float64 run that skips step {F16_BAD_STEP}: {worst:.2e} "
                    f"(tolerance {TOL_F16:.0e}); without the skip the weights would be {noskip.ravel().tolist()}", False))

    gap = rel_diff(skip, noskip)
    results.append(("scenario discriminates", gap > 10 * TOL_F16,
                    f"skipping the step or not changes the weights by {gap:.2e}, {gap / TOL_F16:.0f}x the tolerance", False))

    w0 = f16_initial_weights(ranks)[0]
    moved = min(rel_diff(finals[r], w0) for r in range(ranks))
    finite = all(np.isfinite(f).all() for f in finals)
    results.append(("weights finite and moved", finite and moved > 1e-3,
                    f"smallest relative change from the start: {moved:.2e}" + ("" if finite else "; a rank ended with NaN or inf"), False))
    return results


def main(argv=None, run=subprocess.run):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranks", type=int, default=2, help="number of data-parallel ranks (default 2; must divide %d)" % N_ROWS)
    ap.add_argument("--same-gpu", action="store_true", help="run every rank on one GPU (development)")
    ap.add_argument("--backward", choices=("both", "gpu", "numpy"), default="both",
                    help="which backward to check (default both: NumPy, then the GPU backward)")
    ap.add_argument("--model", choices=("mlp", "gpt", "f16-overflow"), default="mlp",
                    help="mlp: the two-layer GELU network (default). gpt: the micro-GPT of make_micro_gpt_train.py "
                         "(embedding, layer_norm, softmax, gelu, softmax_cross_entropy, Adam), one sequence per rank. "
                         "f16-overflow: f16 with dynamic loss scaling where one rank overflows at one step (NumPy backward only)")
    ap.add_argument("--optimizer", choices=("sgd", "adam", "both"), default="sgd",
                    help="which optimizer to check (default sgd; adam moves every weight by about lr per step)")
    ap.add_argument("--tol", type=float, default=None,
                    help="override the 'ddp vs single' tolerance of the mlp check (default 1e-6 for sgd, 1e-4 for adam), "
                         "or the gradient tolerance of the gpt check (default 1e-4)")
    ap.add_argument("--keep", action="store_true", help="keep build/ddp_check and its cache outputs")
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    root = Path(a.root)
    modes = ["numpy", "gpu"] if a.backward == "both" else [a.backward]
    optimizers = list(OPTIMIZERS) if a.optimizer == "both" else [a.optimizer]
    failed = False
    if a.model == "f16-overflow":
        if a.backward == "gpu":
            print("the f16-overflow check runs the NumPy backward only (the GPU backward covers matmul and gelu); "
                  "use --backward numpy or leave the default", file=sys.stderr)
            return 2
        if a.ranks <= F16_BAD_RANK:
            print(f"the f16-overflow check needs at least {F16_BAD_RANK + 1} ranks: rank {F16_BAD_RANK} is the one that overflows",
                  file=sys.stderr)
            return 2
        print(f"\n== {a.ranks} rank(s), NumPy backward, f16 with dynamic loss scaling, rank {F16_BAD_RANK} overflows at step "
              f"{F16_BAD_STEP} ==")
        for label, ok, detail, info in check_f16_overflow(root, a.ranks, a.same_gpu, run=run):
            status = "PASS" if ok else ("note" if info else "FAIL")
            print(f"  {status:<5}{label:<26}{detail}")
            failed = failed or (not ok and not info)
        modes, optimizers = [], []
    if a.model == "gpt":
        for mode in modes:
            print(f"\n== {a.ranks} rank(s), {mode} backward, micro-GPT with Adam ==")
            for label, ok, detail, info in check_gpt(root, a.ranks, a.same_gpu, mode, run=run, tol=a.tol):
                status = "PASS" if ok else ("note" if info else "FAIL")
                print(f"  {status:<5}{label:<22}{detail}")
                failed = failed or (not ok and not info)
        optimizers = []
    for optimizer in optimizers:
        for mode in modes:
            suffix = "" if optimizer == "sgd" else f", {optimizer}"
            print(f"\n== {a.ranks} rank(s), {mode} backward{suffix} ==")
            for label, ok, detail, info in check(root, a.ranks, a.same_gpu, mode, run=run,
                                                 optimizer=optimizer, tol=a.tol):
                status = "PASS" if ok else ("note" if info else "FAIL")
                print(f"  {status:<5}{label:<22}{detail}")
                failed = failed or (not ok and not info)
    if not a.keep:
        for d in ("ddp_check", F16_DIR):
            shutil.rmtree(root / "build" / d, ignore_errors=True)
            shutil.rmtree(root / "cache" / "build" / d, ignore_errors=True)
    print("\n" + ("FAILED" if failed else "all checks passed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
