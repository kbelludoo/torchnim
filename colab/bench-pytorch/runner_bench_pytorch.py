#!/usr/bin/env python3
"""Benchmark honesto torchnim x PyTorch, CPU float32, mesma maquina.

Pensado para rodar como script unico de kernel Kaggle (lote do pai) ou
localmente dentro do repo. Python aqui e so runner/benchmark de
comparacao; o lado torchnim e Nim puro (bench_torchnim.nim).

Protocolo (identico dos dois lados, ver bench_torchnim.nim):
  matmul 512/1024 f32: forward sem grad, forward+backward de sum();
  forward com grad sem backward so em 512 (ponte com o bench existente);
  elementwise 8M (y=a*b+a) sem grad; MLP step 256x784->128->10
  (ReLU+MSE+Adam, zero_grad dentro do tempo).
  Entradas deterministicas (mesma formula), warmup 3, melhor de N reps
  (mediana tambem), checksum fora da regiao cronometrada.
  BENCH_ROUNDS rodadas (padrao 2) alternando a ordem nim/torch para
  diluir deriva termica/ruido; vale o melhor best_ms entre rodadas.
  Threads: mesmo teto dos dois lados (OMP_NUM_THREADS p/ torchnim,
  torch.set_num_threads p/ PyTorch); BENCH_THREADS sobrescreve.

Fonte do torchnim, nesta ordem:
  1. $TORCHNIM_SRC (dir com src/torchnim.nim)
  2. tarball base64 embutido (montar_runner.py gera o runner unico)
  3. repo local (este arquivo em colab/bench-pytorch/ do repo)
  4. /kaggle/input/**/torchnim-src.tar.gz
  5. git clone --depth 1 do repo publico (imprime o commit)
Bench Nim: arquivo ao lado, ou fonte embutida pelo montar_runner.py.
Nim: usa o do PATH/~/.nimble/bin; se faltar e BENCH_INSTALL_NIM!=0,
instala via choosenim 2.4.4 (precisa de internet, como nos runners
anteriores). PyTorch: usa o instalado (Kaggle ja traz); so tenta
pip install CPU se BENCH_PIP_TORCH=1.

Uso:
  python3 runner_bench_pytorch.py [--quick] [--nim-only|--torch-only]
                                  [--dry-run] [--rounds N]
Saida: linhas RESULT dos dois lados, tabela comparativa com GFLOPS
(GB/s no elementwise), razao de velocidade e SUMMARY_JSON; tambem
grava bench-pytorch-summary.json no workdir (e em /kaggle/working
se existir). Codigo de saida != 0 se um lado pedido falhar.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

# --- preenchidos por montar_runner.py na versao de arquivo unico ---
TORCHNIM_TARBALL_B64 = ""
BENCH_NIM_SRC = ""
# --------------------------------------------------------------------

REPO_URL = "https://github.com/kbelludoo/torchnim.git"
WORKDIR = Path(os.environ.get("BENCH_WORKDIR", "/tmp/bench-pytorch"))
RESULT_RE = re.compile(
    r"RESULT side=(\S+) workload=(\S+) size=(\d+) reps=(\d+) "
    r"best_ms=([\d.]+) median_ms=([\d.]+) rate=([\d.]+) unit=(\S+) "
    r"checksum=(-?[\d.eE+-]+)")

# workload -> (descricao, flops ou bytes p/ taxa, unidade)
def workload_meta():
    meta = {}
    for n in (512, 1024):
        fwd = 2.0 * n ** 3
        meta[f"matmul_fwd_{n}"] = (f"matmul {n}x{n} fwd sem grad", fwd, "GFLOPS")
        if n == 512:
            meta["matmul_fwdgrad_512"] = ("matmul 512x512 fwd com grad",
                                          fwd, "GFLOPS")
        meta[f"matmul_fwdbwd_{n}"] = (f"matmul {n}x{n} fwd+bwd", 3 * fwd, "GFLOPS")
    meta["elementwise_8m"] = ("elementwise 8M a*b+a", 8_000_000 * 4 * 5, "GB/s")
    meta["add_8m"] = ("add puro 8M", 8_000_000 * 4 * 3, "GB/s")
    meta["add_8m_skew"] = ("add puro 8M b deslocado", 8_000_000 * 4 * 3, "GB/s")
    meta["add_self_8m"] = ("add a+a 8M (2 fluxos)", 8_000_000 * 4 * 2, "GB/s")
    meta["add_scalar0_8m"] = ("add escalar 0 8M (unary)", 8_000_000 * 4 * 2, "GB/s")
    for _ab in ("default", "novec", "nt", "serial", "pf", "u8",
                "mult1", "mult4", "mult8"):
        meta[f"add_ab_{_ab}"] = (f"add A/B {_ab} 8M", 8_000_000 * 4 * 3, "GB/s")
    meta["relu_ab_serial"] = ("relu A/B serial 8M", 8_000_000 * 4 * 2, "GB/s")
    meta["alloc_empty_8m"] = ("alloc empty 8M (sem kernel)",
                              8_000_000 * 4, "GB/s")
    meta["add_ring8_8m"] = ("add 8M saida viva anel8",
                            8_000_000 * 4 * 3, "GB/s")
    meta["relu_ring8_8m"] = ("relu 8M saida viva anel8",
                             8_000_000 * 4 * 2, "GB/s")
    for _nm, _m in (("add_256k", 262144), ("add_512k", 524288),
                    ("add_1m", 1048576)):
        meta[_nm] = (f"add puro {_m}", _m * 4 * 3, "GB/s")
    meta["add_bias_8m"] = ("add bias broadcast 8M",
                           8_000_000 * 4 * 2, "GB/s")
    meta["add_skew2m_8m"] = ("add 8M b deslocado 2MiB",
                             8_000_000 * 4 * 3, "GB/s")
    meta["add_skewab_8m"] = ("add 8M a/b deslocados",
                             8_000_000 * 4 * 3, "GB/s")
    meta["add_4m"] = ("add puro 4M", 4_000_000 * 4 * 3, "GB/s")
    meta["add_2m"] = ("add puro 2M", 2_000_000 * 4 * 3, "GB/s")
    meta["mul_8m"] = ("mul puro 8M", 8_000_000 * 4 * 3, "GB/s")
    meta["sub_8m"] = ("sub puro 8M", 8_000_000 * 4 * 3, "GB/s")
    meta["relu_8m"] = ("relu puro 8M", 8_000_000 * 4 * 2, "GB/s")
    meta["tanh_8m"] = ("tanh puro 8M", 8_000_000 * 4 * 2, "GB/s")
    meta["silu_8m"] = ("silu puro 8M", 8_000_000 * 4 * 2, "GB/s")
    meta["gelu_8m"] = ("gelu puro 8M", 8_000_000 * 4 * 2, "GB/s")
    meta["sigmoid_8m"] = ("sigmoid puro 8M", 8_000_000 * 4 * 2, "GB/s")
    meta["exp_8m"] = ("exp puro 8M", 8_000_000 * 4 * 2, "GB/s")
    meta["softmax_8m"] = ("softmax 8000x1000", 8_000_000 * 4 * 2, "GB/s")
    meta["mlp_step"] = ("MLP step 256x784-128-10 Adam",
                        3 * 2.0 * 256 * (784 * 128 + 128 * 10), "GFLOPS")
    meta["bitlinear_step"] = (
        "BitLinear ternario step 256x1024 Adam (torch: Linear float)",
        3 * 2.0 * 256 * 1024 * 1024, "GFLOPS")
    meta["packed_fwd_m1"] = (
        "PackedBitLinear fwd m=1 4096x4096 (torch: Linear float)",
        2.0 * 4096 * 4096, "GFLOPS")
    meta["packed_fwd_m256"] = (
        "PackedBitLinear fwd m=256 1024x1024 (torch: Linear float)",
        2.0 * 256 * 1024 * 1024, "GFLOPS")
    meta["layernorm_fwdbwd"] = ("LayerNorm fwd+bwd 4096x1024",
                                4096 * 1024 * 4 * 4, "GB/s")
    meta["rmsnorm_fwdbwd"] = ("RMSNorm fwd+bwd 4096x1024",
                              4096 * 1024 * 4 * 4, "GB/s")
    meta["crossentropy_fwdbwd"] = ("CrossEntropy fwd+bwd 4096x1000",
                                   4096 * 1000 * 4 * 3, "GB/s")
    meta["conv2d_fwdbwd"] = ("Conv2d fwd+bwd 8x32x32x32->64 k3",
                             3 * 2.0 * 8 * 32 * 32 * 64 * 32 * 9,
                             "GFLOPS")
    meta["maxpool_fwdbwd"] = ("MaxPool2d fwd+bwd 64x32x28x28 k2",
                              64 * 32 * 28 * 28 * 4 * 2, "GB/s")
    meta["avgpool_fwdbwd"] = ("AvgPool2d fwd+bwd 64x32x28x28 k2",
                              64 * 32 * 28 * 28 * 4 * 2, "GB/s")
    meta["embedding_fwdbwd"] = ("Embedding fwd+bwd 8192x256/10000",
                                8192 * 256 * 4 * 2, "GB/s")
    meta["transpose_4096"] = ("Transposta 4096x4096 contigua",
                              4096 * 4096 * 4 * 2, "GB/s")
    meta["sum_8m"] = ("Soma total 8M", 8_000_000 * 4, "GB/s")
    meta["dropout_fwdbwd"] = ("Dropout fwd+bwd 8M p=0.5",
                              8_000_000 * 4 * 3, "GB/s")
    for nm, desc in (("mean_last", "mean dim=-1 4096x1024"),
                     ("sum_last", "sum dim=-1 4096x1024"),
                     ("max_last", "max dim=-1 4096x1024"),
                     ("mean_first", "mean dim=0 4096x1024")):
        meta[nm] = (desc, 4096 * 1024 * 4, "GB/s")
    meta["cat_dim0"] = ("cat dim=0 2x4096x512 fwd+bwd",
                        4096 * 1024 * 4 * 2, "GB/s")
    meta["cat_dim1"] = ("cat dim=1 2x4096x512 fwd+bwd",
                        4096 * 1024 * 4 * 2, "GB/s")
    return meta


def threads_count():
    env = os.environ.get("BENCH_THREADS")
    if env:
        return max(1, int(env))
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def cpu_info():
    model, flags = "", ""
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.startswith("model name") and not model:
                model = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not flags:
                flags = line.split(":", 1)[1]
    except OSError:
        pass
    feats = [f for f in ("avx2", "fma", "avx512f", "avx512bw") if f" {f} " in f" {flags} "]
    return model or platform.processor() or "?", feats


def run(cmd, env=None, timeout=900):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True,
                       timeout=timeout)
    if r.stdout:
        print(r.stdout, end="" if r.stdout.endswith("\n") else "\n")
    if r.stderr:
        print(r.stderr[-4000:], file=sys.stderr)
    return r


# ---------------------------------------------------------------- Nim side

def find_nim():
    cand = shutil.which("nim") or str(Path.home() / ".nimble/bin/nim")
    if Path(cand).exists() or shutil.which("nim"):
        return cand
    if os.environ.get("BENCH_INSTALL_NIM", "1") == "0":
        return None
    print("nim nao encontrado; instalando via choosenim 2.4.4...")
    r = run(["bash", "-c",
             "curl -sSf https://nim-lang.org/choosenim/init.sh "
             "-o /tmp/choosenim.sh && sh /tmp/choosenim.sh -y && "
             '"$HOME/.nimble/bin/choosenim" 2.4.4 -y'], timeout=900)
    cand = str(Path.home() / ".nimble/bin/nim")
    return cand if r.returncode == 0 and Path(cand).exists() else None


def extract_tarball(data, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            p = (dest / m.name).resolve()
            if not str(p).startswith(str(dest.resolve())):
                raise ValueError(f"membro fora do destino: {m.name}")
            tf.extract(m, dest)


def obtain_torchnim_src(work):
    """Devolve (dir_com_src, origem_descrita)."""
    env_src = os.environ.get("TORCHNIM_SRC")
    if env_src and (Path(env_src) / "src/torchnim.nim").exists():
        return Path(env_src), f"TORCHNIM_SRC={env_src}"
    if TORCHNIM_TARBALL_B64:
        data = base64.b64decode(TORCHNIM_TARBALL_B64)
        dest = work / "torchnim-embedded"
        if dest.exists():
            shutil.rmtree(dest)
        extract_tarball(data, dest)
        sha = hashlib.sha256(data).hexdigest()[:16]
        return dest, f"tarball embutido sha256:{sha} ({len(data)} bytes)"
    here = Path(__file__).resolve()
    repo = here.parents[2] if len(here.parents) > 2 else None
    if repo and (repo / "src/torchnim.nim").exists():
        return repo, f"repo local {repo}"
    for tar in sorted(Path("/kaggle/input").glob("*/torchnim-src.tar.gz")) \
            if Path("/kaggle/input").exists() else []:
        dest = work / "torchnim-input"
        if dest.exists():
            shutil.rmtree(dest)
        extract_tarball(tar.read_bytes(), dest)
        return dest, f"dataset {tar}"
    dest = work / "torchnim-clone"
    if dest.exists():
        shutil.rmtree(dest)
    r = run(["git", "clone", "--depth", "1", REPO_URL, str(dest)])
    if r.returncode != 0 or not (dest / "src/torchnim.nim").exists():
        raise RuntimeError("nao consegui a fonte do torchnim "
                           "(sem embutido, sem repo local, clone falhou)")
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    return dest, f"git clone {REPO_URL} @ {head}"


def obtain_bench_nim(work):
    # Embutido primeiro: garante que bench e fonte sao da mesma geracao
    # do montar_runner.py, mesmo se houver um bench velho ao lado.
    if BENCH_NIM_SRC:
        p = work / "bench_torchnim.nim"
        p.write_text(BENCH_NIM_SRC)
        return p
    beside = Path(__file__).resolve().parent / "bench_torchnim.nim"
    if beside.exists():
        return beside
    raise RuntimeError("bench_torchnim.nim nao encontrado nem embutido")


def build_and_run_nim(threads, quick):
    work = WORKDIR
    work.mkdir(parents=True, exist_ok=True)
    nim = find_nim()
    if not nim:
        raise RuntimeError("nim nao encontrado e instalacao desativada/falhou")
    src_root, origin = obtain_torchnim_src(work)
    bench = obtain_bench_nim(work)
    print(f"torchnim fonte: {origin}")
    print(f"bench Nim: {bench}")
    run([nim, "--version"], timeout=60)
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc:
        run([cc, "--version"], timeout=60)
    binary = work / "bench_torchnim"
    env = dict(os.environ, OMP_NUM_THREADS=str(threads),
               BENCH_QUICK="1" if quick else "0")
    t0 = time.time()
    r = run([nim, "c", "-d:release", "--mm:orc", "--hints:off",
             "--warnings:off", f"--path:{src_root / 'src'}",
             f"-o:{binary}", str(bench)], env=env, timeout=900)
    print(f"compilacao Nim: {time.time() - t0:.1f}s (fora do bench)")
    if r.returncode != 0:
        raise RuntimeError(f"nim c falhou (exit {r.returncode})")
    return binary, env


def run_nim_once(binary, env):
    r = run([str(binary)], env=env, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"bench Nim falhou (exit {r.returncode})")
    return parse_results(r.stdout)


def parse_results(text):
    out = {}
    for m in RESULT_RE.finditer(text or ""):
        side, workload, size, reps, best, median, rate, unit, chk = m.groups()
        out[workload] = dict(side=side, size=int(size), reps=int(reps),
                             best_ms=float(best), median_ms=float(median),
                             rate=float(rate), unit=unit,
                             checksum=float(chk))
    return out


# -------------------------------------------------------------- Torch side

def import_torch():
    try:
        import torch
        return torch
    except ImportError:
        if os.environ.get("BENCH_PIP_TORCH") != "1":
            raise RuntimeError(
                "PyTorch nao instalado e BENCH_PIP_TORCH!=1 "
                "(no Kaggle ele ja vem; localmente instale ou ligue a flag)")
        print("instalando PyTorch CPU via pip (BENCH_PIP_TORCH=1)...")
        r = run([sys.executable, "-m", "pip", "install", "--quiet",
                 "torch", "--index-url",
                 "https://download.pytorch.org/whl/cpu"], timeout=1800)
        if r.returncode != 0:
            raise RuntimeError("pip install torch falhou")
        import torch
        return torch


def torch_bench(threads, quick):
    torch = import_torch()
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # ja definido / pool ja iniciado
    print(f"torch {torch.__version__} threads={torch.get_num_threads()} "
          f"interop={torch.get_num_interop_threads()}")
    for line in torch.__config__.show().splitlines():
        if any(k in line for k in ("MKL", "oneDNN", "OpenMP", "BLAS")):
            print("  config:", line.strip()[:160])

    warmup = 1 if quick else 3
    reps_for = lambda full: max(2, full // 5) if quick else full
    results = {}

    def fill(n, salt):
        i = torch.arange(n, dtype=torch.int64)
        return (((i * 37 + salt * 17) % 101) - 50).to(torch.float32) / 500.0

    def record(workload, size, reps, times_ms, flops, unit, chk):
        times_ms = sorted(times_ms)
        best, median = times_ms[0], times_ms[len(times_ms) // 2]
        rate = flops / (best / 1000.0) / 1e9
        results[workload] = dict(side="pytorch", size=size, reps=reps,
                                 best_ms=best, median_ms=median,
                                 rate=rate, unit=unit, checksum=chk)
        print(f"RESULT side=pytorch workload={workload} size={size} "
              f"reps={reps} best_ms={best:.4f} median_ms={median:.4f} "
              f"rate={rate:.3f} unit={unit} checksum={chk:.6f}")
        print(f"  pytorch {workload}: melhor {best:.3f} ms "
              f"(mediana {median:.3f} ms), {rate:.2f} {unit}, "
              f"checksum {chk:.4f}")

    def bench_matmul(n, reps):
        fwd = 2.0 * n ** 3
        a = fill(n * n, 1).reshape(n, n)
        b = fill(n * n, 2).reshape(n, n)
        with torch.no_grad():
            for _ in range(warmup):
                chk = float((a @ b).double().sum())
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                y = a @ b
                ts.append((time.perf_counter() - t0) * 1000.0)
                chk = float(y.double().sum())
                del y
        record(f"matmul_fwd_{n}", n, reps, ts, fwd, "GFLOPS", chk)
        if n == 512:
            ag = a.clone().requires_grad_(True)
            bg = b.clone().requires_grad_(True)
            for _ in range(warmup):
                y = ag @ bg
                chk = float(y.detach().double().sum())
                del y
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                y = ag @ bg
                ts.append((time.perf_counter() - t0) * 1000.0)
                chk = float(y.detach().double().sum())
                del y
            record(f"matmul_fwdgrad_{n}", n, reps, ts, fwd, "GFLOPS", chk)
        ag = a.clone().requires_grad_(True)
        bg = b.clone().requires_grad_(True)
        for _ in range(warmup):
            ag.grad = bg.grad = None
            loss = (ag @ bg).sum()
            loss.backward()
            chk = float(loss.detach())
        ts = []
        for _ in range(reps):
            ag.grad = bg.grad = None
            t0 = time.perf_counter()
            loss = (ag @ bg).sum()
            loss.backward()
            ts.append((time.perf_counter() - t0) * 1000.0)
            chk = float(loss.detach())
        record(f"matmul_fwdbwd_{n}", n, reps, ts, 3 * fwd, "GFLOPS", chk)

    def bench_elementwise(n, reps):
        a, b = fill(n, 1), fill(n, 2)
        with torch.no_grad():
            for _ in range(warmup):
                chk = float((a * b + a).double().sum())
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                y = a * b + a
                ts.append((time.perf_counter() - t0) * 1000.0)
                chk = float(y.double().sum())
                del y
        record("elementwise_8m", n, reps, ts, n * 4 * 5, "GB/s", chk)
        # puros: mesmo protocolo do lado Nim (a20 fora do tempo)
        a20 = a * 20.0
        b_skew = torch.empty(n + 16)[16:]
        b_skew.copy_(b)
        pure = [("add_8m", 3, lambda: a + b),
                ("add_8m_skew", 3, lambda: a + b_skew),
                ("add_self_8m", 2, lambda: a + a),
                ("add_scalar0_8m", 2, lambda: a + 0.0),
                ("add_4m", 3, lambda: a[:4_000_000] + b[:4_000_000]),
                ("add_2m", 3, lambda: a[:2_000_000] + b[:2_000_000]),
                ("mul_8m", 3, lambda: a * b),
                ("sub_8m", 3, lambda: a - b),
                ("relu_8m", 2, lambda: torch.relu(a20)),
                ("tanh_8m", 2, lambda: torch.tanh(a20)),
                ("silu_8m", 2,
                 lambda: torch.nn.functional.silu(a20)),
                ("gelu_8m", 2,
                 lambda: torch.nn.functional.gelu(
                     a20, approximate="tanh")),
                ("sigmoid_8m", 2, lambda: torch.sigmoid(a20)),
                ("exp_8m", 2, lambda: torch.exp(a20)),
                ("softmax_8m", 2,
                 lambda: torch.softmax(a20.view(8000, 1000), dim=1))]
        for name, arrays, f in pure:
            for _ in range(warmup):
                chk = float(f().double().sum())
            ts = []
            for _ in range(reps_for(15)):
                t0 = time.perf_counter()
                y = f()
                ts.append((time.perf_counter() - t0) * 1000.0)
                chk = float(y.double().sum())
                del y
            record(name, n, reps_for(15), ts, n * 4 * arrays,
                   "GB/s", chk)

    def bench_mlp(reps):
        batch, in_f, hid, out_f = 256, 784, 128, 10
        x = fill(batch * in_f, 1).reshape(batch, in_f)
        target = fill(batch * out_f, 2).reshape(batch, out_f)
        fc1 = torch.nn.Linear(in_f, hid)
        fc2 = torch.nn.Linear(hid, out_f)
        with torch.no_grad():
            # torchnim guarda peso [in,out]; nn.Linear guarda [out,in]
            fc1.weight.copy_(fill(in_f * hid, 3).reshape(in_f, hid).t())
            fc1.bias.zero_()
            fc2.weight.copy_(fill(hid * out_f, 4).reshape(hid, out_f).t())
            fc2.bias.zero_()
        params = list(fc1.parameters()) + list(fc2.parameters())
        opt = torch.optim.Adam(params, lr=1e-3)

        def forward_loss():
            return torch.nn.functional.mse_loss(
                fc2(torch.relu(fc1(x))), target)

        chk = float(forward_loss().detach())  # loss inicial deterministica
        for _ in range(warmup):
            opt.zero_grad()
            loss = forward_loss()
            loss.backward()
            opt.step()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            opt.zero_grad()
            loss = forward_loss()
            loss.backward()
            opt.step()
            ts.append((time.perf_counter() - t0) * 1000.0)
        flops = 3 * 2.0 * batch * (in_f * hid + hid * out_f)
        record("mlp_step", batch, reps, ts, flops, "GFLOPS", chk)

    def bench_bit(reps):
        batch, dim = 256, 1024
        x = fill(batch * dim, 1).reshape(batch, dim)
        target = fill(batch * dim, 2).reshape(batch, dim)
        fc = torch.nn.Linear(dim, dim)
        with torch.no_grad():
            fc.weight.copy_(fill(dim * dim, 3).reshape(dim, dim))
            fc.bias.zero_()
        params = list(fc.parameters())
        opt = torch.optim.Adam(params, lr=1e-3)

        def forward_loss():
            return torch.nn.functional.mse_loss(fc(x), target)

        chk = float(forward_loss().detach())
        for _ in range(warmup):
            opt.zero_grad()
            loss = forward_loss()
            loss.backward()
            opt.step()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            opt.zero_grad()
            loss = forward_loss()
            loss.backward()
            opt.step()
            ts.append((time.perf_counter() - t0) * 1000.0)
        record("bitlinear_step", batch, reps, ts,
               3 * 2.0 * batch * dim * dim, "GFLOPS", chk)
        for name, m, d in (("packed_fwd_m1", 1, 4096),
                           ("packed_fwd_m256", 256, 1024)):
            fc2 = torch.nn.Linear(d, d)
            with torch.no_grad():
                fc2.weight.copy_(fill(d * d, 3).reshape(d, d))
                fc2.bias.zero_()
            xm = fill(m * d, 1).reshape(m, d)
            with torch.no_grad():
                for _ in range(warmup):
                    chk = float(fc2(xm).double().sum())
                ts = []
                for _ in range(reps_for(15)):
                    t0 = time.perf_counter()
                    y = fc2(xm)
                    ts.append((time.perf_counter() - t0) * 1000.0)
                    chk = float(y.double().sum())
            record(name, m, reps_for(15), ts, 2.0 * m * d * d,
                   "GFLOPS", chk)

    bench_matmul(512, reps_for(15))
    bench_matmul(1024, reps_for(7))
    bench_elementwise(8_000_000, reps_for(7))
    def bench_norm(reps):
        rows, cols = 4096, 1024
        x = fill(rows * cols, 1).reshape(rows, cols).requires_grad_(True)
        ln = torch.nn.LayerNorm(cols)
        rn = torch.nn.RMSNorm(cols)
        for name, mod in (("layernorm_fwdbwd", ln),
                          ("rmsnorm_fwdbwd", rn)):
            with torch.no_grad():
                chk = float(mod(x).double().sum())
            params = [x] + list(ln.parameters()) + list(rn.parameters())
            ts = []
            for it in range(warmup + reps):
                for p in params:
                    p.grad = None
                t0 = time.perf_counter()
                loss = mod(x).sum()
                loss.backward()
                if it >= warmup:
                    ts.append((time.perf_counter() - t0) * 1000.0)
            record(name, rows, reps, ts, rows * cols * 4 * 4,
                   "GB/s", chk)
        logits = fill(rows * 1000, 1).reshape(rows, 1000)
        logits.requires_grad_(True)
        targets = torch.tensor([(i * 37) % 1000 for i in range(rows)])
        chk = float(torch.nn.functional.cross_entropy(
            logits, targets).detach())
        ts = []
        for it in range(warmup + reps):
            logits.grad = None
            t0 = time.perf_counter()
            loss = torch.nn.functional.cross_entropy(logits, targets)
            loss.backward()
            if it >= warmup:
                ts.append((time.perf_counter() - t0) * 1000.0)
        record("crossentropy_fwdbwd", rows, reps, ts,
               rows * 1000 * 4 * 3, "GB/s", chk)

    def bench_conv(reps):
        x = fill(8 * 32 * 32 * 32, 1).reshape(8, 32, 32, 32)
        x.requires_grad_(True)
        conv = torch.nn.Conv2d(32, 64, 3, padding=1)
        with torch.no_grad():
            conv.weight.copy_(
                fill(64 * 32 * 3 * 3, 3).reshape(64, 32, 3, 3))
            conv.bias.zero_()
            chk = float(conv(x).double().sum())
        params = [x] + list(conv.parameters())
        ts = []
        for it in range(warmup + reps):
            for p in params:
                p.grad = None
            t0 = time.perf_counter()
            loss = conv(x).sum()
            loss.backward()
            if it >= warmup:
                ts.append((time.perf_counter() - t0) * 1000.0)
        record("conv2d_fwdbwd", 8, reps, ts,
               3 * 2.0 * 8 * 32 * 32 * 64 * 32 * 9, "GFLOPS", chk)

    def bench_pool_emb(reps):
        x = fill(64 * 32 * 28 * 28, 1).reshape(64, 32, 28, 28)
        x.requires_grad_(True)
        for name, f in (
                ("maxpool_fwdbwd",
                 lambda: torch.nn.functional.max_pool2d(x, 2)),
                ("avgpool_fwdbwd",
                 lambda: torch.nn.functional.avg_pool2d(x, 2))):
            with torch.no_grad():
                chk = float(f().double().sum())
            ts = []
            for it in range(warmup + reps):
                x.grad = None
                t0 = time.perf_counter()
                loss = f().sum()
                loss.backward()
                if it >= warmup:
                    ts.append((time.perf_counter() - t0) * 1000.0)
            record(name, 64, reps, ts, 64 * 32 * 28 * 28 * 4 * 2,
                   "GB/s", chk)
        emb = torch.nn.Embedding(10000, 256)
        with torch.no_grad():
            emb.weight.copy_(fill(10000 * 256, 3).reshape(10000, 256))
            idx = torch.tensor([(i * 37) % 10000 for i in range(8192)])
            chk = float(emb(idx).double().sum())
        ts = []
        for it in range(warmup + reps):
            emb.weight.grad = None
            t0 = time.perf_counter()
            loss = emb(idx).sum()
            loss.backward()
            if it >= warmup:
                ts.append((time.perf_counter() - t0) * 1000.0)
        record("embedding_fwdbwd", 8192, reps, ts,
               8192 * 256 * 4 * 2, "GB/s", chk)

    def bench_misc(reps):
        a = fill(4096 * 4096, 1).reshape(4096, 4096)
        with torch.no_grad():
            chk = float(a.t().contiguous().double().sum())
            ts = []
            for it in range(warmup + reps):
                t0 = time.perf_counter()
                y = a.t().contiguous()
                if it >= warmup:
                    ts.append((time.perf_counter() - t0) * 1000.0)
                chk = float(y.double().sum())
            record("transpose_4096", 4096, reps, ts,
                   4096 * 4096 * 4 * 2, "GB/s", chk)
            v = fill(8_000_000, 1)
            chk = float(v.double().sum())
            ts = []
            for it in range(warmup + reps):
                t0 = time.perf_counter()
                y = v.sum()
                if it >= warmup:
                    ts.append((time.perf_counter() - t0) * 1000.0)
                chk = float(y)
            record("sum_8m", 8_000_000, reps, ts, 8_000_000 * 4,
                   "GB/s", chk)

    def bench_dropout(reps):
        x = fill(8_000_000, 1).requires_grad_(True)
        ts = []
        for it in range(warmup + reps):
            x.grad = None
            t0 = time.perf_counter()
            loss = torch.nn.functional.dropout(x, 0.5, True).sum()
            loss.backward()
            if it >= warmup:
                ts.append((time.perf_counter() - t0) * 1000.0)
        record("dropout_fwdbwd", 8_000_000, reps, ts,
               8_000_000 * 4 * 3, "GB/s", 0.0)

    def bench_reduce(reps):
        a = fill(4096 * 1024, 1).reshape(4096, 1024)
        with torch.no_grad():
            for name, f in (
                    ("mean_last", lambda: a.mean(dim=-1)),
                    ("sum_last", lambda: a.sum(dim=-1)),
                    ("max_last", lambda: a.max(dim=-1).values),
                    ("mean_first", lambda: a.mean(dim=0))):
                chk = float(f().double().sum())
                ts = []
                for it in range(warmup + reps):
                    t0 = time.perf_counter()
                    y = f()
                    if it >= warmup:
                        ts.append((time.perf_counter() - t0) * 1000.0)
                    chk = float(y.double().sum())
                record(name, 4096, reps, ts, 4096 * 1024 * 4,
                       "GB/s", chk)

    def bench_cat(reps):
        a = fill(4096 * 512, 1).reshape(4096, 512).requires_grad_(True)
        b = fill(4096 * 512, 2).reshape(4096, 512).requires_grad_(True)
        for name, dim in (("cat_dim0", 0), ("cat_dim1", 1)):
            ts = []
            for it in range(warmup + reps):
                a.grad = b.grad = None
                t0 = time.perf_counter()
                loss = torch.cat([a, b], dim=dim).sum()
                loss.backward()
                if it >= warmup:
                    ts.append((time.perf_counter() - t0) * 1000.0)
            record(name, 4096, reps, ts, 4096 * 1024 * 4 * 2,
                   "GB/s", 0.0)

    bench_mlp(reps_for(15))
    bench_bit(reps_for(15))
    bench_norm(reps_for(15))
    bench_conv(reps_for(7))
    bench_pool_emb(reps_for(15))
    bench_misc(reps_for(15))
    bench_dropout(reps_for(15))
    bench_reduce(reps_for(15))
    bench_cat(reps_for(15))
    return results


# ------------------------------------------------------------------ report

def merge_rounds(rounds):
    """Melhor best_ms entre rodadas; checksum/reps da primeira."""
    merged = {}
    for res in rounds:
        for workload, r in res.items():
            if workload not in merged or r["best_ms"] < merged[workload]["best_ms"]:
                keep_chk = merged.get(workload, r)["checksum"]
                merged[workload] = dict(r, checksum=keep_chk)
    return merged


def print_table(nim_res, torch_res):
    meta = workload_meta()
    print("\n=== torchnim x PyTorch (CPU f32, melhor de N, mesma maquina) ===")
    print(f"{'workload':38} {'torchnim':>18} {'PyTorch':>18} "
          f"{'velocidade':>11}  checksum")
    summary = {}
    for workload, (desc, flops, unit) in meta.items():
        row = {"desc": desc, "unit": unit}
        cells = []
        for name, res in (("torchnim", nim_res), ("pytorch", torch_res)):
            r = (res or {}).get(workload)
            if r:
                rate = flops / (r["best_ms"] / 1000.0) / 1e9
                cells.append(f"{r['best_ms']:8.3f}ms {rate:6.2f}{unit}")
                row[name] = dict(best_ms=r["best_ms"],
                                 median_ms=r["median_ms"], rate=rate,
                                 reps=r["reps"], checksum=r["checksum"])
            else:
                cells.append(f"{'--':>18}")
        ratio = None
        if nim_res and torch_res and workload in nim_res and workload in torch_res:
            ratio = torch_res[workload]["best_ms"] / nim_res[workload]["best_ms"]
            row["speedup_torchnim_vs_pytorch"] = ratio
            a, b = nim_res[workload]["checksum"], torch_res[workload]["checksum"]
            rel = abs(a - b) / max(1.0, abs(b))
            row["checksum_rel_diff"] = rel
            chk = f"{a:.4f} vs {b:.4f} ({'OK' if rel < 0.005 else 'DIVERGE!'})"
        else:
            chk = "-"
        print(f"{desc:38} {cells[0]:>18} {cells[1]:>18} "
              f"{(f'{ratio:.2f}x' if ratio else '-'):>11}  {chk}")
        summary[workload] = row
    print("velocidade > 1x = torchnim mais rapido neste workload; "
          "fwd+bwd e MLP em GFLOPS sao aproximados (3x forward).")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true",
                    help="reps reduzidas (smoke test)")
    ap.add_argument("--rounds", type=int,
                    default=int(os.environ.get("BENCH_ROUNDS", "2")))
    ap.add_argument("--nim-only", action="store_true")
    ap.add_argument("--torch-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="so imprime ambiente/plano, nao compila nem mede")
    args = ap.parse_args()
    quick = args.quick or os.environ.get("BENCH_QUICK") == "1"

    threads = threads_count()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    model, feats = cpu_info()
    print(f"CPU: {model}")
    print(f"nucleos logicos (os.cpu_count)={os.cpu_count()} "
          f"afinidade/threads do bench={threads} feats={' '.join(feats)}")
    try:
        print(f"loadavg: {os.getloadavg()}")
    except OSError:
        pass
    print(f"python {sys.version.split()[0]} em {platform.platform()}")
    print(f"plano: rounds={args.rounds} quick={quick} "
          f"nim={not args.torch_only} torch={not args.nim_only} "
          f"workdir={WORKDIR} embutido={bool(TORCHNIM_TARBALL_B64)}")
    if args.dry_run:
        try:
            import torch
            print(f"torch disponivel: {torch.__version__}")
        except ImportError:
            print("torch NAO instalado neste ambiente "
                  "(esperado no Kaggle; aqui so dry-run)")
        nim = shutil.which("nim") or str(Path.home() / ".nimble/bin/nim")
        print(f"nim: {nim if Path(nim).exists() else 'nao encontrado'}")
        return 0

    nim_binary = nim_env = None
    if not args.torch_only:
        nim_binary, nim_env = build_and_run_nim(threads, quick)

    nim_rounds, torch_rounds = [], []
    for rnd in range(1, args.rounds + 1):
        order = ["nim", "torch"] if rnd % 2 == 1 else ["torch", "nim"]
        for side in order:
            if side == "nim" and not args.torch_only:
                print(f"\n--- rodada {rnd}: torchnim ---")
                nim_rounds.append(run_nim_once(nim_binary, nim_env))
            if side == "torch" and not args.nim_only:
                print(f"\n--- rodada {rnd}: PyTorch ---")
                torch_rounds.append(torch_bench(threads, quick))

    nim_res = merge_rounds(nim_rounds) if nim_rounds else None
    torch_res = merge_rounds(torch_rounds) if torch_rounds else None
    expected = set(workload_meta())
    for name, res in (("torchnim", nim_res), ("pytorch", torch_res)):
        if res is not None and set(res) != expected:
            print(f"AVISO: {name} sem workloads {sorted(expected - set(res))}",
                  file=sys.stderr)
    summary = print_table(nim_res, torch_res)
    payload = dict(cpu=model, feats=feats, threads=threads,
                   python=sys.version.split()[0], rounds=args.rounds,
                   quick=quick, workloads=summary)
    print("SUMMARY_JSON " + json.dumps(payload))
    WORKDIR.mkdir(parents=True, exist_ok=True)
    out = WORKDIR / "bench-pytorch-summary.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"resumo gravado em {out}")
    if Path("/kaggle/working").is_dir():
        shutil.copy(out, "/kaggle/working/bench-pytorch-summary.json")
        print("copia em /kaggle/working/bench-pytorch-summary.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # erro claro p/ o lote, sem traceback gigante
        print(f"ERRO: {e}", file=sys.stderr)
        sys.exit(1)
