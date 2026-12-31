# Benchmark torchnim × PyTorch (CPU, float32)

Comparação honesta na **mesma máquina** (alvo: kernel Kaggle, em lote
único com as outras provas — quem lança é o pai; aqui só está preparado).

## Arquivos

- `bench_torchnim.nim` — lado Nim (torchnim puro, importa só
  `torchnim/tensor` + `torchnim/optim`; CUDA é dlopen preguiçoso, CPU
  não exige GPU/toolkit).
- `runner_bench_pytorch.py` — runner Python (só runner/benchmark de
  comparação): ambiente, lado PyTorch, compila/roda o lado Nim,
  tabela + `SUMMARY_JSON`.
- `montar_runner.py` — gera `runner_bench_pytorch_embutido.py`
  (arquivo único p/ Kaggle sem dataset: tarball base64 de `src/` +
  fonte do bench embutidos). Não sobrescreve sem `--force`.

## Como rodar

Kaggle (lote do pai):

```bash
python3 colab/bench-pytorch/montar_runner.py
# subir SÓ runner_bench_pytorch_embutido.py como script do kernel
```

Local, dentro do repo (precisa de PyTorch CPU instalado p/ o lado torch):

```bash
python3 colab/bench-pytorch/runner_bench_pytorch.py          # completo
python3 colab/bench-pytorch/runner_bench_pytorch.py --quick  # smoke
python3 colab/bench-pytorch/runner_bench_pytorch.py --dry-run
python3 colab/bench-pytorch/runner_bench_pytorch.py --nim-only
# bench Nim sozinho:
nim c -r -d:release --mm:orc --path:src colab/bench-pytorch/bench_torchnim.nim
```

Variáveis: `BENCH_THREADS` (teto de threads dos dois lados; padrão =
afinidade da CPU), `BENCH_ROUNDS` (padrão 2), `BENCH_QUICK=1`,
`TORCHNIM_SRC`, `BENCH_WORKDIR` (padrão `/tmp/bench-pytorch`),
`BENCH_INSTALL_NIM=0` (não instalar Nim via choosenim se faltar),
`BENCH_PIP_TORCH=1` (só então tenta `pip install torch` CPU se faltar;
no Kaggle o PyTorch já vem).

## Protocolo (idêntico dos dois lados)

| workload | detalhe | reps |
|---|---|---|
| `matmul_fwd_512/1024` | forward sem grad (torch `no_grad`) | 15 / 7 |
| `matmul_fwdgrad_512` | forward com grad, sem backward | 15 |
| `matmul_fwdbwd_512/1024` | `sum(matmul).backward()`, zero de grad fora do tempo | 15 / 7 |
| `elementwise_8m` | `y = a*b + a`, sem grad, 8M f32 | 7 |
| `mlp_step` | 256×784→128→10, ReLU, MSE, Adam; zero_grad dentro do tempo | 15 |

- Entradas **determinísticas** (mesma fórmula dos dois lados, valores
  em [-0.1, 0.1]); checksum da saída em float64 fora da região
  cronometrada — tem que bater entre os lados (runner marca
  `DIVERGE!` se passar de 0,5%). No MLP o checksum é a loss inicial.
- Warmup 3, **melhor de N** (mediana também sai), 2 rodadas alternando
  a ordem nim/torch; vale o melhor `best_ms` entre rodadas.
- Mesmo teto de threads: `OMP_NUM_THREADS` (torchnim/OpenMP) e
  `torch.set_num_threads` (PyTorch/MKL-oneDNN). Runner imprime CPU,
  núcleos, threads, versões (Python/PyTorch/Nim/gcc), origem da fonte
  do torchnim e config BLAS do torch.
- GFLOPS: forward `2n³/t`; forward+backward e MLP ≈ `3×` forward
  (aproximação declarada); elementwise em GB/s com tráfego de 5
  arrays f32 (mesma conta de `benchmarks/bench_matmul.nim`).

## Ressalvas de leitura

- O número local conhecido (matmul 512 f32, 16,4 GFLOPS) foi medido
  com grad ligado e `freeGraph` dentro do tempo
  (`benchmarks/bench_matmul.nim`); aqui `matmul_fwdgrad_512` é a ponte
  mais próxima, e `matmul_fwd_512` (sem grad) tende a ser ≥ ele.
- Elementwise do torchnim é **single-thread por decisão de projeto**
  (medido pior com threads, limitado por memória); o PyTorch usa
  threads — a comparação mostra isso, não esconde.
- MLP: implementações de Adam e layout de peso diferem
  (torchnim `[in,out]`, `nn.Linear` `[out,in]`); flops são os mesmos.
- Kaggle é CPU compartilhada: melhor-de-N + 2 rodadas diluem ruído,
  mas não transformam em medição de laboratório. Reportar junto
  CPU/threads/loadavg que o runner imprime.
