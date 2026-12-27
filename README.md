# torchnim

Um núcleo tipo PyTorch **em Nim puro**: tensor + autograd + `nn`, sem Python,
sem libtorch/ATen e sem dependência nenhuma além da stdlib do Nim.
API familiar para quem vem do PyTorch, binário nativo único no fim.

> Estado: v0.1.0 (fases 0–1 do roadmap abaixo). Instalação:
> `nimble install https://github.com/kbelludoo/torchnim`

## O que já funciona (fases 0–1, testado)

- `Tensor[T]` **N-d** genérico (`float32`/`float64`) com shape/strides/offset
- **Views que compartilham storage**: `transpose`/`t`, `permute`, `reshape`
  (com `-1`), `squeeze`/`unsqueeze`, `slice` com passo, `select`, `expand`,
  `contiguous` — todas com backward
- **Broadcasting geral** (regras NumPy/PyTorch) nas ops elementwise, com o
  gradiente somando de volta nas dims esticadas
- Elementwise: `+ - * /` (tensor e escalar), `relu`, `tanh`, `sigmoid`,
  `exp`, `log`, `sqrt`, `abs`, `neg`, `pow`, `clamp`
- Reduções: `sum`, `mean`, `max`, `argmax` (por dim, com `keepdim`),
  `softmax` estável, `cat`, `stack`
- `matmul` 2D e **em lote** (`[...,m,k] @ [...,k,n]`, broadcast do lote),
  com caminho rápido para 2D contíguo
- Autograd reverse-mode: `loss.backward()`, gradiente acumulando até `zeroGrad`
- `nn`: `Linear` (init Xavier, aceita entrada `[..., in]`), `parameters`, SGD,
  `mseLoss`
- **15 testes**, incluindo gradcheck (analítico vs numérico, erro < 1e-6) de
  views/broadcast/elementwise/reduções/softmax/cat/matmul em lote e o MLP
  aprendendo XOR (loss 0,249 → 0,00037)
- Benchmark inicial (`benchmarks/bench_matmul.nim`): matmul 512×512 float64
  ~111 ms forward (**~2,4 GFLOPS**, kernel ingênuo single-thread, `-d:release`
  nesta máquina compartilhada). Longe de BLAS — performance é a fase 4.

```nim
let loss = mseLoss(forward(x), y)
zeroGrad(params)
loss.backward()
sgdStep(params, lr = 0.5)
```

Rodar: `nim c -r -d:release examples/xor.nim` e `examples/fase1.nim` ·
Testes: `nim c -r -d:release tests/test_torchnim.nim` ·
Bench: `nim c -r -d:release benchmarks/bench_matmul.nim`

Limitações conhecidas: só CPU, só float32/float64 (sem int/bool ainda), sem
ops in-place com autograd (mutar tensor já no grafo não é rastreado), grad de
cada nó é contíguo na ordem lógica dele.

## Por que não é "reescrever o PyTorch inteiro"

O PyTorch completo é milhões de linhas: milhares de kernels CPU/CUDA, distributed,
compilador (TorchInductor), ecossistema inteiro. Isso é trabalho de anos de uma
equipe grande — prometer isso seria mentira. O projeto viável e útil é o
**núcleo que 90% do uso toca**, crescendo em fases testáveis:

| Fase | Entrega | Prova de que funciona |
|---|---|---|
| 0 ✅ | Tensor 2D, autograd, Linear, SGD | gradcheck + XOR |
| 1 ✅ | Tensor N-d shape/strides/views, broadcasting geral, float32/float64, elementwise/reduções/softmax/cat, matmul em lote | 15 testes com gradcheck das ops novas |
| 2 | `nn` de verdade: Conv2d, Embedding, LayerNorm, Dropout, CrossEntropy, Adam/AdamW, DataLoader, salvar/carregar pesos | treinar MNIST (ou Fashion-MNIST) em CPU e reportar acurácia |
| 3 | Transformer: atenção multi-head, bloco GPT | treinar um GPT minúsculo em texto e gerar texto |
| 4 | Performance: matmul com blocking/SIMD/threads, BLAS opcional | benchmark honesto vs PyTorch CPU no mesmo modelo, mesmo dataset |
| 5 | Interop: importar pesos (safetensors), talvez ONNX | carregar um modelo treinado fora e rodar inferência |
| ? | GPU (CUDA) | decisão separada — é outro projeto dentro do projeto |

## Como isso se diferencia do que já existe em Nim

- **Arraymancer**: tensor/autograd nativo e maduro no ndarray, mas a API de deep
  learning é marcada como instável/experimental e pede BLAS/LAPACK do sistema.
- **flambeau / NimTorch**: bindings/front-end para o libtorch/ATen — poderosos,
  mas arrastam o PyTorch junto; não é Nim puro nem binário leve.
- **torchnim**: zero dependência, API espelhando o PyTorch, foco em treino
  pequeno/médio em CPU e em embutir em programa Nim (ex.: treinar a NNUE do
  `poe2-stockfish-ai` sem sair do Nim).
