# Tarefas boas para começar / Good first issues

> English summary at the end. Guia completo: [../CONTRIBUTING.md](../CONTRIBUTING.md)

Cada tarefa abaixo nasce de uma lacuna real e nomeada do projeto. Antes de
começar, abra uma issue dizendo que vai pegar a tarefa, para duas pessoas
não fazerem a mesma coisa. Critério de aceite comum: teste novo passando,
suíte CPU inteira sem dano (31 testes) e limitação declarada.

## 1. Exemplo de regressão linear de ponta a ponta

Hoje os exemplos são XOR, MNIST, CNN, GPT e PoE2. Falta o exemplo mais
simples de todos: ajustar uma reta a dados sintéticos com `Linear` + MSE +
Adam, imprimindo a perda caindo.

- Aceite: `examples/regressao_linear.nim` roda na CPU em segundos, sem
  baixar nada, e o README lista o exemplo.

## 2. Gradcheck de `avgPool2d` com stride diferente do kernel

O pooling tem teste, mas o caminho `stride != kernel` merece gradcheck
próprio, porque é onde o backward costuma errar índice.

- Aceite: teste novo em `tests/test_nn.nim` com gradcheck analítico vs
  numérico (erro < 1e-6) para pelo menos dois pares kernel/stride.

## 3. Documentar as limitações de shape em um lugar só

As limitações (só float32/float64, sem in-place com autograd, GPU só
float32 contíguo, views GPU acima de 4 dims caem para CPU) estão espalhadas
pelo README. Uma seção "Limitações" única, com tabela CPU × GPU, ajuda quem
chega.

- Aceite: seção nova no README reunindo as limitações já declaradas, sem
  inventar nem esconder nenhuma; links internos conferidos.

## 4. `clamp` e `abs` com gradcheck de borda

`clamp` e `abs` existem nas ops elementwise; os pontos de borda (valor
exatamente no limite, zero no `abs`) são onde o subgradiente precisa estar
definido e testado.

- Aceite: testes de borda documentando o subgradiente escolhido e
  gradcheck fora dos pontos de borda.

## 5. Benchmark de Conv2d com perímetro declarado

O README declara que o im2col da CNN é ingênuo (~27 s/epoch no
subconjunto), mas não há benchmark isolado de `Conv2d` para medir melhora
futura (fase 4, performance).

- Aceite: `benchmarks/bench_conv2d.nim` com shapes fixos declarados,
  saída em ms e GFLOPS, rodando na CPU sem dataset.

## 6. Carregar pesos safetensors (fase 5, primeira fatia)

A fase 5 do roadmap é interop: importar pesos treinados fora. A primeira
fatia verificável é ler o cabeçalho JSON de um arquivo safetensors e listar
tensores (nome, dtype, shape, offsets), sem ainda montar os tensores.

- Aceite: módulo ou exemplo que lê um arquivo de fixture pequeno gerado no
  próprio teste, lista os tensores certos e recusa arquivo truncado com
  erro claro. Sem dependência nova: parser JSON da stdlib.

## 7. Tensor de índices inteiro para Embedding

Hoje só há float32/float64 e o `Embedding` recebe `seq[int]` solto. Um
caminho de índices tipado (ou ao menos validação de índice fora do
vocabulário com erro claro) fecha uma borda real de uso.

- Aceite: índice fora do intervalo gera erro nomeado em vez de leitura
  inválida, com teste; ou desenho em issue se a mudança de API for maior.

## 8. Teste de instalação como consumidor externo

A biblioteca é instalada via `nimble install torchnim`, mas não há teste
que importe só a API pública de fora do repositório, do jeito que um
usuário escreve.

- Aceite: exemplo/teste mínimo usando só `import torchnim` com tipos
  públicos exportados, rodando fora de `src/` sem `--path:src` quando
  instalado pelo Nimble.

---

## English summary

Good first tasks, each from a real named gap: (1) end-to-end linear
regression example; (2) gradcheck for `avgPool2d` with stride != kernel;
(3) one consolidated limitations section (CPU × GPU table) in the README;
(4) edge-case tests for `clamp`/`abs` subgradients; (5) a `Conv2d`
benchmark with a stated perimeter; (6) first slice of safetensors loading
(header parsing only, stdlib JSON); (7) clear out-of-vocabulary errors for
`Embedding` indices; (8) an external-consumer install test using only the
public API. Common acceptance: new test passing, full CPU suite (31 tests)
green, limitations declared. Open an issue before starting so work is not
duplicated. See [../CONTRIBUTING.en.md](../CONTRIBUTING.en.md).
