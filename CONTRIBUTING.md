# Contribuindo com o torchnim

> English version: [CONTRIBUTING.en.md](CONTRIBUTING.en.md)

Obrigado pelo interesse. O torchnim é um núcleo tipo PyTorch em **Nim puro**
(tensor, autograd, `nn`, transformer, backend CUDA), sem Python e sem
libtorch. Ele está na lista oficial do Nimble:

```bash
nimble install torchnim
```

Contribuições são bem-vindas: correção de bug, teste novo, exemplo,
documentação e recurso pequeno com teste. Este é um projeto pessoal mantido
sem equipe de suporte: issues e PRs são lidos quando possível, **sem prazo
de resposta garantido**. Ao contribuir, você concorda que seu código entra
sob a licença MIT do projeto (arquivo [LICENSE](LICENSE)).

## Antes de começar

- Procure nas [issues](https://github.com/kbelludoo/torchnim/issues) se o
  assunto já existe.
- Para recurso grande ou mudança de API, abra uma issue antes de codar,
  para alinhar o desenho e não perder trabalho.
- Tarefas boas para a primeira contribuição estão em
  [docs/good-first-issues.md](docs/good-first-issues.md).

## Ambiente

Requisitos: Nim >= 2.0 (desenvolvido e testado com Nim 2.4.4). Nenhuma
dependência além da stdlib para a CPU. GPU/CUDA só para os testes e
exemplos CUDA, que fazem skip limpo sem GPU.

```bash
git clone https://github.com/kbelludoo/torchnim.git
cd torchnim
```

## Rodar os testes

Suíte CPU (31 testes: 15 + 11 + 5):

```bash
nim c -r -d:release --mm:orc --path:src tests/test_torchnim.nim
nim c -r -d:release --mm:orc --path:src tests/test_nn.nim
nim c -r -d:release --mm:orc --path:src tests/test_transformer.nim
```

Exemplo rápido:

```bash
nim c -r -d:release --mm:orc --path:src examples/xor.nim
```

Testes CUDA (`tests/test_cuda.nim`, `tests/test_gpt_cuda.nim`,
`tests/test_mega_cuda.nim`) precisam dos kernels compilados com `nvcc`;
o passo a passo está no [README](README.md#backend-cuda--bitlinear-158-bit--gpt-na-gpu).
Sem GPU eles fazem skip limpo com exit 0.

## Regras do código

- **Nim puro.** Nada de Python novo no repositório; a ideia do projeto é
  justamente não depender dele.
- **Zero dependência nova** sem discussão prévia em issue. Hoje a CPU usa
  só a stdlib do Nim.
- **Teste junto.** Recurso novo ou correção de bug vem com teste que falha
  antes e passa depois. Para operação nova com gradiente, inclua
  gradcheck (analítico vs numérico) seguindo o padrão dos testes atuais.
- **Números honestos.** Benchmark ou acurácia no PR precisa dizer máquina,
  dataset, tamanho e comando usado. Resultado sem perímetro não entra.
- **Limitação declarada.** Se algo só funciona em CPU, só float32 ou só
  com shape contíguo, escreva isso no código/README em vez de deixar o
  usuário descobrir pelo erro.
- Estilo: siga o código ao redor (nomes em inglês na API, comentários
  curtos explicando o porquê, não o óbvio).

## Abrir issue

Use os modelos de issue do repositório. Para bug, o mínimo que ajuda:

- versão do torchnim e do Nim (`nim --version`), sistema operacional;
- código Nim mínimo que reproduz;
- o que você esperava e o que aconteceu (erro completo, se houver).

## Abrir PR

1. Faça fork e uma branch a partir da `main`.
2. Um assunto por PR; diff pequeno revisa rápido.
3. Rode a suíte CPU inteira e cole o resultado (contagens) na descrição.
4. Descreva o que muda, por quê, e o que ficou de fora.
5. Se mudar comportamento ou API, atualize o README junto.

A revisão confere: testes passando, gradcheck quando há gradiente novo,
nenhuma dependência ou Python novo, números com perímetro e limitação
declarada. PR que não passa nisso volta com pedido de ajuste, sem drama.

## O que não prometer

O torchnim não é um clone completo do PyTorch e não pretende ser: é o
núcleo que a maior parte do uso toca, crescendo em fases testáveis (ver a
tabela de fases no [README](README.md)). Propostas fora desse rumo podem
ser recusadas mesmo bem feitas; por isso a issue antes do código grande.
