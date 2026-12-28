## O que muda / What changes

(Resumo curto: o que entra, o que corrige, o que ficou de fora.)

## Testes / Tests

Suíte CPU (cole as contagens):

```text
tests/test_torchnim.nim:    __/15
tests/test_nn.nim:          __/11
tests/test_transformer.nim: __/5
```

- [ ] Teste novo incluído (falha antes, passa depois) / New test included
- [ ] Gradcheck incluído, se há gradiente novo / Gradcheck included if new gradients
- [ ] Sem dependência nova e sem Python novo / No new dependencies, no new Python
- [ ] README atualizado, se comportamento/API mudou / README updated if behavior/API changed
- [ ] Limitações declaradas (CPU/GPU, float32/64, shapes) / Limitations declared

## Números, se houver / Numbers, if any

(Máquina, dataset, tamanho e comando exato. Sem perímetro, sem número.)
