# Treino offline das mini IAs a partir de logs

O objetivo é transformar **uma operação medida, uma ação realmente
executada e seu resultado** em um exemplo supervisionado.
Esta ferramenta é independente dos kernels TorchNim: Nim puro, CPU,
sem serviço externo. Um candidato separado por projeto, com um neurônio
logístico de pesos ternários (-1/0/+1) por ação e viés de ponto flutuante.
A saída prevê sucesso observado da ação; não prova que a ação é a melhor
nem substitui regras determinísticas, oráculos e limites de segurança.

## Dados

Aceita o formato existente nas mini IAs:
`ts=<epoch> entradas=<normalizadas> ajuste=<acao> resultado=bom|ruim pesos=<hex>`.
Forneça **um log auditado de um só projeto**, com versão/esquema fixos,
ordem de entradas e ações correspondente ao modelo. O parâmetro
`--verified-labels` confirma que o operador já verificou a procedência
dos rótulos: eles dizem respeito à ação realmente aplicada e ao objetivo
medido. Sem isso não rode o treinamento. Logs antigos podem registrar
a ação apenas sugerida ou resultado sem comparação; não os use como
exemplos rotulados. Logs JSONL só de observações são ignorados, pois
não contêm recompensa verificada. Nunca misture projetos, versões
incompatíveis ou dados privados.

## Execução

```sh
nim c -d:release -o:mini_ia_train_logs tools/mini_ia_train_logs.nim
./mini_ia_train_logs fastjson 5 evLinhaALinha,evBufferInteiro,evBufferComReserva   /caminho/auditado/mini_ia.log novo-candidato.json --verified-labels
nim c -r tests/test_mini_ia_train_logs.nim
```

O comando lê até 16 MiB e 50 mil exemplos rotulados, não altera o
log original e não sobrescreve relatórios. A saída não contém linhas
cruas nem payloads. Entrada corrompida, rótulo desconhecido, dimensões
incompatíveis ou timestamp fora de ordem impede candidato.

## Validação

- Divide cronologicamente ~80% treino e últimos ~20% teste. Não divide
  eventos do mesmo segundo entre treino e teste.
- Exige por ação ao menos 20 exemplos no treino e 8 no teste, com pelo
  menos dois bons e dois ruins em cada partição.
- Treina diretamente pesos ternários; compara no holdout com modelo
  constante por ação calibrado no treino. Log-loss e Brier não podem
  piorar por ação; melhora média mínima de 0,001 em log-loss.
- Se dados/cobertura forem insuficientes ou não houver melhora, devolve
  `model: null` e exit 3. Um candidato elegível contém pesos, vieses,
  ordem das ações e pesos empacotados base 3 (cinco por byte).
  Exit 0 indica apenas candidato, não aprovação para implantação.

A distribuição dos logs pode enviesar quais ações foram observadas.
A avaliação temporal não é uma prova de causalidade nem substitui
um A/B controlado; evite reusar repetidamente o mesmo holdout para
ajustar o modelo. Antes de aplicar, compare em shadow mode e oráculo
independente. O JSON não é escrito no mini_ia.log existente; cada
programa ainda precisa de carregador versionado e controle de rollback.
Não treinar para evasão de controles de terceiros.

Os testes automatizados usam fixtures sintéticas delimitadas para
verificar o algoritmo; não medem qualidade de um modelo de produção.
O exemplo matmul `examples/mini_ia_loop.nim` agora gera somente
observações: a rota sugerida não foi aplicada, então comparar o
kernel padrão com o ingênuo não dá direito a reforçar aquela sugestão.
