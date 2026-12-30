# Megakernel: perfil das fases não-matmul + otimização (2026-12-30)

Cópia de trabalho separada de `~/workspace/torchnim-release`
(main 7f5f9c3, WMMA no megakernel). Sem push/release.
Logs Kaggle em `kaggle_out/` (lote 1) e `kaggle_out2/` (lote 2)
— evidência, não fazem parte do diff.

## Arquivos alterados

- `src/torchnim/kernels.cu` (+~510 linhas líquidas): perfil por
  fase, flags de otimização por env, atenção fwd/bwd novas,
  elementwise. (`kernels.cu` da release não mudou durante o
  trabalho; README/tensor.nim mudaram por outra fatia em
  paralelo — não são desta fatia.)
- `examples/mega_prof_bench.cu` (novo): bench sintético
  determinístico (config v1 B32/T128/C128/L4/H4/V95 e `--config
  big` B32/T256/C256/L6/H8), mesma init/seed p/ qualquer
  variante; imprime ms/step, loss0, loss média dos últimos 10,
  checksum dos pesos e, com `TN_MEGA_PROF=1`, ms/step por fase.
  Linka também contra o kernels.cu original (símbolos weak).
- `src/torchnim/mega.nim`: só documentação (comentário).

## Perfil medido (T4, config v1, TN_MEGA_OPT=0, 41,3 ms/step)

| fase | ms/step | % |
|---|---:|---:|
| attn_bwd | 22,99 | 55,7 |
| attn_fwd | 10,33 | 25,0 |
| matmul_bwd | 2,94 | 7,1 |
| matmul_fwd | 1,44 | 3,5 |
| ln_bwd | 0,58 | 1,4 |
| gelu_bwd | 0,52 | 1,3 |
| ln_fwd | 0,37 | 0,9 |
| gelu_fwd | 0,35 | 0,9 |
| bias_grad | 0,35 | 0,9 |
| split_qkv | 0,28 | 0,7 |
| pack_dqkv | 0,26 | 0,6 |
| residual+dx_add | 0,44 | 1,1 |
| resto (embed/ce/adam/zero/merge/scatter/…) | ~0,55 | 1,3 |

Ou seja: dos ~36 ms fora do matmul, ~33 ms são atenção
(fwd+bwd). LN/elementwise/Adam/CE somam ~3,6 ms — não eram o
gargalo. Causa raiz parcial: o stride de linhas da atenção
(`r = warp; r += nwarps`, nwarps=640 múltiplo de T=128) prendia
cada warp num `t` fixo: warp de t=127 fazia 128 iterações de j
por linha, o de t=0 fazia 1 — fase limitada pelo pior warp
(~2x de desequilíbrio). Além disso, dK/dV acumulavam com
atomicAdd global por (linha,j,d) ≈ 67M/camada com contenção,
e cada linha relia K/V inteiros no forward.

## Otimizações (TN_MEGA_OPT bitmask, default 31 = tudo; 0 = original)

- 16 balanceamento causal: índice transposto
  (bh = idx % (B*H), t = idx/(B*H)) no fwd/bwd/dot e nos
  assignments em bloco. Sozinho: 40,6 → 31,0/31,9 ms/step;
  attn_fwd 10,33 → 7,10 e attn_bwd 22,99 → 16,77 ms/step.
- 1 atenção backward com dK/dV em shared por tile de j (bloco =
  bh + fatia de t; flush atômico 1x/elemento/bloco; dot[t]
  pré-computado em scratch morto; `TN_MEGA_SPLITS` força o nº
  de fatias, default automático).
- 2 atenção forward com tile K/V em shared reusado pelos
  8 warps do bloco.
- 4 fast-math `__expf`/`__tanhf` em atenção/CE/GELU.
- 8 elementwise float4 (residual/GELU/dx/zero-grad/Adam),
  chunks de redução 32→256 em biasGrad/dgamma-dbeta,
  split/merge/scatter/pack/embedding warp-por-linha.
- Fallbacks: atenção nova exige HS potência de 2 ≤ 128 (fwd
  também T%8==0); fora disso, caminho original. HS>128 já era
  limitação do original (acc[4]).
- Perfil: `TN_MEGA_PROF=1`, thread 0 mede `clock64()` entre os
  `grid.sync()` de 22 categorias de fase; fora do perfil,
  `PHASE` é só o `grid.sync()` que já existia (bias_grad ganha
  sync extra só no perfil).
- `-DTN_MEGA_MINBLOCKS=1` (launch_bounds 256,1) foi testado e
  é pior (45,4/71,2 ms/step): manter 2. Megakernel: 128 regs,
  spills 1116B stores/3628B loads (original: 440/2268).

## Números antes/depois (T4, mesma sessão, bench 200 steps)

Config v1 (B32/T128/C128/L4/H4/V95), ms/step:

| variante | ms/step | loss tail10 |
|---|---:|---:|
| original intocado | 38,78 | 1,909 |
| OPT=0 (instrumentado) | 40,64 | 1,918 |
| OPT=16 (só balanceamento) | 30,95 / 31,94 | 1,918 / 1,914 |
| OPT=19 (balanceamento+atenção) | 27,14 | 1,912 |
| OPT=15 (tudo sem balanceamento) | 31,25 | 1,927 |
| OPT=31 (tudo, default) | 26,69 | 1,911 |
| OPT=31 + TN_MEGA_SPLITS=8 (150 steps) | 25,56 | 1,946 |

Perfil OPT=31 (27,1 ms/step): attn_bwd 15,41 (56,9%),
attn_fwd 3,76, matmul 4,57, resto ~3,3. Atenção backward
segue o gargalo p/ uma próxima fatia (ex.: flash-bwd em bloco
com Q/dY em shared, warp-por-j).

Config maior (B32/T256/C256/L6/H8, 30 steps): OPT=0 412,7 →
OPT=31 303,9 ms/step (1,36x); OPT=16 sozinho 429,4 (nessa
config o stride antigo já alternava t; ganho vem das outras
flags). Lote 1 (antes do balanceamento): OPT=15 31,1/32,6 vs
original 39,6; big 430,4 → 322,0.

Ruído: houve outliers de clock/sessão (OPT=0 79,4 e OPT=31
51,0 nas primeiras medições do lote 2; repetições consistentes
acima). Fila Kaggle: ~50 min no lote 1, ~35 min no lote 2.
Foram 2 lotes (o 2º p/ validar o balanceamento achado no
perfil do 1º), mesmo kernel privado
kbelludoolord/torchnim-megakernel-perfil-fases-nao-matmul v1/v2.

## Validação

- `test_mega_cuda` OPT=31 e OPT=0: todos [OK] (layout,
  50 steps loss 2,8124 → 1,1360, diagnóstico 1 step v1 e
  maior vs caminho atual, pior tensor 6,00e-03 como antes).
  Tempo no teste: 0,028 vs 0,043 s/step.
- `gpt_mega` 100 steps (Dom Casmurro, mesma sessão):
  OPT=0 0,041 s/step, loss100 2,5345, validação 2,8235;
  OPT=31 0,027 s/step, loss100 2,5146, validação 2,8235.
- Loss do bench comparável entre variantes (loss0 idêntica
  4,5656; tail10 1,91–1,93). Ordem de soma muda (atomics em
  shared, chunks, fast-math): não é bit-idêntico.
- OPT=0 não é bit-idêntico ao original (GELU via helper com a
  mesma fórmula, branches uniformes): 40,6 vs 38,8 ms/step do
  original intocado na mesma sessão — custo da instrumentação/
  branches a conferir; com OPT=31 o ganho líquido é ~1,45x
  sobre o original.
