# Megakernel: atenção backward warp-por-j (2026-12-30)

Cópia de trabalho `~/workspace/torchnim-attn-bwd`, separada de
`~/workspace/torchnim-release` (main 30056e4, OPT=31). Sem
push/release. Um lote Kaggle único (kernel privado
`kbelludoolord/torchnim-megakernel-perfil-fases-nao-matmul` v3;
fila ~28 min), bench+teste+gpt_mega na mesma sessão T4. Log em
`kaggle_out_attn/` (evidência, fora do diff); gerador do lote em
`kaggle_gen.nim` (embute a cópia local em base64, sem push).

## Arquivos alterados

- `src/torchnim/kernels.cu`: `attnBackwardWarpJ<JJ>` nova, bits
  32/64/128 do `TN_MEGA_OPT`, bucket de perfil `attn_dot`
  (separa a passada de dot[t] da principal — antes somavam no
  mesmo bucket), default `TN_MEGA_OPT` 31 → 63.
- `examples/mega_prof_bench.cu`: nome da fase `attn_dot`.
- `src/torchnim/mega.nim`, `README.md`: só documentação.

## Desenho

Bloco cobre (bh, tile de TT linhas t; TT=32 p/ HS=32, cai p/
caber nos 16 KiB de shared: HS=64→16, HS=128→8). Q/dY/dQ do
tile em shared (stride HS+4 e ordem de tt rotacionada por warp
p/ espalhar bancos), cada warp é dono de JJ colunas j com K/V e
dK/dV em registrador: 1 atomicAdd shared por par (t,j) (só dQ)
contra 2 no caminho por tile de j, nenhum load global por par,
dQ com store comum (tile exclusivo), flush dK/dV atômico global
1x/tile. Tiles pesados (t maior) primeiro no grid-stride.
Bits: 32 = warp-por-j com dot[t] da passada global; 64 = dot[t]
dentro do bloco (1ª passada sobre Q/dY em shared, sem a passada
global nem o grid.sync dela); 128 = 2 j's intercalados por warp
(opt-in). No warp-por-j o dot interno liga sozinho com T ≥ 256
(medido abaixo). `TN_MEGA_SPLITS` força TT (8/16/32) neste
caminho. Fallback: HS não-potência-de-2 ou > 128 segue o
caminho anterior/original, como antes.

## Números (T4, mesma sessão, perfil ligado)

Config v1 (B32/T128/C128/L4/H4), bench 200 steps, ms/step:

| variante | step | attn_bwd | attn_dot | attn total |
|---|---:|---:|---:|---:|
| OPT=31 (antes) | 26,04 | 9,42 | 5,06 | 14,48 (55,6%) |
| OPT=63 warp-por-j | 24,75 | 7,74 | 5,23 | 12,96 (52,4%) |
| OPT=95 dot interno | 25,89 | 14,13 | — | 14,13 |
| OPT=63 TT=16 | 25,60 | 7,91 | 5,56 | 13,47 |
| OPT=31 SPLITS=8 | 25,61 | 7,92 | 5,57 | 13,49 |
| OPT=0 original | 42,06 | 23,31 | — | 23,31 |
| OPT=63 (repetição) | 26,25 | 8,33 | 5,66 | 13,98 |
| OPT=31 (repetição) | 27,80 | 10,22 | 5,51 | 15,74 |

Config maior (B32/T256/C256/L6/H8), bench 30 steps, ms/step:

| variante | step | attn_bwd | attn_dot | attn total |
|---|---:|---:|---:|---:|
| OPT=31 (antes) | 304,7 | 123,6 | 77,4 | 201,0 (66,0%) |
| OPT=63 warp-por-j | 291,5 | 100,0 | 82,1 | 182,0 |
| OPT=95 dot interno | 279,8 | 174,6 | — | 174,6 (62,4%) |
| OPT=223 dot interno + 2j | 267,4 | 161,9 | — | 161,9 (60,5%) |

Leitura: a passada principal cai ~18% (v1) / ~19% (maior) com
warp-por-j; o dot[t] separado é ~35–38% do custo da atenção
backward (5,1 ms v1, 19% do step — era invisível no bucket
único). Dot interno ganha na config maior (attn 182 → 175,
step −4% sobre o 63) e perde na v1 (14,1 vs 13,0): daí o
automático só com T ≥ 256. Default novo (63 + automático)
equivale aos caminhos medidos OPT=63 na v1 e OPT=95 na maior;
o default em si não foi re-medido (só o despacho muda).
2j (128): ganhou na maior com dot interno (attn 175 → 162);
na v1 as medições 159/223 sofreram throttling de clock da
sessão (todas as fases ~1,2–1,7x mais lentas, inclusive
matmul) — inconclusivo, ficou opt-in.

Ruído: repetições no fim da sessão ~6% mais lentas (clock);
a razão 63/31 se manteve (24,75/26,04 e 26,25/27,80).

## Validação

- `test_mega_cuda` verde (todos [OK], rc=0) em OPT=63, 95, 223
  e 31: loss 50 steps 2,8124 → 1,1360 idêntica nas variantes,
  diagnóstico 1 step v1 e maior, pior tensor 6,00e-03 como
  antes; 0,028–0,029 s/step no teste.
- `gpt_mega` 100 steps (Dom Casmurro, mesma sessão): OPT=31
  0,029 s/step, loss100 2,5114, validação 2,8402; OPT=63 0,028,
  2,5284, 2,8340; OPT=95 0,028, 2,5387, 2,8217; OPT=223 0,028,
  2,5791, 2,8244. (Validação inicial 4,4957 em todas; a da
  fatia anterior, 2,8235, era outra sessão.)
- Bench: loss0 idêntica (4,5657 v1 / 4,5761 maior); loss
  tail10 v1 1,91–1,98 entre variantes (ordem de soma dos
  atomics muda; não é bit-idêntico, como já não era).
- Lógica de indexação simulada em Nim contra referência
  ingênua antes do lote (T múltiplo e não-múltiplo do tile,
  HS 32/64/128, JJ 1/2, dot interno/externo): pior diferença
  ~1e-6.

## Ressalvas

- Megakernel segue 128 regs (launch_bounds 256,2, grid 80),
  mas spills sobem: 1300 B stores / 4616 B loads (antes
  1116/3628) — custo de manter os caminhos 31/63/95/2j no
  mesmo binário. OPT=31 nesta sessão (26,0) não regrediu
  contra os 26,7 da fatia anterior.
- Determinismo: dQ acumula com atomicAdd shared entre warps,
  dK/dV com atomicAdd global entre tiles, dot interno com
  atomicAdd shared — ordem de soma não-determinística entre
  execuções, mesma classe do caminho anterior.
- Platô parcial declarado: attn_bwd+dot segue ~52% do step na
  v1 e ~62% na maior. Próximos alvos com número: a passada de
  dot na v1 (5,1 ms, warp-por-linha lendo K/V global) e o
  warpSum/exp por par (2 reduções + exp por (t,j) em todas as
  variantes) — atacar exigiria formulação em matmul/WMMA por
  bh ou cache de p/ds, fora desta fatia.
- Slug novo `torchnim-attn-bwd-warppj` foi criado no Kaggle
  mas `kernels.get` retornou 403 nele; o lote rodou como v3 do
  kernel da fatia anterior.
