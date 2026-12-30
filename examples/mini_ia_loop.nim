## Exemplo de ligacao (opt-in) da mini IA do torchnim no loop de
## um programa de verdade: medir a forma -> ajustar -> matmul ->
## aprender com o tempo medido.
##
## A biblioteca nao escreve nada sozinha nem muda de comportamento:
## quem liga o log e este programa, ao pedir `miniIaComLog`, e a
## mini IA nao entra no `import torchnim` nem toca nos kernels.
## A sugestao (caminho/threads/bloco) e para quem chama decidir --
## ex.: relancar com OMP_NUM_THREADS=<threads> -- porque nao ha
## API para trocar o caminho do kernel por chamada; este exemplo
## declara isso em vez de fingir que aplicou a sugestao.
##
## Sinal de aprendizado, medido aqui (nada inventado):
##   foiMaisRapido = matmul correto (elemento [0,0] confere com o
##                   calculo ingenuo, tolerancia declarada)
##                   E tempo do torchnim < tempo do matmul
##                   ingenuo em Nim puro, mesmas matrizes.
## Tempo do torchnim: melhor de 5 chamadas; ingenuo: 1 chamada
## (ele e ordens de magnitude mais lento; repetir so gastaria
## tempo). Relogio monotonico, neste processo.
##
## Uso:
##   nim c -r -d:release examples/mini_ia_loop.nim [caminho-do-log]
## Sem argumento o log e `mini_ia.log` na pasta atual; rodar de
## novo retoma os pesos gravados. Apagar o arquivo zera.
import std/[cpuinfo, math, monotimes, os, strformat, times]
import ../src/torchnim
import ../src/torchnim/mini_ia

const Lado = 192  # m = k = n

# Matrizes deterministicas (sem sorteio): valores pequenos e
# variados, para o [0,0] ingenuo ser comparavel sem estourar
# float32.
var dadosA = newSeq[float32](Lado * Lado)
var dadosB = newSeq[float32](Lado * Lado)
for i in 0 ..< Lado * Lado:
  dadosA[i] = float32((i mod 13) - 6) * 0.05'f32
  dadosB[i] = float32((i mod 11) - 5) * 0.05'f32
let a = tensor(dadosA, @[Lado, Lado])
let b = tensor(dadosB, @[Lado, Lado])

let forma = FormaMatmul(m: Lado, k: Lado, n: Lado, lote: 1,
  contiguo: a.isContiguous and b.isContiguous,
  bytesElemento: sizeof(float32), nucleos: countProcessors())

let caminhoLog = if paramCount() >= 1: paramStr(1) else: "mini_ia.log"
var ia = miniIaComLog(caminhoLog)  # retoma pesos, se ja houver log
let ajuste = ajustar(ia, forma)
echo &"forma: {Lado}x{Lado} @ {Lado}x{Lado} float32 " &
     &"contiguo={forma.contiguo} nucleos={forma.nucleos}"
echo &"sugestao: caminho={ajuste.caminho} threads={ajuste.threads} " &
     &"blocoLinhas={ajuste.blocoLinhas} " &
     &"confianca={ajuste.confianca:.2f} " &
     &"(sugestao p/ quem chama; kernel nao muda por chamada)"

# Matmul real do torchnim, melhor de 5.
var melhorMs = Inf
var c: Tensor[float32]
for _ in 1 .. 5:
  let t0 = getMonoTime()
  c = matmul(a, b)
  let ms = float((getMonoTime() - t0).inNanoseconds) / 1e6
  melhorMs = min(melhorMs, ms)
doAssert c.shape == @[Lado, Lado]

# Referencia ingenua em Nim puro, mesmas matrizes: tempo e o
# elemento [0,0] para conferir o resultado.
let t0 = getMonoTime()
var ingenuo00 = 0.0'f64
var somaIngenua = 0.0'f64
for i in 0 ..< Lado:
  for j in 0 ..< Lado:
    var acc = 0.0'f64
    for p in 0 ..< Lado:
      acc += float64(dadosA[i * Lado + p]) *
             float64(dadosB[p * Lado + j])
    if i == 0 and j == 0: ingenuo00 = acc
    somaIngenua += acc
let ingenuoMs = float((getMonoTime() - t0).inNanoseconds) / 1e6

let erro00 = abs(float64(c[0, 0]) - ingenuo00)
let matmulOk = erro00 <= 1e-3 and somaIngenua.classify notin
               {fcNan, fcInf, fcNegInf}
let foiMaisRapido = matmulOk and melhorMs < ingenuoMs
echo &"matmul ok={matmulOk} c[0,0]={float64(c[0, 0]):.6f} " &
     &"ingenuo[0,0]={ingenuo00:.6f} erro={erro00:.2e}"
echo &"tempo torchnim={melhorMs:.2f} ms (melhor de 5)  " &
     &"ingenuo={ingenuoMs:.2f} ms (1 chamada)"
echo &"sinal para aprender: foiMaisRapido={foiMaisRapido}"

# O loop fecha aqui: resultado medido vira aprendizado ternario
# no caminho sugerido e uma linha legivel no log deste programa.
ia.aprender(forma, ajuste.caminho, foiMaisRapido)

# Prova de retomada: nova instancia le o log e volta com os
# mesmos pesos que acabaram de ser gravados.
let retomada = miniIaComLog(caminhoLog)
doAssert retomada.pesos == ia.pesos,
  "pesos retomados do log diferem dos gravados"
doAssert fileExists(caminhoLog)
echo &"log gravado e retomado: {caminhoLog} " &
     &"(pesos iguais apos reabrir)"
if not matmulOk:
  quit("matmul incorreto: [0,0] nao confere com o ingenuo", 1)
