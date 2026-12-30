## Mini IA especialista do torchnim (opt-in, fora do `import torchnim`).
##
## Ela entende somente deste programa: le a forma medida do matmul
## (m, k, n, lote, contiguidade, tamanho do elemento, nucleos) e
## ajusta parametros de execucao dentro de limite com numero:
## caminho sugerido, threads e bloco de linhas. Nao conversa, nao
## sabe do mundo e NAO toca nos kernels ja provados: e sugestao
## para quem chama decidir; importar este modulo e opcional e o
## comportamento padrao do torchnim nao muda em nada.
##
## Pesos ternarios -1/0/+1 (1,58 bit, estilo BitNet), empacotados
## 5 por byte; leitura por soma/subtracao. Aprende com o tempo
## medido: `aprender` reforca o caminho que foi mais rapido.

import std/[math, os, strutils, times]

type
  FormaMatmul* = object
    ## Medidas internas de uma chamada de matmul.
    m*, k*, n*: int
    lote*: int            ## produto das dims de lote (1 = 2D)
    contiguo*: bool
    bytesElemento*: int   ## 4 = float32, 8 = float64
    nucleos*: int         ## nucleos de CPU disponiveis

  CaminhoMatmul* = enum
    cmSimples, cmParalelo, cmGemmBlocos

  AjusteTorchnim* = object
    caminho*: CaminhoMatmul
    threads*: int         ## 1..16, nunca acima dos nucleos
    blocoLinhas*: int     ## 16..512 linhas por bloco
    confianca*: float     ## 0..1

const
  NumEntradas = 6
  NumSaidas = 3

type MiniIaTorchnim* = object
  pesos*: array[NumSaidas, array[NumEntradas, int]]
  vies*: array[NumSaidas, float]
  caminhoLog*: string  ## "" = sem log; ver miniIaComLog

proc empacotarTernario*(pesos: openArray[int]): seq[byte] =
  ## Pesos -1/0/+1 empacotados 5 por byte, base 3 (3^5=243<256).
  var i = 0
  while i < pesos.len:
    var valor = 0
    var potencia = 1
    for j in 0 ..< 5:
      if i + j < pesos.len:
        valor += (clamp(pesos[i + j], -1, 1) + 1) * potencia
      potencia *= 3
    result.add(byte(valor))
    i += 5

proc desempacotarTernario*(bytes: openArray[byte],
                           quantidade: int): seq[int] =
  for b in bytes:
    var valor = int(b)
    for _ in 0 ..< 5:
      if result.len >= quantidade: return
      result.add(valor mod 3 - 1)
      valor = valor div 3

proc miniIaPadrao*(): MiniIaTorchnim =
  ## Especialista: matriz pequena nao paga thread; trabalho grande
  ## e contiguo pede GEMM em blocos; lote pede paralelo por lote.
  result.pesos = [
    [-1, -1, -1, 0, 0, 0],  # simples
    [0, 0, 1, 1, 0, 1],     # paralelo
    [1, 1, 1, 0, 0, 0],     # GEMM em blocos
  ]
  result.vies = [0.9, -0.8, -0.9]
  # Biblioteca: nao escreve arquivo sozinha; quem usa
  # pede com miniIaComLog(caminho) ou caminhoLog=.
  result.caminhoLog = ""

proc entradas(f: FormaMatmul): array[NumEntradas, float] =
  let trabalho = max(1, f.m).float * max(1, f.k).float *
                 max(1, f.n).float * max(1, f.lote).float
  result[0] = clamp(ln(trabalho) / ln(1e9), 0.0, 1.0)
  result[1] = clamp(ln(max(1, f.k).float) / ln(4096.0), 0.0, 1.0)
  result[2] = clamp(ln(max(1, f.m).float) / ln(4096.0), 0.0, 1.0)
  result[3] = clamp(ln(max(1, f.lote).float) / ln(1024.0), 0.0, 1.0)
  result[4] = if f.contiguo: 1.0 else: 0.0
  result[5] = clamp(max(1, f.nucleos).float / 16.0, 0.0, 1.0)

proc pontuar(ia: MiniIaTorchnim,
             x: array[NumEntradas, float]): array[NumSaidas, float] =
  for s in 0 ..< NumSaidas:
    var soma = ia.vies[s]
    for i in 0 ..< NumEntradas:
      case ia.pesos[s][i]
      of 1: soma += x[i]
      of -1: soma -= x[i]
      else: discard
    result[s] = soma

proc ajustar*(ia: MiniIaTorchnim, f: FormaMatmul): AjusteTorchnim =
  let escores = pontuar(ia, entradas(f))
  var melhor = 0
  for s in 1 ..< NumSaidas:
    if escores[s] > escores[melhor]: melhor = s
  result.caminho = CaminhoMatmul(melhor)
  let tetoThreads = clamp(max(1, f.nucleos), 1, 16)
  result.threads = case result.caminho
    of cmSimples: 1
    of cmParalelo: tetoThreads
    of cmGemmBlocos: max(1, tetoThreads div 2)
  # Bloco: mira ~256 KiB de trabalho por bloco, entre 16 e 512.
  let bytesPorLinha = max(1, f.k * max(1, f.bytesElemento))
  result.blocoLinhas = clamp(262144 div bytesPorLinha, 16, 512)
  var somaExp = 0.0
  for s in 0 ..< NumSaidas: somaExp += exp(escores[s] - escores[melhor])
  result.confianca = 1.0 / somaExp

proc ajustar*(f: FormaMatmul): AjusteTorchnim =
  ajustar(miniIaPadrao(), f)

# ------------------------------------------------------------------
# Log persistente: a mini IA nao perde o que coletou ao reiniciar,
# e IA/programador le depois o que ela aprendeu, linha a linha:
#   ts=<epoch> entradas=<csv> ajuste=<saida> resultado=bom|ruim
#   pesos=<hex ternario empacotado, 5 pesos por byte>
# Sem segredo nem dado pessoal: so medidas internas normalizadas.
# ------------------------------------------------------------------

proc pesosHex(ia: MiniIaTorchnim): string =
  var planos: seq[int]
  for s in 0 ..< NumSaidas:
    for i in 0 ..< NumEntradas: planos.add(ia.pesos[s][i])
  for b in empacotarTernario(planos): result.add(toHex(int(b), 2))

proc registrarLog(ia: MiniIaTorchnim, x: array[NumEntradas, float],
                  ajuste: string, funcionou: bool) =
  if ia.caminhoLog.len == 0: return
  var csv: seq[string]
  for v in x: csv.add(v.formatFloat(ffDecimal, 3))
  let linha = "ts=" & $int(epochTime()) &
    " entradas=" & csv.join(",") &
    " ajuste=" & ajuste &
    " resultado=" & (if funcionou: "bom" else: "ruim") &
    " pesos=" & pesosHex(ia) & "\n"
  try:
    let dir = parentDir(ia.caminhoLog)
    if dir.len > 0: createDir(dir)
    var f: File
    if open(f, ia.caminhoLog, fmAppend):
      f.write(linha)
      f.close()
  except IOError, OSError:
    discard  # log nunca derruba o programa

proc carregarLog*(ia: var MiniIaTorchnim, caminho: string): bool =
  ## Retoma os pesos da ultima linha valida do log. Ausente ou
  ## corrompido = mantem os pesos atuais, sem crash.
  if caminho.len == 0 or not fileExists(caminho): return false
  let esperado = (NumSaidas * NumEntradas + 4) div 5
  var ultima = ""
  try:
    for linha in lines(caminho):
      let pos = linha.find("pesos=")
      if pos < 0: continue
      let hex = linha[pos + 6 .. ^1].strip()
      if hex.len != esperado * 2: continue
      var valido = true
      for c in hex:
        if c notin HexDigits: valido = false
      if valido: ultima = hex
  except IOError, OSError:
    return false
  if ultima.len == 0: return false
  var bytes: seq[byte]
  for i in countup(0, ultima.len - 2, 2):
    let b = parseHexInt(ultima[i .. i + 1])
    if b > 242: return false  # byte ternario valido e 0..242
    bytes.add(byte(b))
  let planos = desempacotarTernario(bytes, NumSaidas * NumEntradas)
  var n = 0
  for s in 0 ..< NumSaidas:
    for i in 0 ..< NumEntradas:
      ia.pesos[s][i] = planos[n]
      inc n
  ia.caminhoLog = caminho
  true

proc miniIaComLog*(caminho = "mini_ia.log"): MiniIaTorchnim =
  ## Padrao + log: retoma o aprendizado gravado e segue gravando
  ## cada `aprender` no mesmo arquivo.
  result = miniIaPadrao()
  discard carregarLog(result, caminho)
  result.caminhoLog = caminho

proc zerarLog*(caminho = "mini_ia.log") =
  ## Apaga o log: proxima abertura volta aos pesos iniciais.
  try:
    if fileExists(caminho): removeFile(caminho)
  except OSError:
    discard

proc aprender*(ia: var MiniIaTorchnim, f: FormaMatmul,
               caminho: CaminhoMatmul, foiMaisRapido: bool) =
  ## Tempo medido vira aprendizado ternario no caminho usado.
  let x = entradas(f)
  let s = ord(caminho)
  for i in 0 ..< NumEntradas:
    let sinal = if x[i] >= 0.5: 1 else: -1
    let passo = if foiMaisRapido: sinal else: -sinal
    ia.pesos[s][i] = clamp(ia.pesos[s][i] + passo, -1, 1)
  registrarLog(ia, x, $caminho, foiMaisRapido)
