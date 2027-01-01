## Reduções paralelas CPU (sum/mean) contra oráculo escalar
## independente em float64: total e por eixo, float32/float64,
## formas não quadradas, limite de paralelização (2.097.152
## elementos) dos dois lados, gradiente inicial zero e acumulação
## em backward sucessivo. Gradientes conferidos elemento a
## elemento (erro máximo) e por checksum, com gradiente de cima
## variado (perda ponderada), não só extremos.
import std/[math, unittest]
import ../src/torchnim

const Limite = 2_097_152

proc valor(i: int): float64 =
  ## Padrão determinístico em [-0.75, 0.75], período curto para a
  ## soma de referência ficar bem condicionada mesmo com milhões
  ## de elementos (erro de arredondamento não mascara bug).
  float64((i * 37) mod 97 - 48) / 64.0

proc dados[T](n: int): seq[T] =
  result = newSeq[T](n)
  for i in 0 ..< n: result[i] = T(valor(i))

proc tol[T](escala: float64): float64 =
  ## Tolerância absoluta proporcional à magnitude somada.
  when T is float32: max(1e-4, escala * 2e-6)
  else: max(1e-9, escala * 1e-12)

proc gradTol[T](expected: float64): float64 =
  ## Preserve sensitivity when mean gradients scale as 1/N.
  ## The forward absolute floor (1e-4 for f32) would accept zero
  ## for a gradient near 1e-6 at the parallelization threshold.
  when T is float32: max(1e-12, abs(expected) * 2e-5)
  else: max(1e-15, abs(expected) * 1e-12)

proc confereReducao[T](rows, cols: int) =
  ## Forward total/dim0/dim1 de sum e mean + gradiente ponderado
  ## de cada um, tudo contra o oráculo escalar.
  let n = rows * cols
  let d = dados[T](n)
  # oráculo escalar (float64, ordem sequencial simples)
  var tot = 0.0
  var porCol = newSeq[float64](cols)   # sum dim=0
  var porLin = newSeq[float64](rows)   # sum dim=1
  var magCol = newSeq[float64](cols)
  var magLin = newSeq[float64](rows)
  for r in 0 ..< rows:
    for c in 0 ..< cols:
      let v = float64(d[r * cols + c])
      tot += v
      porCol[c] += v
      porLin[r] += v
      magCol[c] += abs(v)
      magLin[r] += abs(v)
  let magTot = block:
    var m = 0.0
    for v in d: m += abs(float64(v))
    m

  proc confereSaida(saida: Tensor[T], esperado: seq[float64],
                    mags: seq[float64], escala: float64) =
    check saida.numel == esperado.len
    var maxErr = 0.0
    var checksum = 0.0
    var checksumEsp = 0.0
    for i in 0 ..< esperado.len:
      let e = esperado[i] * escala
      maxErr = max(maxErr, abs(float64(saida.data[i]) - e))
      checksum += float64(saida.data[i])
      checksumEsp += e
      check abs(float64(saida.data[i]) - e) <= tol[T](mags[i] * escala)
    check abs(checksum - checksumEsp) <=
      tol[T](magTot * escala) * float64(max(1, esperado.len div 64))

  proc confereGrad(a: Tensor[T], esperado: proc (r, c: int): float64) =
    var maxErr = 0.0
    var checksum = 0.0
    var checksumEsp = 0.0
    var magEsp = 0.0
    var allClose = true
    for r in 0 ..< rows:
      for c in 0 ..< cols:
        let e = esperado(r, c)
        let g = float64(a.grad[r * cols + c])
        let err = abs(g - e)
        if classify(g) in {fcNan, fcInf, fcNegInf} or
            err > gradTol[T](e):
          allClose = false
        maxErr = max(maxErr, err)
        checksum += g
        checksumEsp += e
        magEsp += abs(e)
    if not allClose: checkpoint("erro máximo de gradiente: " & $maxErr)
    check allClose
    check abs(checksum - checksumEsp) <= gradTol[T](magEsp)

  # pesos de cima variados por posição de saída
  proc peso(i: int): float64 = float64((i * 13) mod 7 - 3) / 4.0

  for media in [false, true]:
    # total
    block:
      let a = tensor(d, @[rows, cols], true)
      let esc = if media: 1.0 / float64(n) else: 1.0
      let saida = if media: mean(a) else: sum(a)
      confereSaida(saida, @[tot], @[magTot], esc)
      # gradiente inicial zero (sem zeroGrad prévio): backward
      # ponderado por 2.5 via multiplicação escalar da saída
      sum(saida * T(2.5)).backward()
      confereGrad(a, proc (r, c: int): float64 = 2.5 * esc)
      # acumulação: segundo backward (grafo novo) soma de novo
      let saida2 = if media: mean(a) else: sum(a)
      sum(saida2 * T(2.5)).backward()
      confereGrad(a, proc (r, c: int): float64 = 5.0 * esc)
    # dim = 1 (último eixo)
    block:
      let a = tensor(d, @[rows, cols], true)
      let esc = if media: 1.0 / float64(cols) else: 1.0
      let saida = if media: mean(a, dim = 1) else: sum(a, dim = 1)
      confereSaida(saida, porLin, magLin, esc)
      var w = newSeq[T](rows)
      for r in 0 ..< rows: w[r] = T(peso(r))
      sum(saida * tensor(w, @[rows])).backward()
      confereGrad(a, proc (r, c: int): float64 = peso(r) * esc)
      # acumula sem zerar
      let saida2 = if media: mean(a, dim = 1) else: sum(a, dim = 1)
      sum(saida2 * tensor(w, @[rows])).backward()
      confereGrad(a, proc (r, c: int): float64 = 2.0 * peso(r) * esc)
    # dim = 0 (primeiro eixo)
    block:
      let a = tensor(d, @[rows, cols], true)
      let esc = if media: 1.0 / float64(rows) else: 1.0
      let saida = if media: mean(a, dim = 0) else: sum(a, dim = 0)
      confereSaida(saida, porCol, magCol, esc)
      var w = newSeq[T](cols)
      for c in 0 ..< cols: w[c] = T(peso(c))
      sum(saida * tensor(w, @[cols])).backward()
      confereGrad(a, proc (r, c: int): float64 = peso(c) * esc)
      let saida2 = if media: mean(a, dim = 0) else: sum(a, dim = 0)
      sum(saida2 * tensor(w, @[cols])).backward()
      confereGrad(a, proc (r, c: int): float64 = 2.0 * peso(c) * esc)

suite "reduções CPU: oráculo escalar":
  test "oráculo detecta gradiente mean todo zerado":
    let e = 2.5 / float64(Limite)
    # O controle negativo é pequeno, mas não pode ser aprovado.
    check e > gradTol[float32](e)
    check 2.5 > gradTol[float32](2.5)
    check e > gradTol[float64](e)

  test "formas não quadradas pequenas float32/float64":
    confereReducao[float32](37, 129)
    confereReducao[float64](37, 129)
    confereReducao[float32](129, 37)
    confereReducao[float64](129, 37)
    confereReducao[float32](1, 1000)
    confereReducao[float64](1000, 1)

  test "limite de paralelização: antes, no limite e depois":
    # 2048x1023 = 2.095.104 (antes), 2048x1024 = limite exato,
    # 2047x1025 = 2.098.175 (depois, não quadrada)
    check 2048 * 1023 < Limite
    check 2048 * 1024 == Limite
    check 2047 * 1025 > Limite
    confereReducao[float32](2048, 1023)
    confereReducao[float64](2048, 1023)
    confereReducao[float32](2048, 1024)
    confereReducao[float64](2048, 1024)
    confereReducao[float32](2047, 1025)
    confereReducao[float64](2047, 1025)
    # transposta do caso acima do limite: eixo longo vira dim=0
    confereReducao[float32](1025, 2047)
    confereReducao[float64](1025, 2047)

  test "gradiente pré-preenchido acumula, não sobrescreve":
    # Acima do limite, nos três caminhos (total usa fill quando
    # gradZero; com grad sujo tem de somar sobre o existente).
    for media in [false, true]:
      let rows = 2048
      let cols = 1024
      let a = tensor(dados[float32](rows * cols), @[rows, cols], true)
      zeroGrad(@[a])
      for i in 0 ..< a.grad.len: a.grad[i] = 0.25'f32
      touchGrad(a)
      let esc = if media: 1.0 / float64(rows * cols) else: 1.0
      (if media: mean(a) else: sum(a)).backward()
      var maxErr = 0.0
      for g in a.grad:
        maxErr = max(maxErr, abs(float64(g) - (0.25 + esc)))
      check maxErr <= 1e-6
      # dim=0 e dim=1 sobre o mesmo grad sujo
      (if media: mean(a, dim = 0) else: sum(a, dim = 0)).backward()
      let esc0 = if media: 1.0 / float64(rows) else: 1.0
      maxErr = 0.0
      for g in a.grad:
        maxErr = max(maxErr, abs(float64(g) - (0.25 + esc + esc0)))
      check maxErr <= 1e-6
      (if media: mean(a, dim = 1) else: sum(a, dim = 1)).backward()
      let esc1 = if media: 1.0 / float64(cols) else: 1.0
      maxErr = 0.0
      for g in a.grad:
        maxErr = max(maxErr, abs(float64(g) - (0.25 + esc + esc0 + esc1)))
      check maxErr <= 1e-6

  test "zeroGrad entre backwards zera de verdade (acima do limite)":
    let a = tensor(dados[float64](2048 * 1024), @[2048, 1024], true)
    sum(a).backward()
    zeroGrad(@[a])
    mean(a, dim = 0).backward()
    var maxErr = 0.0
    for g in a.grad:
      maxErr = max(maxErr, abs(g - 1.0 / 2048.0))
    check maxErr <= 1e-12
