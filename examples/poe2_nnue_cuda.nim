## Treina as cabeças P2NN (ItemScorer + PriceEstimator) do
## poe2-stockfish-ai com o torchnim na GPU, no dataset exportado do
## treinador atual do usuário (colab/export_p2nn_dataset.nim).
##
## Réplica fiel do treinador CPU (src/train_poe2_nnue.nim):
##   ItemScorer     32->64->32->5  loss = 2,5*MSE(score) + CE(classe 4)
##   PriceEstimator 32->64->32->6  loss = 2,0*MSE(logEx/6) + CE(tier 5)
##   Adam betas 0,9/0,999 eps 1e-8, L2 5e-5 só nos pesos (via termo
##   0,5*wd*sum(w^2) na loss), lr cosine 0,008->0,0004, batch 128,
##   split 85/15 e inicialização He gaussiana com a mesma semente e a
##   mesma sequência de RNG do original (perm do item com seed, do
##   preço com seed+19; shuffle de epoch idem). Métricas holdout nas
##   mesmas escalas: MAE item em score*100, MAE preço em log (x6).
## Métricas float32 e pós-quantização int8 (forwardQuant idêntico ao
## original), lado a lado; epochs default 45/65.
##
## QAT (default na segunda metade dos epochs; --qat-epochs N liga nas
## últimas N, --no-qat desliga): fake-quant STE nos pesos das 3
## camadas — forward usa wq=clamp(round(w/escala))*escala via truque
## wq+(w-detach(w)), gradiente passa reto. Escala com clipping ótimo:
## alpha*max|w|/127, alpha em [0,30..1,00] minimizando MSE(w,dequant)
## — max|w| puro deixa outlier mandar no passo (MAE 1,69->19,72).
## Mesma busca no QAT e na quantização final; o formato v2 só guarda
## a escala, então qualquer escala vale. Bias float, como no v2.
##
## --out-poe2nn PATH --intent-from PATH: escreve poe2_nnue.poe2nn v2
## (281096 bytes) com item/price novos e intent copiado byte a byte.
##
## Build (Colab T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:poe2_nnue_cuda \
##     examples/poe2_nnue_cuda.nim
##   LD_LIBRARY_PATH=.:/usr/lib64-nvidia ./poe2_nnue_cuda \
##     --data /content/p2nn_dataset.bin
import std/[math, os, parseopt, random, streams, strformat, strutils, times]
import torchnim
import torchnim/cuda

var dataPath = ""
var itemEpochs = 45
var priceEpochs = 65
var batchSize = 128
var qatEpochs = -1  # -1 = metade dos epochs de cada cabeça
var noQat = false
var outPoe2nn = ""
var intentFrom = ""
var pending = ""
var p = initOptParser(commandLineParams())
while true:
  p.next()
  case p.kind
  of cmdEnd: break
  of cmdLongOption, cmdShortOption:
    if p.val.len > 0:
      case p.key
      of "data": dataPath = p.val
      of "item-epochs": itemEpochs = parseInt(p.val)
      of "price-epochs": priceEpochs = parseInt(p.val)
      of "batch": batchSize = parseInt(p.val)
      of "qat-epochs": qatEpochs = parseInt(p.val)
      of "out-poe2nn": outPoe2nn = p.val
      of "intent-from": intentFrom = p.val
      else: discard
    elif p.key == "no-qat":
      noQat = true
    else:
      pending = p.key
  of cmdArgument:
    case pending
    of "data": dataPath = p.key
    of "item-epochs": itemEpochs = parseInt(p.key)
    of "price-epochs": priceEpochs = parseInt(p.key)
    of "batch": batchSize = parseInt(p.key)
    of "qat-epochs": qatEpochs = parseInt(p.key)
    of "out-poe2nn": outPoe2nn = p.key
    of "intent-from": intentFrom = p.key
    else: discard
    pending = ""

if dataPath.len == 0:
  stderr.writeLine("uso: poe2_nnue_cuda --data p2nn_dataset.bin " &
                   "[--item-epochs 45] [--price-epochs 65] [--batch 128] " &
                   "[--qat-epochs N|--no-qat] " &
                   "[--out-poe2nn PATH --intent-from PATH]")
  quit(1)
if outPoe2nn.len > 0 and intentFrom.len == 0:
  stderr.writeLine("--out-poe2nn exige --intent-from (arquivo v2 atual)")
  quit(1)
if not cudaAvailable():
  echo "CUDA não disponível nesta máquina; nada a fazer."
  quit(0)

# --- leitura do binário P2NN1 ---
let fs = newFileStream(dataPath, fmRead)
doAssert fs.readStr(5) == "P2NN1", "magic inválido"
let version = fs.readUint32()
doAssert version == 1
let n = int(fs.readInt32())
let featDim = int(fs.readInt32())
let seed = fs.readInt64()
let split = int(fs.readInt32())
doAssert featDim == 32
var xData = newSeq[float32](n * featDim)
for i in 0 ..< xData.len: xData[i] = fs.readFloat32()
var yScore = newSeq[float32](n)
for i in 0 ..< n: yScore[i] = fs.readFloat32()
var yCls = newSeq[int](n)
for i in 0 ..< n: yCls[i] = int(fs.readInt32())
var yLogEx = newSeq[float32](n)
for i in 0 ..< n: yLogEx[i] = fs.readFloat32()
var yTier = newSeq[int](n)
for i in 0 ..< n: yTier[i] = int(fs.readInt32())
var permItem = newSeq[int](n)
for i in 0 ..< n: permItem[i] = int(fs.readInt32())
var permPrice = newSeq[int](n)
for i in 0 ..< n: permPrice[i] = int(fs.readInt32())
fs.close()
echo &"dataset: n={n} featDim={featDim} seed={seed} split={split} " &
     &"(treino {split}, validação {n - split})"

setSyncAllGrads(false)
let xAll = tensor(xData, @[n, featDim]).cuda()
let yScoreAll = tensor(yScore, @[n, 1]).cuda()
let yLogAll = tensor(yLogEx, @[n, 1]).cuda()

proc randGauss(rng: var Rand): float32 =
  var u1 = rng.rand(1.0)
  if u1 < 1e-12: u1 = 1e-12
  let u2 = rng.rand(1.0)
  float32(sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2))

proc randPerm(rng: var Rand, m: int): seq[int] =
  result = newSeq[int](m)
  for i in 0 ..< m: result[i] = i
  for i in countdown(m - 1, 1):
    let j = rng.rand(i)
    swap(result[i], result[j])

proc initHe(inF, outF: int, rng: var Rand): Linear[float32] =
  ## Mesma inicialização do treinador: gaussiana std sqrt(2/in), bias 0.
  ## Original guarda W [out,in]; torchnim [in,out] — preenchemos na
  ## mesma ordem de sorteio e transpondo a posição.
  let std = float32(sqrt(2.0 / float(inF)))
  var w = newSeq[float32](inF * outF)
  for r in 0 ..< outF:
    for c in 0 ..< inF:
      w[c * outF + r] = randGauss(rng) * std
  Linear[float32](weight: tensor(w, @[inF, outF], true),
                  bias: zeros[float32](@[outF], true))

type QuantLayer = object
  rows, cols: int
  scale: float32
  q: seq[int8]
  b: seq[float32]

proc quantScale(w: openArray[float32]): float32 =
  ## Escala int8 com clipping ótimo: alpha*max|w|/127, alpha em
  ## [0,30..1,00] passo 0,025 minimizando MSE(w, dequant).
  var amax = 0.0'f32
  for v in w:
    let av = abs(v)
    if av > amax: amax = av
  if amax == 0: return 1e-8'f32
  var bestMse = Inf
  result = amax / 127.0'f32
  var ai = 12  # alpha = ai/40
  while ai <= 40:
    let sc = float32(ai) / 40.0'f32 * amax / 127.0'f32
    let invSc = 1.0'f32 / sc
    var mse = 0.0
    for v in w:
      let dq = float32(clamp(int(round(v * invSc)), -127, 127)) * sc
      let d = float64(v - dq)
      mse += d * d
    if mse < bestMse:
      bestMse = mse
      result = sc
    inc ai

proc fakeQuantSte(w: Tensor[float32]): Tensor[float32] =
  ## QAT: forward quantizado-dequantizado (mesma escala da
  ## quantização final), gradiente reto via STE.
  let data = w.data
  let sc = quantScale(data)
  let invSc = 1.0'f32 / sc
  var q = newSeq[float32](data.len)
  for i, v in data:
    q[i] = float32(clamp(int(round(v * invSc)), -127, 127)) * sc
  let wq = tensor(q, w.shape).cuda()
  wq + (w - detach(w))

proc quantizeLayer(l: Linear[float32]): QuantLayer =
  ## q=clamp(round(w/escala),-127,127), bias float, escala buscada.
  ## Original guarda W [out,in]; torchnim [in,out] — q sai [out,in].
  let inF = l.weight.shape[0]
  let outF = l.weight.shape[1]
  let w = l.weight.data
  result.rows = outF
  result.cols = inF
  let sc = quantScale(w)
  let invSc = 1.0'f32 / sc
  result.scale = sc
  result.q = newSeq[int8](w.len)
  for r in 0 ..< outF:
    for c in 0 ..< inF:
      let qi = int(round(w[c * outF + r] * invSc))
      result.q[r * inF + c] = int8(clamp(qi, -127, 127))
  result.b = l.bias.data

proc forwardQuant(q: QuantLayer, x: openArray[float32],
                  dst: var openArray[float32], useRelu: bool) =
  ## Idêntico ao forwardQuant do treinador.
  for r in 0 ..< q.rows:
    let base = r * q.cols
    var acc = 0.0'f32
    for c in 0 ..< q.cols:
      let xv = x[c]
      if xv != 0.0'f32:
        acc += float32(q.q[base + c]) * xv
    let v = acc * q.scale + q.b[r]
    dst[r] = if useRelu and v < 0.0'f32: 0.0'f32 else: v

proc trainHead(name: string, outDim, nCls: int, regWeight: float64,
               yRegAll: Tensor[float32], yClsAll: seq[int],
               perm: seq[int], epochs: int,
               headSeed: int64): tuple[acc, mae, qacc, qmae, secs: float,
               q1, q2, q3: QuantLayer] =
  var rng = initRand(headSeed)
  discard randPerm(rng, n)  # consome a perm do split, como o original
  var l1 = initHe(featDim, 64, rng)
  var l2 = initHe(64, 32, rng)
  var l3 = initHe(32, outDim, rng)
  for l in [addr l1, addr l2, addr l3]:
    l.weight = l.weight.cudaLeaf()
    l.bias = l.bias.cudaLeaf()
  let params = parameters(l1) & parameters(l2) & parameters(l3)
  var opt = initAdam(params, lr = 0.0084, weightDecay = 0.0)
  let trIdx = perm[0 ..< split]
  let vaIdx = perm[split ..< n]

  let qatStart = if noQat: epochs
                 elif qatEpochs >= 0: max(0, epochs - qatEpochs)
                 else: epochs div 2
  var qatOn = false
  proc fwdLinear(l: Linear[float32],
                 x: Tensor[float32]): Tensor[float32] =
    if qatOn: matmul(x, fakeQuantSte(l.weight)) + l.bias
    else: forward(l, x)
  proc forward(x: Tensor[float32]): Tensor[float32] =
    fwdLinear(l3, relu(fwdLinear(l2, relu(fwdLinear(l1, x)))))

  devSync()
  let t0 = epochTime()
  var lastLoss = 0.0'f32
  for ep in 0 ..< epochs:
    qatOn = ep >= qatStart
    opt.lr = 0.008 * (0.5 * (1.0 + cos(PI * float(ep) /
                     float(max(1, epochs))))) + 0.0004
    let idx = randPerm(rng, trIdx.len)
    var s = 0
    while s < idx.len:
      let e = min(s + batchSize, idx.len)
      var batchIdx = newSeq[int](e - s)
      var batchCls = newSeq[int](e - s)
      for k in s ..< e:
        batchIdx[k - s] = trIdx[idx[k]]
        batchCls[k - s] = yClsAll[trIdx[idx[k]]]
      let xb = indexSelect(xAll, 0, batchIdx)
      let yb = indexSelect(yRegAll, 0, batchIdx)
      let outT = forward(xb)
      let reg = slice(outT, 1, 0, 1)
      let logits = contiguous(slice(outT, 1, 1, outDim))
      var loss = regWeight * mseLoss(reg, yb) +
                 crossEntropyLoss(logits, batchCls)
      # L2 5e-5 só nos pesos, como o adamStep original (g += wd*w)
      for l in [l1, l2, l3]:
        loss = loss + 0.5 * 5e-5 * sum(l.weight * l.weight)
      zeroGrad(params)
      loss.backward()
      opt.step()
      lastLoss = loss.item
      freeGraph(loss)
      s = e
    if ep mod 10 == 0 or ep == epochs - 1 or ep == qatStart:
      echo &"  {name} epoch {ep}: loss {lastLoss:.4f} lr {opt.lr:.5f}" &
           (if qatOn: " [QAT]" else: "")
  devSync()
  result.secs = epochTime() - t0
  qatOn = false  # métrica float sem fake-quant (antes do holdout!)

  # Holdout em blocos, métricas nas escalas do treinador CPU.
  var ok = 0
  var errSum = 0.0
  var s = 0
  while s < vaIdx.len:
    let e = min(s + 512, vaIdx.len)
    let batchIdx = vaIdx[s ..< e]
    let outT = forward(indexSelect(xAll, 0, batchIdx))
    let vals = outT.data
    freeGraph(outT)
    for i in 0 ..< batchIdx.len:
      let gi = batchIdx[i]
      let base = i * outDim
      if name == "item":
        let pred = clamp(float(vals[base]), 0.0, 1.0) * 100.0
        errSum += abs(pred - float(yScore[gi]) * 100.0)
      else:
        errSum += abs(clamp(float(vals[base]), 0.0, 1.2) -
                      float(yLogEx[gi])) * 6.0
      var best = 0
      for c in 1 ..< nCls:
        if vals[base + 1 + c] > vals[base + 1 + best]: best = c
      if best == yClsAll[gi]: inc ok
    s = e
  result.acc = float(ok) * 100.0 / float(vaIdx.len)
  result.mae = errSum / float(vaIdx.len)

  # Holdout quantizado int8, como o treinador CPU mede. Estes q1..q3
  # são os mesmos objetos gravados no --out-poe2nn (result.q*).
  let q1 = quantizeLayer(l1)
  let q2 = quantizeLayer(l2)
  let q3 = quantizeLayer(l3)
  result.q1 = q1
  result.q2 = q2
  result.q3 = q3
  var a1 = newSeq[float32](64)
  var a2 = newSeq[float32](32)
  var outV = newSeq[float32](outDim)
  var qok = 0
  var qerrSum = 0.0
  for gi in vaIdx:
    forwardQuant(q1, xData.toOpenArray(gi * featDim,
                                        gi * featDim + featDim - 1),
                 a1, true)
    forwardQuant(q2, a1, a2, true)
    forwardQuant(q3, a2, outV, false)
    if name == "item":
      let pred = clamp(float(outV[0]), 0.0, 1.0) * 100.0
      qerrSum += abs(pred - float(yScore[gi]) * 100.0)
    else:
      qerrSum += abs(clamp(float(outV[0]), 0.0, 1.2) -
                     float(yLogEx[gi])) * 6.0
    var best = 0
    for c in 1 ..< nCls:
      if outV[1 + c] > outV[1 + best]: best = c
    if best == yClsAll[gi]: inc qok
  result.qacc = float(qok) * 100.0 / float(vaIdx.len)
  result.qmae = qerrSum / float(vaIdx.len)

let item = trainHead("item", 5, 4, 2.5, yScoreAll, yCls, permItem,
                     itemEpochs, seed)
echo &"ITEM  val_acc={item.acc:.2f}% val_mae={item.mae:.2f} " &
     &"tempo={item.secs:.2f}s (CPU ref: 95,05% / 8,11 / ~3,8s)"
echo &"ITEM_QUANT  val_acc={item.qacc:.2f}% val_mae={item.qmae:.2f} " &
     &"(CPU ref quant: 95,05% / 8,11)"
let price = trainHead("price", 6, 5, 2.0, yLogAll, yTier, permPrice,
                      priceEpochs, seed + 19)
echo &"PRICE val_acc={price.acc:.2f}% val_mae_log={price.mae:.3f} " &
     &"tempo={price.secs:.2f}s (CPU ref: 86,29% / 0,841 / ~6,6s)"
echo &"PRICE_QUANT val_acc={price.qacc:.2f}% " &
     &"val_mae_log={price.qmae:.3f} (CPU ref quant: 86,29% / 0,841)"
echo &"TOTAL tempo={item.secs + price.secs:.2f}s"

# --- escrita poe2_nnue.poe2nn v2 (intent copiado byte a byte) ---
proc layerBytes(rows, cols: int): int = 4 + rows * cols + rows * 4

proc writeQuantLayer(s: Stream, q: QuantLayer) =
  s.write(q.scale)
  if q.q.len > 0:
    s.writeData(unsafeAddr q.q[0], q.q.len)
  if q.b.len > 0:
    s.writeData(unsafeAddr q.b[0], q.b.len * 4)

if outPoe2nn.len > 0:
  const HeaderBytes = 4 + 13 * 4
  const ItemBytes = layerBytes(64, 32) + layerBytes(32, 64) +
                    layerBytes(5, 32)
  const IntentBytes = layerBytes(128, 2048) + layerBytes(64, 128) +
                      layerBytes(8, 64)
  const PriceBytes = layerBytes(64, 32) + layerBytes(32, 64) +
                     layerBytes(6, 32)
  const ExpectedBytes = HeaderBytes + ItemBytes + IntentBytes + PriceBytes
  doAssert ExpectedBytes == 281096
  let src = readFile(intentFrom)
  doAssert src.len == ExpectedBytes,
    &"intent-from: {src.len} bytes, esperado {ExpectedBytes}"
  doAssert src[0 ..< 4] == "P2NN", "intent-from: magic inválido"
  let intentSlice = src[HeaderBytes + ItemBytes ..<
                        HeaderBytes + ItemBytes + IntentBytes]
  var s = openFileStream(outPoe2nn, fmWrite)
  doAssert s != nil, "não foi possível criar " & outPoe2nn
  s.write("P2NN")
  const HeaderVals: array[13, uint32] = [
    2'u32, 0'u32, 32, 64, 32, 5, 2048, 128, 64, 8, 64, 32, 6]
  for v in HeaderVals:
    s.write(v)
  writeQuantLayer(s, item.q1)
  writeQuantLayer(s, item.q2)
  writeQuantLayer(s, item.q3)
  s.write(intentSlice)
  writeQuantLayer(s, price.q1)
  writeQuantLayer(s, price.q2)
  writeQuantLayer(s, price.q3)
  s.close()
  let written = getFileSize(outPoe2nn)
  doAssert written == ExpectedBytes, &"escrito {written} bytes"
  echo &"POE2NN escrito: {outPoe2nn} ({written} bytes, intent copiado)"

  # Verificação de ida-e-volta: relê o arquivo do disco e reavalia o
  # holdout quantizado. Tem que bater com ITEM_QUANT/PRICE_QUANT da
  # mesma rodada; se não bater, o arquivo não é o avaliado (ex.:
  # download de rodada anterior) e o programa falha alto.
  proc readQuantLayer(s: Stream, rows, cols: int): QuantLayer =
    result.rows = rows
    result.cols = cols
    result.scale = s.readFloat32()
    result.q = newSeq[int8](rows * cols)
    doAssert s.readData(addr result.q[0], result.q.len) == result.q.len
    result.b = newSeq[float32](rows)
    doAssert s.readData(addr result.b[0], rows * 4) == rows * 4
  proc evalQuantFile(name: string, q1, q2, q3: QuantLayer, outDim,
                     nCls: int, perm, yClsAll: seq[int]):
                     tuple[acc, mae: float] =
    var a1 = newSeq[float32](64)
    var a2 = newSeq[float32](32)
    var outV = newSeq[float32](outDim)
    var ok = 0
    var errSum = 0.0
    let vaIdx = perm[split ..< n]
    for gi in vaIdx:
      forwardQuant(q1, xData.toOpenArray(gi * featDim,
                                          gi * featDim + featDim - 1),
                   a1, true)
      forwardQuant(q2, a1, a2, true)
      forwardQuant(q3, a2, outV, false)
      if name == "item":
        errSum += abs(clamp(float(outV[0]), 0.0, 1.0) * 100.0 -
                      float(yScore[gi]) * 100.0)
      else:
        errSum += abs(clamp(float(outV[0]), 0.0, 1.2) -
                      float(yLogEx[gi])) * 6.0
      var best = 0
      for c in 1 ..< nCls:
        if outV[1 + c] > outV[1 + best]: best = c
      if best == yClsAll[gi]: inc ok
    (float(ok) * 100.0 / float(vaIdx.len),
     errSum / float(vaIdx.len))
  let rs = openFileStream(outPoe2nn, fmRead)
  doAssert rs != nil and rs.readStr(4) == "P2NN"
  rs.setPosition(HeaderBytes)
  let fi1 = readQuantLayer(rs, 64, 32)
  let fi2 = readQuantLayer(rs, 32, 64)
  let fi3 = readQuantLayer(rs, 5, 32)
  rs.setPosition(HeaderBytes + ItemBytes + IntentBytes)
  let fp1 = readQuantLayer(rs, 64, 32)
  let fp2 = readQuantLayer(rs, 32, 64)
  let fp3 = readQuantLayer(rs, 6, 32)
  rs.close()
  # Byte a byte: o relido tem que ser o avaliado.
  for (a, b) in [(fi1, item.q1), (fi2, item.q2), (fi3, item.q3),
                 (fp1, price.q1), (fp2, price.q2), (fp3, price.q3)]:
    doAssert a.scale == b.scale and a.q == b.q and a.b == b.b,
      "arquivo relido difere do quantizado avaliado"
  let fItem = evalQuantFile("item", fi1, fi2, fi3, 5, 4, permItem, yCls)
  let fPrice = evalQuantFile("price", fp1, fp2, fp3, 6, 5, permPrice,
                             yTier)
  echo &"FILE_ITEM_QUANT  val_acc={fItem.acc:.2f}% " &
       &"val_mae={fItem.mae:.2f}"
  echo &"FILE_PRICE_QUANT val_acc={fPrice.acc:.2f}% " &
       &"val_mae_log={fPrice.mae:.3f}"
  doAssert abs(fItem.acc - item.qacc) < 0.01 and
           abs(fItem.mae - item.qmae) < 0.01 and
           abs(fPrice.acc - price.qacc) < 0.01 and
           abs(fPrice.mae - price.qmae) < 0.001,
    "métrica do arquivo difere da métrica quantizada da rodada"
