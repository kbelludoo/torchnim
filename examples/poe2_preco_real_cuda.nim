## PriceEstimator com preço REAL (poe.ninja) misturado ao sintético.
##
## Treina só a cabeça de preço (32->64->32->6, loss 2,0*MSE+CE tier,
## Adam/cosine como poe2_nnue_cuda, QAT fake-quant STE na segunda
## metade) com amostras = sintético (treino do p2nn_dataset.bin) +
## real repetido --peso-real vezes (treino do preco-real.bin,
## exportado por colab/export_preco_real.nim). Holdout real (15%)
## nunca entra no treino.
##
## Compara no MESMO holdout real, quantizado int8:
##   ATUAL_REAL  cabeça de preço do --atual (poe2_nnue_qat.poe2nn)
##   NOVA_REAL   cabeça nova treinada mista
## e também NOVA_SINT no holdout sintético (não esquecer o oráculo).
## --out-poe2nn grava candidato v2 preservando item+intent do
## --atual byte a byte, só troca o preço; relê e imprime FILE_*.
##
## Build/uso (Kaggle T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src \
##     -o:poe2_preco_real_cuda examples/poe2_preco_real_cuda.nim
##   LD_LIBRARY_PATH=.:/usr/local/nvidia/lib64 ./poe2_preco_real_cuda \
##     --data p2nn_dataset.bin --real preco-real.bin \
##     --atual poe2_nnue_qat.poe2nn --out-poe2nn candidato.poe2nn
import std/[math, os, parseopt, random, streams, strformat, strutils, times]
import torchnim
import torchnim/cuda

var dataPath, realPath, atualPath, outPoe2nn = ""
var epochs = 130
var pesoReal = 20
var batchSize = 128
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
      of "real": realPath = p.val
      of "atual": atualPath = p.val
      of "out-poe2nn": outPoe2nn = p.val
      of "epochs": epochs = parseInt(p.val)
      of "peso-real": pesoReal = parseInt(p.val)
      of "batch": batchSize = parseInt(p.val)
      else: discard
    else: pending = p.key
  of cmdArgument:
    case pending
    of "data": dataPath = p.key
    of "real": realPath = p.key
    of "atual": atualPath = p.key
    of "out-poe2nn": outPoe2nn = p.key
    of "epochs": epochs = parseInt(p.key)
    of "peso-real": pesoReal = parseInt(p.key)
    of "batch": batchSize = parseInt(p.key)
    else: discard
    pending = ""

if dataPath.len == 0 or realPath.len == 0 or atualPath.len == 0:
  stderr.writeLine("uso: poe2_preco_real_cuda --data p2nn_dataset.bin " &
    "--real preco-real.bin --atual poe2_nnue_qat.poe2nn " &
    "[--out-poe2nn candidato.poe2nn] [--epochs 130] [--peso-real 20]")
  quit(1)
if not cudaAvailable():
  echo "CUDA não disponível nesta máquina; nada a fazer."
  quit(0)

type Dataset = object
  n, split: int
  seed: int64
  x: seq[float32]
  yLogEx: seq[float32]
  yTier, perm: seq[int]

proc loadDataset(path: string): Dataset =
  let fs = newFileStream(path, fmRead)
  doAssert fs != nil, "não abriu " & path
  doAssert fs.readStr(5) == "P2NN1", "magic inválido: " & path
  doAssert fs.readUint32() == 1
  result.n = int(fs.readInt32())
  doAssert int(fs.readInt32()) == 32
  result.seed = fs.readInt64()
  result.split = int(fs.readInt32())
  result.x = newSeq[float32](result.n * 32)
  for i in 0 ..< result.x.len: result.x[i] = fs.readFloat32()
  for i in 0 ..< result.n: discard fs.readFloat32()  # yScore
  for i in 0 ..< result.n: discard fs.readInt32()    # yCls
  result.yLogEx = newSeq[float32](result.n)
  for i in 0 ..< result.n: result.yLogEx[i] = fs.readFloat32()
  result.yTier = newSeq[int](result.n)
  for i in 0 ..< result.n: result.yTier[i] = int(fs.readInt32())
  for i in 0 ..< result.n: discard fs.readInt32()    # permItem
  result.perm = newSeq[int](result.n)
  for i in 0 ..< result.n: result.perm[i] = int(fs.readInt32())
  fs.close()

let sint = loadDataset(dataPath)
let real = loadDataset(realPath)
echo &"sintético: n={sint.n} split={sint.split} | " &
     &"real: n={real.n} split={real.split} holdout={real.n - real.split} " &
     &"peso-real={pesoReal} epochs={epochs}"

# --- quantização (mesma de poe2_nnue_cuda) ---
type QuantLayer = object
  rows, cols: int
  scale: float32
  q: seq[int8]
  b: seq[float32]

proc quantScale(w: openArray[float32]): float32 =
  var amax = 0.0'f32
  for v in w: amax = max(amax, abs(v))
  if amax == 0: return 1e-8'f32
  var bestMse = Inf
  result = amax / 127.0'f32
  var ai = 12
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
  let data = w.data
  let sc = quantScale(data)
  let invSc = 1.0'f32 / sc
  var q = newSeq[float32](data.len)
  for i, v in data:
    q[i] = float32(clamp(int(round(v * invSc)), -127, 127)) * sc
  tensor(q, w.shape).cuda() + (w - detach(w))

proc quantizeLayer(l: Linear[float32]): QuantLayer =
  let inF = l.weight.shape[0]
  let outF = l.weight.shape[1]
  let w = l.weight.data
  result = QuantLayer(rows: outF, cols: inF, scale: quantScale(w),
                      q: newSeq[int8](w.len), b: l.bias.data)
  let invSc = 1.0'f32 / result.scale
  for r in 0 ..< outF:
    for c in 0 ..< inF:
      result.q[r * inF + c] =
        int8(clamp(int(round(w[c * outF + r] * invSc)), -127, 127))

proc forwardQuant(q: QuantLayer, x: openArray[float32],
                  dst: var openArray[float32], useRelu: bool) =
  for r in 0 ..< q.rows:
    let base = r * q.cols
    var acc = 0.0'f32
    for c in 0 ..< q.cols:
      if x[c] != 0.0'f32:
        acc += float32(q.q[base + c]) * x[c]
    let v = acc * q.scale + q.b[r]
    dst[r] = if useRelu and v < 0.0'f32: 0.0'f32 else: v

proc evalQuant(q1, q2, q3: QuantLayer, ds: Dataset,
               idx: seq[int]): tuple[acc, mae: float] =
  var a1 = newSeq[float32](64)
  var a2 = newSeq[float32](32)
  var outV = newSeq[float32](6)
  var ok = 0
  var errSum = 0.0
  for gi in idx:
    forwardQuant(q1, ds.x.toOpenArray(gi * 32, gi * 32 + 31), a1, true)
    forwardQuant(q2, a1, a2, true)
    forwardQuant(q3, a2, outV, false)
    errSum += abs(clamp(float(outV[0]), 0.0, 1.2) -
                  float(ds.yLogEx[gi])) * 6.0
    var best = 0
    for c in 1 ..< 5:
      if outV[1 + c] > outV[1 + best]: best = c
    if best == ds.yTier[gi]: inc ok
  (float(ok) * 100.0 / float(idx.len), errSum / float(idx.len))

# --- cabeça atual do arquivo QAT ---
const HeaderBytes = 4 + 13 * 4
proc layerBytes(rows, cols: int): int = 4 + rows * cols + rows * 4
const ItemBytes = layerBytes(64, 32) + layerBytes(32, 64) +
                  layerBytes(5, 32)
const IntentBytes = layerBytes(128, 2048) + layerBytes(64, 128) +
                    layerBytes(8, 64)
const PriceBytes = layerBytes(64, 32) + layerBytes(32, 64) +
                   layerBytes(6, 32)
const ExpectedBytes = HeaderBytes + ItemBytes + IntentBytes + PriceBytes

proc readQuantLayer(s: Stream, rows, cols: int): QuantLayer =
  result = QuantLayer(rows: rows, cols: cols, scale: s.readFloat32(),
                      q: newSeq[int8](rows * cols),
                      b: newSeq[float32](rows))
  doAssert s.readData(addr result.q[0], result.q.len) == result.q.len
  doAssert s.readData(addr result.b[0], rows * 4) == rows * 4

proc readPriceHead(path: string): tuple[q1, q2, q3: QuantLayer] =
  doAssert getFileSize(path) == ExpectedBytes, "tamanho v2 inválido"
  let s = openFileStream(path, fmRead)
  doAssert s != nil and s.readStr(4) == "P2NN"
  s.setPosition(HeaderBytes + ItemBytes + IntentBytes)
  result.q1 = readQuantLayer(s, 64, 32)
  result.q2 = readQuantLayer(s, 32, 64)
  result.q3 = readQuantLayer(s, 6, 32)
  s.close()

let realVa = real.perm[real.split ..< real.n]
let sintVa = sint.perm[sint.split ..< sint.n]
let atual = readPriceHead(atualPath)
let atualReal = evalQuant(atual.q1, atual.q2, atual.q3, real, realVa)
echo &"ATUAL_REAL val_acc={atualReal.acc:.2f}% " &
     &"val_mae_log={atualReal.mae:.3f} (holdout real {realVa.len})"
let atualSint = evalQuant(atual.q1, atual.q2, atual.q3, sint, sintVa)
echo &"ATUAL_SINT val_acc={atualSint.acc:.2f}% " &
     &"val_mae_log={atualSint.mae:.3f}"

# --- treino misto ---
setSyncAllGrads(false)
# Amostras de treino concatenadas: sintético + real x pesoReal.
# Índice global: < sint.n = sintético; >= sint.n = real (gi-sint.n).
var trainIdx: seq[int]
for i in sint.perm[0 ..< sint.split]: trainIdx.add(i)
for rep in 0 ..< pesoReal:
  for i in real.perm[0 ..< real.split]: trainIdx.add(sint.n + i)
var xMix = sint.x & real.x
var yMix = sint.yLogEx & real.yLogEx
var tierMix = sint.yTier & real.yTier
let xAll = tensor(xMix, @[sint.n + real.n, 32]).cuda()
let yAll = tensor(yMix, @[sint.n + real.n, 1]).cuda()
echo &"treino misto: {trainIdx.len} amostras/epoch " &
     &"(sint {sint.split} + real {real.split}x{pesoReal})"

proc randGauss(rng: var Rand): float32 =
  var u1 = rng.rand(1.0)
  if u1 < 1e-12: u1 = 1e-12
  float32(sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * rng.rand(1.0)))

proc initHe(inF, outF: int, rng: var Rand): Linear[float32] =
  let std = float32(sqrt(2.0 / float(inF)))
  var w = newSeq[float32](inF * outF)
  for r in 0 ..< outF:
    for c in 0 ..< inF:
      w[c * outF + r] = randGauss(rng) * std
  Linear[float32](weight: tensor(w, @[inF, outF], true),
                  bias: zeros[float32](@[outF], true))

var rng = initRand(sint.seed + 19)
var l1 = initHe(32, 64, rng)
var l2 = initHe(64, 32, rng)
var l3 = initHe(32, 6, rng)
for l in [addr l1, addr l2, addr l3]:
  l.weight = l.weight.cudaLeaf()
  l.bias = l.bias.cudaLeaf()
let params = parameters(l1) & parameters(l2) & parameters(l3)
var opt = initAdam(params, lr = 0.0084, weightDecay = 0.0)
var qatOn = false
proc fwdLinear(l: Linear[float32], x: Tensor[float32]): Tensor[float32] =
  if qatOn: matmul(x, fakeQuantSte(l.weight)) + l.bias
  else: forward(l, x)
proc forward(x: Tensor[float32]): Tensor[float32] =
  fwdLinear(l3, relu(fwdLinear(l2, relu(fwdLinear(l1, x)))))

devSync()
let t0 = epochTime()
var lastLoss = 0.0'f32
for ep in 0 ..< epochs:
  qatOn = ep >= epochs div 2
  opt.lr = 0.008 * (0.5 * (1.0 + cos(PI * float(ep) /
                   float(max(1, epochs))))) + 0.0004
  var idx = trainIdx
  for i in countdown(idx.len - 1, 1):
    swap(idx[i], idx[rng.rand(i)])
  var s = 0
  while s < idx.len:
    let e = min(s + batchSize, idx.len)
    let batchIdx = idx[s ..< e]
    var batchCls = newSeq[int](batchIdx.len)
    for k, gi in batchIdx: batchCls[k] = tierMix[gi]
    let outT = forward(indexSelect(xAll, 0, batchIdx))
    var loss = 2.0 * mseLoss(slice(outT, 1, 0, 1),
                             indexSelect(yAll, 0, batchIdx)) +
               crossEntropyLoss(contiguous(slice(outT, 1, 1, 6)),
                                batchCls)
    for l in [l1, l2, l3]:
      loss = loss + 0.5 * 5e-5 * sum(l.weight * l.weight)
    zeroGrad(params)
    loss.backward()
    opt.step()
    lastLoss = loss.item
    freeGraph(loss)
    s = e
  if ep mod 10 == 0 or ep == epochs - 1 or ep == epochs div 2:
    echo &"  price-real epoch {ep}: loss {lastLoss:.4f} " &
         &"lr {opt.lr:.5f}" & (if qatOn: " [QAT]" else: "")
devSync()
echo &"tempo treino: {epochTime() - t0:.2f}s"

let q1 = quantizeLayer(l1)
let q2 = quantizeLayer(l2)
let q3 = quantizeLayer(l3)
let novaReal = evalQuant(q1, q2, q3, real, realVa)
echo &"NOVA_REAL  val_acc={novaReal.acc:.2f}% " &
     &"val_mae_log={novaReal.mae:.3f} (holdout real {realVa.len})"
let novaSint = evalQuant(q1, q2, q3, sint, sintVa)
echo &"NOVA_SINT  val_acc={novaSint.acc:.2f}% " &
     &"val_mae_log={novaSint.mae:.3f}"

if outPoe2nn.len > 0:
  doAssert ExpectedBytes == 281096
  let src = readFile(atualPath)
  doAssert src.len == ExpectedBytes and src[0 ..< 4] == "P2NN"
  var s = openFileStream(outPoe2nn, fmWrite)
  doAssert s != nil
  s.write(src[0 ..< HeaderBytes + ItemBytes + IntentBytes])
  for q in [q1, q2, q3]:
    s.write(q.scale)
    s.writeData(unsafeAddr q.q[0], q.q.len)
    s.writeData(unsafeAddr q.b[0], q.b.len * 4)
  s.close()
  doAssert getFileSize(outPoe2nn) == ExpectedBytes
  echo &"POE2NN escrito: {outPoe2nn} ({ExpectedBytes} bytes, " &
       &"item+intent preservados)"
  let cand = readPriceHead(outPoe2nn)
  doAssert cand.q1.q == q1.q and cand.q2.q == q2.q and
           cand.q3.q == q3.q, "arquivo relido difere do avaliado"
  let fReal = evalQuant(cand.q1, cand.q2, cand.q3, real, realVa)
  echo &"FILE_NOVA_REAL val_acc={fReal.acc:.2f}% " &
       &"val_mae_log={fReal.mae:.3f}"
  doAssert abs(fReal.mae - novaReal.mae) < 0.001
