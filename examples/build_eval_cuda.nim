## Rede avaliadora de builds (torchnim CUDA): prevê log1p(DPS),
## log1p(EHP) e sobrevivência a partir das features exportadas por
## colab/export_builds_rotuladas.nim (dataset BEVAL1).
##
## Build (Kaggle/Colab T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:build_eval_cuda \
##     examples/build_eval_cuda.nim
##   LD_LIBRARY_PATH=.:/usr/local/nvidia/lib64 ./build_eval_cuda \
##     --data builds-rotuladas.bin --epochs 3000 \
##     --out build_eval_pesos.tnim
##
## Imprime erro relativo mediano de DPS e Spearman no holdout,
## EHP/sobrevivência quando há rótulo, e builds/s inferindo lote
## de 65536 na GPU. Sem GPU: skip limpo, exit 0.

import std/[algorithm, math, os, parseopt, random, strformat, strutils, times]
import torchnim

var dataPath, outPath = ""
var epochs = 3000
var p = initOptParser()
while true:
  p.next()
  case p.kind
  of cmdEnd: break
  of cmdLongOption, cmdShortOption:
    case p.key
    of "data": dataPath = p.val
    of "out": outPath = p.val
    of "epochs": epochs = parseInt(p.val)
    else: discard
  of cmdArgument:
    if dataPath.len == 0: dataPath = p.key

if dataPath.len == 0:
  echo "uso: build_eval_cuda --data builds-rotuladas.bin " &
       "[--epochs N] [--out pesos.tnim]"
  quit(1)
if not cudaAvailable():
  echo "CUDA não disponível nesta máquina; nada a fazer."
  quit(0)

let raw = readFile(dataPath)
doAssert raw.len > 22 and raw[0 ..< 6] == "BEVAL1",
  "dataset inválido (magic BEVAL1 esperado)"
var pos = 6
proc readI32(): int =
  var v: int32
  copyMem(addr v, unsafeAddr raw[pos], 4)
  pos += 4
  int(v)
let version = readI32()
doAssert version == 1, &"versão BEVAL {version} não suportada"
let n = readI32(); let dim = readI32(); let nHold = readI32()
proc readF32s(count: int): seq[float32] =
  result = newSeq[float32](count)
  if count > 0:
    copyMem(addr result[0], unsafeAddr raw[pos], count * 4)
  pos += count * 4
let xAll = readF32s(n * dim)
let yAll = readF32s(n * 3)
let maskAll = readF32s(n * 3)
var isHold = newSeq[bool](n)
for i in 0 ..< n: isHold[i] = raw[pos + i] != '\0'
echo &"dataset: n={n} dim={dim} holdout={nHold} treino={n - nHold}"

var xTr, yTr, mTr, xHo, yHo, mHo: seq[float32]
for i in 0 ..< n:
  if isHold[i]:
    xHo.add xAll[i * dim ..< (i + 1) * dim]
    yHo.add yAll[i * 3 ..< i * 3 + 3]
    mHo.add maskAll[i * 3 ..< i * 3 + 3]
  else:
    xTr.add xAll[i * dim ..< (i + 1) * dim]
    yTr.add yAll[i * 3 ..< i * 3 + 3]
    mTr.add maskAll[i * 3 ..< i * 3 + 3]
let nTr = n - nHold

let x = tensor(xTr, @[nTr, dim]).cuda()
let y = tensor(yTr, @[nTr, 3]).cuda()
let mask = tensor(mTr, @[nTr, 3]).cuda()
let maskSum = block:
  var s = 0.0
  for v in mTr: s += v.float
  s

# Ensemble de 5 seeds + weight decay forte + cosine: dataset pequeno
# overfita facil; media de redes reduz variancia da previsao.
type Net = object
  l1, l2, l3: Linear[float32]
proc forwardNet(net: var Net, xv: Tensor[float32]): Tensor[float32] =
  forward(net.l3, gelu(forward(net.l2, gelu(forward(net.l1, xv)))))
var nets: seq[Net]
let t0 = cpuTime()
for seedIdx in 0 ..< 5:
  var rng = initRand(20261227 + seedIdx * 7919)
  var net = Net(l1: initLinear[float32](dim, 96, rng),
                l2: initLinear[float32](96, 96, rng),
                l3: initLinear[float32](96, 3, rng))
  for l in [addr net.l1, addr net.l2, addr net.l3]:
    l.weight = l.weight.cuda(); l.bias = l.bias.cuda()
  let params = parameters(net.l1) & parameters(net.l2) & parameters(net.l3)
  var opt = initAdamW(params, lr = 0.003, weightDecay = 0.05)
  for epoch in 0 ..< epochs:
    opt.lr = 0.0003 + 0.0027 * 0.5 * (1 + cos(PI * epoch.float / epochs.float))
    let pred = forwardNet(net, x)
    let diff = (pred - y) * mask
    let loss = (diff * diff).sum() / maskSum
    zeroGrad(params)
    loss.backward()
    opt.step()
    if seedIdx == 0 and (epoch mod 500 == 0 or epoch == epochs - 1):
      echo &"  epoch {epoch}: loss {loss.item:.5f}"
  nets.add net
echo &"treino: ensemble 5x {epochs} epochs em {cpuTime() - t0:.2f}s"
proc forwardAll(xv: Tensor[float32]): Tensor[float32] =
  result = forwardNet(nets[0], xv)
  for i in 1 ..< nets.len: result = result + forwardNet(nets[i], xv)
  result = result / nets.len.float32

# Holdout na CPU a partir das previsões da GPU
let predHo = forwardAll(tensor(xHo, @[nHold, dim]).cuda()).cpu().data
proc median(v: seq[float]): float =
  if v.len == 0: return -1
  var s = v.sorted
  s[s.len div 2]
proc ranks(v: seq[float]): seq[float] =
  var order = newSeq[int](v.len)
  for i in 0 ..< v.len: order[i] = i
  order.sort(proc(a, b: int): int = cmp(v[a], v[b]))
  result = newSeq[float](v.len)
  var i = 0
  while i < v.len:
    var j = i
    while j + 1 < v.len and v[order[j + 1]] == v[order[i]]: inc j
    let r = (i + j).float / 2 + 1
    for k in i .. j: result[order[k]] = r
    i = j + 1
proc spearman(a, b: seq[float]): float =
  if a.len < 3: return -1
  let ra = ranks(a); let rb = ranks(b)
  var ma, mb = 0.0
  for i in 0 ..< a.len: ma += ra[i]; mb += rb[i]
  ma /= a.len.float; mb /= b.len.float
  var num, da, db = 0.0
  for i in 0 ..< a.len:
    num += (ra[i] - ma) * (rb[i] - mb)
    da += (ra[i] - ma) ^ 2; db += (rb[i] - mb) ^ 2
  if da == 0 or db == 0: -1 else: num / sqrt(da * db)

for (col, nome) in [(0, "DPS"), (1, "EHP")]:
  var relErr, predV, realV: seq[float]
  for i in 0 ..< nHold:
    if mHo[i * 3 + col] > 0:
      let real = exp(yHo[i * 3 + col].float) - 1
      let pred = exp(predHo[i * 3 + col].float) - 1
      if real > 0:
        relErr.add abs(pred - real) / real
        predV.add pred; realV.add real
  if relErr.len > 0:
    echo &"HOLDOUT_{nome} n={relErr.len} " &
         &"erro_rel_mediano={median(relErr) * 100:.1f}% " &
         &"spearman={spearman(predV, realV):.3f}"
  else:
    echo &"HOLDOUT_{nome} sem rótulo no holdout"
var survErr: seq[float]
for i in 0 ..< nHold:
  if mHo[i * 3 + 2] > 0:
    survErr.add abs(predHo[i * 3 + 2].float - yHo[i * 3 + 2].float)
if survErr.len > 0:
  echo &"HOLDOUT_SOBREVIVENCIA n={survErr.len} " &
       &"erro_abs_mediano={median(survErr) * 100:.1f}pp"

# Benchmark: inferência em lote grande na GPU
let batch = 8192
var xb = newSeq[float32](batch * dim)
for i in 0 ..< batch:
  let src = i mod n
  for j in 0 ..< dim: xb[i * dim + j] = xAll[src * dim + j]
let xBig = tensor(xb, @[batch, dim]).cuda()
discard forwardAll(xBig).cpu().data  # aquecimento
let tb = cpuTime()
let reps = 20
var sink = 0.0
for _ in 0 ..< reps:
  sink += forwardAll(xBig).cpu().data[0].float
let dt = cpuTime() - tb
echo &"INFERENCIA lote={batch} reps={reps} " &
     &"builds_por_s={batch.float * reps.float / dt:.0f} (sink={sink:.3f})"

if outPath.len > 0:
  var sd: seq[(string, Tensor[float32])]
  for i, net in nets:
    sd.add (&"net{i}.l1.weight", net.l1.weight.cpu())
    sd.add (&"net{i}.l1.bias", net.l1.bias.cpu())
    sd.add (&"net{i}.l2.weight", net.l2.weight.cpu())
    sd.add (&"net{i}.l2.bias", net.l2.bias.cpu())
    sd.add (&"net{i}.l3.weight", net.l3.weight.cpu())
    sd.add (&"net{i}.l3.bias", net.l3.bias.cpu())
  saveStateDict(outPath, sd)
  echo &"pesos salvos: {outPath} ({getFileSize(outPath)} bytes)"
