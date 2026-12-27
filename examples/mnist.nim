## MNIST com torchnim: MLP 784 -> 128 -> 10, float32, Adam, DataLoader,
## CrossEntropy — e no fim salva os pesos, recarrega num modelo novo e
## confere que a acurácia é a mesma.
##
## Uso: nim c -r -d:release examples/mnist.nim [--epochs N] [--limit N]
## Baixa o MNIST (mirror público do PyTorch) para examples/data/mnist/
## na primeira vez, via curl + gzip do sistema.
import std/[os, osproc, random, strformat]
import ../src/torchnim

const BaseUrl* = "https://ossci-datasets.s3.amazonaws.com/mnist/"
const Files* = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
               "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]

proc ensureData*(dir: string) =
  createDir(dir)
  for f in Files:
    if not fileExists(dir / f):
      echo "baixando ", f, ".gz ..."
      let cmd = &"curl -fsSL {BaseUrl}{f}.gz -o {dir / f}.gz && " &
                &"gzip -df {dir / f}.gz"
      doAssert execCmd(cmd) == 0, "falha ao baixar " & f

proc readU32BE(buf: string, pos: int): int =
  (ord(buf[pos]) shl 24) or (ord(buf[pos + 1]) shl 16) or
  (ord(buf[pos + 2]) shl 8) or ord(buf[pos + 3])

proc loadImages*(path: string, limit: int): Tensor[float32] =
  let buf = readFile(path)
  doAssert readU32BE(buf, 0) == 2051
  let count = min(readU32BE(buf, 4), limit)
  let rows = readU32BE(buf, 8)
  let cols = readU32BE(buf, 12)
  var data = newSeq[float32](count * rows * cols)
  for i in 0 ..< data.len:
    data[i] = float32(ord(buf[16 + i])) / 255.0'f32
  tensor(data, @[count, rows * cols])

proc loadLabels*(path: string, limit: int): seq[int] =
  let buf = readFile(path)
  doAssert readU32BE(buf, 0) == 2049
  let count = min(readU32BE(buf, 4), limit)
  result = newSeq[int](count)
  for i in 0 ..< count:
    result[i] = ord(buf[8 + i])

type Mlp = object
  fc1, fc2: Linear[float32]

proc initMlp(rng: var Rand): Mlp =
  Mlp(fc1: initLinear[float32](784, 128, rng),
      fc2: initLinear[float32](128, 10, rng))

proc forward(m: Mlp, x: Tensor[float32]): Tensor[float32] =
  m.fc2.forward(relu(m.fc1.forward(x)))

proc parameters(m: Mlp): seq[Tensor[float32]] =
  m.fc1.parameters & m.fc2.parameters

proc stateDict(m: Mlp): seq[(string, Tensor[float32])] =
  @[("fc1.weight", m.fc1.weight), ("fc1.bias", m.fc1.bias),
    ("fc2.weight", m.fc2.weight), ("fc2.bias", m.fc2.bias)]

proc accuracy(m: Mlp, x: Tensor[float32], y: seq[int]): float64 =
  var correct = 0
  var start = 0
  while start < y.len:
    let stop = min(start + 1000, y.len)
    var idx = newSeq[int](stop - start)
    for i in 0 ..< idx.len: idx[i] = start + i
    let pred = argmax(m.forward(indexSelect(x, 0, idx)), dim = 1)
    for i, p in pred:
      if p == y[start + i]: inc correct
    start = stop
  correct.float64 / y.len.float64

when isMainModule:
  import std/[parseopt, strutils, times]
  var epochs = 5
  var limit = int.high
  var p = initOptParser()
  for kind, key, val in p.getopt():
    if kind == cmdLongOption:
      case key
      of "epochs": epochs = parseInt(val)
      of "limit": limit = parseInt(val)
      else: discard
  let dataDir = currentSourcePath().parentDir / "data" / "mnist"
  ensureData(dataDir)
  let trainX = loadImages(dataDir / Files[0], limit)
  let trainY = loadLabels(dataDir / Files[1], limit)
  let testX = loadImages(dataDir / Files[2], int.high)
  let testY = loadLabels(dataDir / Files[3], int.high)
  echo &"treino {trainY.len} imagens, teste {testY.len} imagens"

  var rng = initRand(42)
  var model = initMlp(rng)
  var opt = initAdam(model.parameters, lr = 1e-3)
  var loader = initDataLoader(trainX, trainY, batchSize = 128,
                              shuffle = true, seed = 42)
  for epoch in 1 .. epochs:
    let t0 = cpuTime()
    var lossSum = 0.0
    var correct = 0
    var seen = 0
    for batch in loader.batches:
      opt.zeroGrad()
      let logits = model.forward(batch.x)
      let loss = crossEntropyLoss(logits, batch.y)
      loss.backward()
      opt.step()
      lossSum += float64(loss.item) * batch.y.len.float64
      let pred = argmax(logits, dim = 1)
      for i, pr in pred:
        if pr == batch.y[i]: inc correct
      seen += batch.y.len
    let acc = model.accuracy(testX, testY)
    echo &"epoch {epoch}: loss {lossSum / seen.float64:.4f}  " &
         &"treino {100.0 * correct.float64 / seen.float64:.2f}%  " &
         &"teste {100.0 * acc:.2f}%  ({cpuTime() - t0:.1f}s)"

  let weightsPath = dataDir / "mnist-mlp.bin"
  saveStateDict(weightsPath, model.stateDict)
  var fresh = initMlp(rng)
  loadStateDict(weightsPath, fresh.stateDict)
  let accBefore = model.accuracy(testX, testY)
  let accAfter = fresh.accuracy(testX, testY)
  echo &"pesos salvos em {weightsPath}"
  echo &"acurácia antes/depois de recarregar: " &
       &"{100.0 * accBefore:.2f}% / {100.0 * accAfter:.2f}%"
  doAssert accBefore == accAfter
