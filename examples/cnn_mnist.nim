## CNN no MNIST: Conv2d -> ReLU -> MaxPool -> Conv2d -> ReLU -> MaxPool
## -> Linear -> Linear. Prova que a convolução aprende em dado real.
##
## Uso: nim c -r -d:release examples/cnn_mnist.nim [--epochs N] [--limit N]
## Padrão é um subconjunto (6.000 imagens, 2 epochs): o im2col atual é
## ingênuo e uma época completa leva minutos — performance é a fase 4.
import std/[os, parseopt, random, strformat, strutils, times]
import ../src/torchnim
import ./mnist

when isMainModule:
  var epochs = 2
  var limit = 6000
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
  let testX = loadImages(dataDir / Files[2], 2000)
  let testY = loadLabels(dataDir / Files[3], 2000)
  echo &"treino {trainY.len} imagens, teste {testY.len} imagens"

  var rng = initRand(42)
  let conv1 = initConv2d[float32](1, 8, 3, rng, padding = 1)
  let conv2 = initConv2d[float32](8, 16, 3, rng, padding = 1)
  let fc1 = initLinear[float32](16 * 7 * 7, 64, rng)
  let fc2 = initLinear[float32](64, 10, rng)
  proc forward(x: Tensor[float32]): Tensor[float32] =
    var h = reshape(x, @[x.shape[0], 1, 28, 28])
    h = maxPool2d(relu(conv1.forward(h)), 2)
    h = maxPool2d(relu(conv2.forward(h)), 2)
    fc2.forward(relu(fc1.forward(flatten(h))))
  let params = conv1.parameters & conv2.parameters &
               fc1.parameters & fc2.parameters
  var opt = initAdam(params, lr = 1e-3)
  var loader = initDataLoader(trainX, trainY, batchSize = 64,
                              shuffle = true, seed = 42)
  for epoch in 1 .. epochs:
    let t0 = cpuTime()
    var lossSum = 0.0
    var seen = 0
    for batch in loader.batches:
      opt.zeroGrad()
      let loss = crossEntropyLoss(forward(batch.x), batch.y)
      loss.backward()
      opt.step()
      lossSum += float64(loss.item) * batch.y.len.float64
      seen += batch.y.len
    var idx = newSeq[int](testY.len)
    for i in 0 ..< idx.len: idx[i] = i
    let pred = argmax(forward(indexSelect(testX, 0, idx)), dim = 1)
    var correct = 0
    for i, pr in pred:
      if pr == testY[i]: inc correct
    echo &"epoch {epoch}: loss {lossSum / seen.float64:.4f}  " &
         &"teste {100.0 * correct.float64 / testY.len.float64:.2f}%  " &
         &"({cpuTime() - t0:.1f}s)"
