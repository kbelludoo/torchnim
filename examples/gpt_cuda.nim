## GPT minúsculo treinado em Dom Casmurro na GPU (CUDA), tokenização
## por caractere. Mesmo modelo/corpus de examples/gpt.nim (CPU).
##
## Build (ex.: Colab com T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:gpt_cuda examples/gpt_cuda.nim
##   LD_LIBRARY_PATH=.:/usr/lib64-nvidia ./gpt_cuda [--steps 400]
## Baixa o texto para examples/data/ na primeira vez, via curl.
import std/[algorithm, math, os, osproc, parseopt, random, strformat,
            strutils, tables, times, unicode]
import ../src/torchnim
import ../src/torchnim/cuda

const CorpusUrl = "https://www.gutenberg.org/files/55752/55752-0.txt"

proc loadCorpus(path: string): string =
  if not fileExists(path):
    createDir(path.parentDir)
    echo "baixando Dom Casmurro do Project Gutenberg..."
    doAssert execCmd(&"curl -fsSL {CorpusUrl} -o {path}") == 0
  result = readFile(path).replace("\r\n", "\n")
  let startMark = result.find("*** START")
  if startMark >= 0:
    result = result[result.find('\n', startMark) + 1 .. ^1]
  let endMark = result.find("*** END")
  if endMark >= 0:
    result = result[0 ..< endMark]

when isMainModule:
  if not cudaAvailable():
    echo "CUDA não disponível nesta máquina; nada a fazer."
    quit(0)
  var steps = 400
  var batchSize = 32
  let args = commandLineParams()
  var i = 0
  while i < args.len:
    let a = args[i]
    if a.startsWith("--steps="): steps = parseInt(a[8 .. ^1])
    elif a == "--steps" and i + 1 < args.len:
      inc i; steps = parseInt(args[i])
    elif a.startsWith("--batch="): batchSize = parseInt(a[8 .. ^1])
    elif a == "--batch" and i + 1 < args.len:
      inc i; batchSize = parseInt(args[i])
    inc i

  let dataDir = currentSourcePath().parentDir / "data"
  let text = loadCorpus(dataDir / "dom-casmurro.txt")
  let runes = text.toRunes
  var vocabSet: seq[Rune]
  for r in runes:
    if r notin vocabSet:
      vocabSet.add r
  vocabSet.sort(proc (a, b: Rune): int = cmp(int(a), int(b)))
  var stoi = initTable[Rune, int]()
  for i, r in vocabSet:
    stoi[r] = i
  var data = newSeq[int](runes.len)
  for i, r in runes:
    data[i] = stoi[r]
  let splitAt = data.len * 9 div 10
  let trainData = data[0 ..< splitAt]
  let valData = data[splitAt .. ^1]
  echo &"corpus: {data.len} caracteres, vocabulário {vocabSet.len}"

  proc encode(s: string): seq[int] =
    for r in s.toRunes:
      if r in stoi:
        result.add stoi[r]
  proc decode(ids: seq[int]): string =
    for id in ids:
      result.add $vocabSet[id]

  let blockSize = 128
  var rng = initRand(42)
  let modelCpu = initGPT[float32](vocabSet.len, blockSize, nLayer = 4,
                                  nHead = 4, nEmbd = 128, rng)
  var model = modelCpu.cuda()
  echo &"modelo: {model.numParams} parâmetros na GPU " &
       &"(4 camadas, 4 heads, embd 128, contexto {blockSize}, " &
       &"batch {batchSize})"
  # treino GPU: gradiente fica na GPU, sem baixar cada ativação
  setSyncAllGrads(false)

  proc getBatch(source: seq[int]): (seq[seq[int]], seq[seq[int]]) =
    var idx, targets: seq[seq[int]]
    for _ in 0 ..< batchSize:
      let start = rng.rand(source.len - blockSize - 1)
      idx.add source[start ..< start + blockSize]
      targets.add source[start + 1 ..< start + blockSize + 1]
    (idx, targets)

  proc estimateLoss(source: seq[int], batches = 20): float64 =
    var total = 0.0
    for _ in 0 ..< batches:
      let (idx, targets) = getBatch(source)
      let evalLoss = model.loss(idx, targets, rng, training = false)
      total += float64(evalLoss.item)
      freeGraph(evalLoss)
    total / batches.float64

  proc memUsedMiB(): float64 =
    let (freeB, totalB) = devMemInfo()
    float64(totalB - freeB) / (1024.0 * 1024.0)

  echo &"step 0: treino {estimateLoss(trainData):.4f}  " &
       &"validação {estimateLoss(valData):.4f}  " &
       &"(chute uniforme = {ln(vocabSet.len.float64):.4f})"
  var opt = initAdamW(model.parameters, lr = 3e-3, weightDecay = 0.01)
  var trainTime = 0.0
  let t0 = cpuTime()
  for step in 1 .. steps:
    let stepT0 = cpuTime()
    let (idx, targets) = getBatch(trainData)
    opt.zeroGrad()
    let loss = model.loss(idx, targets, rng)
    loss.backward()
    opt.step()
    freeGraph(loss)  # devolve storage/gradDev do loss raiz ao cache
    devSync()
    trainTime += cpuTime() - stepT0
    if step mod 50 == 0 or step == steps:
      echo &"step {step}: treino {estimateLoss(trainData):.4f}  " &
           &"validação {estimateLoss(valData):.4f}  " &
           &"({trainTime / step.float64:.3f}s/step treino, " &
           &"GPU {memUsedMiB():.0f} MiB em uso, " &
           &"cache {devCacheStats().bytes div (1024 * 1024)} MiB)"
  echo &"treino: {steps} steps em {trainTime:.1f}s " &
       &"({trainTime / steps.float64:.3f}s/step), " &
       &"total com avaliação {cpuTime() - t0:.1f}s"

  let prompt = encode("Capitu ")
  var genRng = initRand(123)
  echo "\n--- texto gerado na GPU (temperatura 0.8, top-k 40) ---"
  echo decode(model.generate(prompt, 400, genRng, temperature = 0.8,
                             topK = 40))
  echo "--- fim ---"

  let weightsPath = dataDir / "gpt-dom-casmurro-cuda.bin"
  saveStateDict(weightsPath, model.stateDict)
  echo &"\npesos salvos em {weightsPath}"
