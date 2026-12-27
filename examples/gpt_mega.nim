## GPT em Dom Casmurro treinado pelo megakernel persistente:
## 1 launch de CPU executa todos os steps dentro da GPU (amostragem
## do corpus residente, forward, backward, CE e AdamW device-side).
## Validação e geração usam o caminho atual (modelo .cuda()).
##
## Build (ex.: Colab com T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:gpt_mega examples/gpt_mega.nim
##   LD_LIBRARY_PATH=.:/usr/lib64-nvidia ./gpt_mega [--steps 400]
import std/[algorithm, math, os, osproc, random, strformat, strutils,
            tables, unicode]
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
  let args = commandLineParams()
  var i = 0
  while i < args.len:
    let a = args[i]
    if a.startsWith("--steps="): steps = parseInt(a[8 .. ^1])
    elif a == "--steps" and i + 1 < args.len:
      inc i; steps = parseInt(args[i])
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
  for j, r in vocabSet:
    stoi[r] = j
  var data = newSeq[int](runes.len)
  for j, r in runes:
    data[j] = stoi[r]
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
  var modelCpu = initGPT[float32](vocabSet.len, blockSize, nLayer = 4,
                                  nHead = 4, nEmbd = 128, rng)
  echo &"modelo: {modelCpu.numParams} parâmetros (4 camadas, 4 heads, " &
       &"embd 128, contexto {blockSize}, batch 32 megakernel)"
  setSyncAllGrads(false)

  proc estimateLoss(model: GPT[float32], source: seq[int],
                    batches = 20): float64 =
    var evalRng = initRand(1234)
    var total = 0.0
    for _ in 0 ..< batches:
      var idx, targets: seq[seq[int]]
      for _ in 0 ..< 32:
        let start = evalRng.rand(source.len - blockSize - 1)
        idx.add source[start ..< start + blockSize]
        targets.add source[start + 1 ..< start + blockSize + 1]
      let evalLoss = model.loss(idx, targets, evalRng, training = false)
      total += float64(evalLoss.item)
      freeGraph(evalLoss)
    total / batches.float64

  proc memUsedMiB(): float64 =
    let (freeB, totalB) = devMemInfo()
    float64(totalB - freeB) / (1024.0 * 1024.0)

  let valBefore = estimateLoss(modelCpu.cuda(), valData)
  echo &"antes: validação {valBefore:.4f} " &
       &"(chute uniforme = {ln(vocabSet.len.float64):.4f})"

  let res = megaTrain(modelCpu, trainData, steps, seed = 42)
  echo &"megakernel: {steps} steps em {res.kernelSeconds:.1f}s " &
       &"({res.kernelSeconds / steps.float64:.3f}s/step), " &
       &"launches de CPU = {res.launches}, grid cooperativo = " &
       &"{res.blocks} blocos, buffers fixos {res.bufferMiB:.0f} MiB, " &
       &"GPU em uso {memUsedMiB():.0f} MiB"
  for s in [0, steps div 4, steps div 2, 3 * steps div 4, steps - 1]:
    echo &"  step {s + 1}: loss treino {res.losses[s]:.4f}"

  var model = modelCpu.cuda()
  let valAfter = estimateLoss(model, valData)
  echo &"depois: validação {valAfter:.4f} (antes {valBefore:.4f})"

  let prompt = encode("Capitu ")
  var genRng = initRand(123)
  echo "\n--- texto gerado (temperatura 0.8, top-k 40) ---"
  echo decode(model.generate(prompt, 400, genRng, temperature = 0.8,
                             topK = 40))
  echo "--- fim ---"

  let weightsPath = dataDir / "gpt-dom-casmurro-mega.bin"
  saveStateDict(weightsPath, model.stateDict)
  echo &"\npesos salvos em {weightsPath}"
