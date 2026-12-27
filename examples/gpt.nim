## GPT minúsculo treinado em Dom Casmurro (Machado de Assis, domínio
## público via Project Gutenberg), tokenização por caractere.
##
## Uso: nim c -r -d:release examples/gpt.nim [--steps N] [--batch N]
## Baixa o texto para examples/data/ na primeira vez, via curl.
import std/[algorithm, math, os, osproc, parseopt, random, strformat,
            strutils, tables, times, unicode]
import ../src/torchnim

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
  var steps = 600
  var batchSize = 32
  var p = initOptParser()
  for kind, key, val in p.getopt():
    if kind == cmdLongOption:
      case key
      of "steps": steps = parseInt(val)
      of "batch": batchSize = parseInt(val)
      else: discard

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
  var model = initGPT[float32](vocabSet.len, blockSize, nLayer = 4,
                               nHead = 4, nEmbd = 128, rng)
  echo &"modelo: {model.numParams} parâmetros " &
       &"(4 camadas, 4 heads, embd 128, contexto {blockSize})"

  proc getBatch(source: seq[int]): (seq[seq[int]], seq[seq[int]]) =
    var idx, targets: seq[seq[int]]
    for _ in 0 ..< batchSize:
      let start = rng.rand(source.len - blockSize - 1)
      idx.add source[start ..< start + blockSize]
      targets.add source[start + 1 ..< start + blockSize + 1]
    (idx, targets)

  proc estimateLoss(source: seq[int], batches = 10): float64 =
    var total = 0.0
    for _ in 0 ..< batches:
      let (idx, targets) = getBatch(source)
      let evalLoss = model.loss(idx, targets, rng, training = false)
      total += float64(evalLoss.item)
      freeGraph(evalLoss)
    total / batches.float64

  echo &"step 0: treino {estimateLoss(trainData):.4f}  " &
       &"validação {estimateLoss(valData):.4f}  " &
       &"(chute uniforme = {ln(vocabSet.len.float64):.4f})"
  var opt = initAdamW(model.parameters, lr = 3e-3, weightDecay = 0.01)
  let t0 = cpuTime()
  for step in 1 .. steps:
    let (idx, targets) = getBatch(trainData)
    opt.zeroGrad()
    let loss = model.loss(idx, targets, rng)
    loss.backward()
    opt.step()
    if step mod 100 == 0 or step == steps:
      echo &"step {step}: treino {estimateLoss(trainData):.4f}  " &
           &"validação {estimateLoss(valData):.4f}  " &
           &"({(cpuTime() - t0) / step.float64:.2f}s/step)"
  echo &"treino total: {cpuTime() - t0:.1f}s"

  let prompt = encode("Capitu ")
  var genRng = initRand(123)
  echo "\n--- texto gerado (temperatura 0.8, top-k 40) ---"
  echo decode(model.generate(prompt, 400, genRng, temperature = 0.8,
                             topK = 40))
  echo "--- fim ---"

  let weightsPath = dataDir / "gpt-dom-casmurro.bin"
  saveStateDict(weightsPath, model.stateDict)
  var fresh = initGPT[float32](vocabSet.len, blockSize, 4, 4, 128, rng)
  loadStateDict(weightsPath, fresh.stateDict)
  var rngA = initRand(99)
  var rngB = initRand(99)
  let genA = model.generate(prompt, 100, rngA, temperature = 0.0)
  let genB = fresh.generate(prompt, 100, rngB, temperature = 0.0)
  doAssert genA == genB
  echo &"\npesos salvos em {weightsPath} e recarregados: " &
       &"geração greedy idêntica ({genA.len} tokens)"
