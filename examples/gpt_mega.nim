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
## Flags de config (defaults = v1): --embd --layers --heads --ctx
## --batch --lr. Modelo maior: --embd 256 --layers 6 --heads 8
## --ctx 256 --batch 32 --steps 3000.
## --corpus dom|machado (default dom): machado baixa 11 obras do
## Machado de Assis do Project Gutenberg (domínio público) e concatena
## em examples/data/machado-completo.txt (cache, fora do git).
import std/[algorithm, math, os, osproc, random, strformat, strutils,
            tables, unicode]
import ../src/torchnim
import ../src/torchnim/cuda

const CorpusUrl = "https://www.gutenberg.org/files/55752/55752-0.txt"

## Obras do Machado de Assis no Project Gutenberg (domínio público).
const MachadoObras: seq[tuple[id: int, titulo: string]] = @[
  (55752, "Dom Casmurro"),
  (54829, "Memorias Posthumas de Braz Cubas"),
  (57001, "Papeis Avulsos"),
  (55682, "Quincas Borba"),
  (33056, "Historias Sem Data"),
  (67162, "Helena"),
  (56737, "Esau e Jacob"),
  (53101, "A Mao e A Luva"),
  (55797, "Memorial de Ayres"),
  (67935, "Reliquias de Casa Velha"),
  (67780, "Yaya Garcia"),
]

proc stripGutenberg(raw: string): string =
  result = raw.replace("\r\n", "\n")
  let startMark = result.find("*** START")
  if startMark >= 0:
    result = result[result.find('\n', startMark) + 1 .. ^1]
  let endMark = result.find("*** END")
  if endMark >= 0:
    result = result[0 ..< endMark]

proc loadCorpus(path: string): string =
  if not fileExists(path):
    createDir(path.parentDir)
    echo "baixando Dom Casmurro do Project Gutenberg..."
    doAssert execCmd(&"curl -fsSL {CorpusUrl} -o {path}") == 0
  stripGutenberg(readFile(path))

proc loadMachado(dataDir: string): string =
  ## Baixa as 11 obras (URL padrão, fallback cache/epub em 404),
  ## limpa header/footer de cada uma e concatena com separador.
  ## Cache do resultado em machado-completo.txt (fora do git).
  let cachePath = dataDir / "machado-completo.txt"
  if fileExists(cachePath):
    return readFile(cachePath)
  createDir(dataDir)
  var partes: seq[string]
  for (id, titulo) in MachadoObras:
    let tmp = dataDir / &"gutenberg-{id}.txt"
    if not fileExists(tmp):
      echo &"baixando {titulo} ({id}) do Project Gutenberg..."
      let url = &"https://www.gutenberg.org/files/{id}/{id}-0.txt"
      if execCmd(&"curl -fsSL {url} -o {tmp}") != 0:
        let fallback =
          &"https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
        doAssert execCmd(&"curl -fsSL {fallback} -o {tmp}") == 0,
          &"falha ao baixar {titulo} ({id})"
    partes.add stripGutenberg(readFile(tmp)).strip()
  result = partes.join("\n\n")
  writeFile(cachePath, result)

when isMainModule:
  var steps = 400
  var embd = 128
  var layers = 4
  var heads = 4
  var ctx = 128
  var batch = 32
  var lr = 3e-3
  var corpus = "dom"
  let args = commandLineParams()
  var i = 0
  while i < args.len:
    var a = args[i]
    var val = ""
    let eq = a.find('=')
    if eq >= 0:
      val = a[eq + 1 .. ^1]
      a = a[0 ..< eq]
    elif i + 1 < args.len:
      val = args[i + 1]
    template takeInt(target: untyped) =
      target = parseInt(val)
      if eq < 0: inc i
    case a
    of "--steps": takeInt(steps)
    of "--embd": takeInt(embd)
    of "--layers": takeInt(layers)
    of "--heads": takeInt(heads)
    of "--ctx": takeInt(ctx)
    of "--batch": takeInt(batch)
    of "--lr":
      lr = parseFloat(val)
      if eq < 0: inc i
    of "--corpus":
      corpus = val
      if eq < 0: inc i
    else:
      echo "flag desconhecida: ", a
      quit(1)
    inc i

  if corpus notin ["dom", "machado"]:
    echo "corpus desconhecido: ", corpus, " (use dom ou machado)"
    quit(1)
  # Valida a config ANTES de baixar corpus/criar modelo: flag fora
  # dos limites (ex.: --embd 1024) falha aqui com mensagem clara,
  # não com OOM alocando o modelo na CPU. Vocab ainda desconhecido:
  # pior caso MegaMaxVocab; corpusLen 0 pula a checagem de corpus.
  try:
    validateMegaDims(batch, ctx, embd, layers, heads,
                     MegaMaxVocab, corpusLen = 0, steps)
  except IOError as e:
    echo "configuração inválida: ", e.msg
    quit(1)
  if not cudaAvailable():
    echo "CUDA não disponível nesta máquina; nada a fazer."
    quit(0)
  let dataDir = currentSourcePath().parentDir / "data"
  let text =
    if corpus == "machado": loadMachado(dataDir)
    else: loadCorpus(dataDir / "dom-casmurro.txt")
  let runes = text.toRunes
  var freq = initCountTable[Rune]()
  for r in runes:
    freq.inc r
  var vocabSet: seq[Rune]
  for r in freq.keys:
    vocabSet.add r
  # Limite do megakernel: vocabulário <= 256. Decisão: se passar,
  # mantém os 256 caracteres mais frequentes e mapeia os raros para
  # espaço (contagem impressa); o espaço é sempre dos mais frequentes
  # em texto corrido, então o destino do mapeamento existe no vocab.
  var mapeados = 0
  if vocabSet.len > 256:
    var porFreq = vocabSet
    porFreq.sort(proc (a, b: Rune): int = cmp(freq[b], freq[a]))
    let raros = porFreq[256 .. ^1]
    vocabSet = porFreq[0 ..< 256]
    var rarosStr = ""
    for r in raros:
      rarosStr.add $r
      mapeados += freq[r]
    echo &"vocabulário bruto {porFreq.len} > 256: {raros.len} " &
         &"caracteres raros mapeados para espaço ({mapeados} " &
         &"ocorrências): {rarosStr}"
  vocabSet.sort(proc (a, b: Rune): int = cmp(int(a), int(b)))
  var stoi = initTable[Rune, int]()
  for j, r in vocabSet:
    stoi[r] = j
  let spaceId = stoi.getOrDefault(Rune(' '), 0)
  var data = newSeq[int](runes.len)
  for j, r in runes:
    data[j] = stoi.getOrDefault(r, spaceId)
  let splitAt = data.len * 9 div 10
  let trainData = data[0 ..< splitAt]
  let valData = data[splitAt .. ^1]
  if corpus == "machado":
    echo &"corpus machado: {MachadoObras.len} obras, {data.len} " &
         &"caracteres, vocabulário {vocabSet.len}"
  else:
    echo &"corpus: {data.len} caracteres, vocabulário {vocabSet.len}"

  proc encode(s: string): seq[int] =
    for r in s.toRunes:
      if r in stoi:
        result.add stoi[r]
  proc decode(ids: seq[int]): string =
    for id in ids:
      result.add $vocabSet[id]

  let blockSize = ctx
  var rng = initRand(42)
  var modelCpu = initGPT[float32](vocabSet.len, blockSize,
                                  nLayer = layers, nHead = heads,
                                  nEmbd = embd, rng)
  echo &"modelo: {modelCpu.numParams} parâmetros ({layers} camadas, " &
       &"{heads} heads, embd {embd}, contexto {blockSize}, " &
       &"batch {batch} megakernel, lr {lr})"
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

  let res = megaTrain(modelCpu, trainData, steps, seed = 42,
                      lr = lr, batch = batch)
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

  let weightsPath = dataDir /
    (if corpus == "machado": "gpt-machado-mega.bin"
     else: "gpt-dom-casmurro-mega.bin")
  saveStateDict(weightsPath, model.stateDict)
  echo &"\npesos salvos em {weightsPath}"
