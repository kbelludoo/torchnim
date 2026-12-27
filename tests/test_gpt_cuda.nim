## Teste do GPT inteiro na GPU vs CPU: mesmo modelo (mesma semente),
## mesmo batch, loss e gradientes de todos os parâmetros devem bater.
## Sem CUDA: aviso e saída 0 (skip limpo).
##
## Build (Colab/T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:test_gpt_cuda \
##     tests/test_gpt_cuda.nim
##   LD_LIBRARY_PATH=.:/usr/lib64-nvidia ./test_gpt_cuda
import std/[math, random, strformat, unittest]
import torchnim
import torchnim/cuda

if not cudaAvailable():
  echo "SKIP: CUDA não disponível nesta máquina (sem GPU/libcudart)"
  quit(0)

proc maxErr(a, b: seq[float32]): float32 =
  doAssert a.len == b.len
  for i in 0 ..< a.len:
    result = max(result, abs(a[i] - b[i]))

suite "torchnim GPT na GPU":
  test "loss e gradientes GPU vs CPU (embedding, atenção, LN, CE)":
    var rngCpu = initRand(7)
    var modelCpu = initGPT[float32](vocabSize = 32, blockSize = 16,
                                    nLayer = 2, nHead = 2, nEmbd = 32,
                                    rngCpu)
    var rngGpu = initRand(7)
    var modelGpu = initGPT[float32](vocabSize = 32, blockSize = 16,
                                    nLayer = 2, nHead = 2, nEmbd = 32,
                                    rngGpu).cuda()
    var batchRng = initRand(99)
    var idx, targets: seq[seq[int]]
    for _ in 0 ..< 4:
      var row, trow: seq[int]
      for _ in 0 ..< 16:
        row.add batchRng.rand(31)
        trow.add batchRng.rand(31)
      idx.add row
      targets.add trow
    var rngA = initRand(1)
    var rngB = initRand(1)
    let lossCpu = modelCpu.loss(idx, targets, rngA)
    let lossGpu = modelGpu.loss(idx, targets, rngB)
    echo &"  loss CPU {lossCpu.item:.6f}  GPU {lossGpu.item:.6f}"
    check abs(lossGpu.item - lossCpu.item) <= 1e-3
    lossCpu.backward()
    lossGpu.backward()  # syncAllGrads padrão: grad baixa p/ comparar
    let paramsCpu = modelCpu.parameters
    let paramsGpu = modelGpu.parameters
    check paramsCpu.len == paramsGpu.len
    var worst = 0'f32
    for i in 0 ..< paramsCpu.len:
      worst = max(worst, maxErr(paramsGpu[i].grad, paramsCpu[i].grad))
    echo &"  erro máximo de gradiente ({paramsCpu.len} parâmetros): " &
         &"{worst:.2e}"
    check worst <= 1e-3

  test "treino GPU 30 steps: loss cai e memória não vaza":
    var rng = initRand(3)
    var model = initGPT[float32](vocabSize = 32, blockSize = 16,
                                 nLayer = 2, nHead = 2, nEmbd = 32,
                                 rng).cuda()
    setSyncAllGrads(false)
    defer: setSyncAllGrads(true)
    var opt = initAdamW(model.parameters, lr = 3e-3, weightDecay = 0.01)
    # padrão repetido: o GPT tem que decorar e a loss despencar
    var idx, targets: seq[seq[int]]
    for b in 0 ..< 8:
      var row, trow: seq[int]
      for t in 0 ..< 16:
        row.add (t + b) mod 5
        trow.add (t + b + 1) mod 5
      idx.add row
      targets.add trow
    var firstLoss, lastLoss: float32
    var memAfterWarmup: int
    for step in 0 ..< 30:
      opt.zeroGrad()
      let loss = model.loss(idx, targets, rng)
      if step == 0: firstLoss = loss.item
      lastLoss = loss.item
      loss.backward()
      opt.step()
      if step == 4:
        devSync()
        memAfterWarmup = devMemInfo().totalBytes - devMemInfo().freeBytes
    devSync()
    let memFinal = devMemInfo().totalBytes - devMemInfo().freeBytes
    echo &"  loss {firstLoss:.4f} -> {lastLoss:.4f}; GPU em uso " &
         &"{memAfterWarmup div (1024*1024)} MiB (step 5) -> " &
         &"{memFinal div (1024*1024)} MiB (step 30); cache " &
         &"{devCacheStats().bytes div (1024*1024)} MiB"
    check lastLoss < firstLoss * 0.5
    # allocator com cache: depois do warmup a VRAM não cresce por step
    check memFinal - memAfterWarmup < 64 * 1024 * 1024

  test "treino tamanho real 100 steps: memória plana após warmup":
    # Regressão: o allocator best-fit entregava bloco grande de
    # ativação p/ alocação escalar (loss/ones) e o bloco voltava
    # registrado como bucket pequeno (ou nem voltava, no loss raiz):
    # ~2 MiB/step de cudaMalloc novo com o cache aparentemente
    # estável (1.763 MiB step50 -> 4.755 MiB step1500 no modelo
    # 4 camadas/embd128/ctx128/batch32). Bucket exato + freeGraph
    # do loss têm que manter VRAM e cudaMalloc acumulado planos.
    var rng = initRand(42)
    var model = initGPT[float32](vocabSize = 95, blockSize = 128,
                                 nLayer = 4, nHead = 4, nEmbd = 128,
                                 rng).cuda()
    setSyncAllGrads(false)
    defer: setSyncAllGrads(true)
    var opt = initAdamW(model.parameters, lr = 3e-3, weightDecay = 0.01)
    var batchRng = initRand(123)
    var idx, targets: seq[seq[int]]
    for _ in 0 ..< 32:
      var row, trow: seq[int]
      for _ in 0 ..< 128:
        row.add batchRng.rand(94)
        trow.add batchRng.rand(94)
      idx.add row
      targets.add trow
    proc memUsed(): int =
      let (freeB, totalB) = devMemInfo()
      totalB - freeB
    var memWarmup, mallocWarmup, liveWarmup: int
    var lastLoss: float32
    for step in 1 .. 100:
      opt.zeroGrad()
      let loss = model.loss(idx, targets, rng)
      lastLoss = loss.item
      loss.backward()
      opt.step()
      freeGraph(loss)
      if step == 10:
        devSync()
        memWarmup = memUsed()
        mallocWarmup = devCacheStats().mallocBytes
        liveWarmup = devCacheStats().liveBytes
    devSync()
    let stats = devCacheStats()
    let memFinal = memUsed()
    echo &"  loss final {lastLoss:.4f}; GPU em uso " &
         &"{memWarmup div (1024*1024)} MiB (step 10) -> " &
         &"{memFinal div (1024*1024)} MiB (step 100); cache " &
         &"{stats.bytes div (1024*1024)} MiB, vivos fora do cache " &
         &"{stats.liveBytes div (1024*1024)} MiB, cudaMalloc novo " &
         &"{(stats.mallocBytes - mallocWarmup) div (1024*1024)} MiB"
    check lastLoss == lastLoss  # finito (não NaN)
    check memFinal - memWarmup <= 64 * 1024 * 1024
    check stats.mallocBytes - mallocWarmup <= 64 * 1024 * 1024
    check stats.liveBytes - liveWarmup <= 64 * 1024 * 1024
