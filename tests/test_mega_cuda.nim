## Teste do megakernel persistente de treino: 1 launch executa os
## steps inteiros na GPU. Sem CUDA: aviso e saída 0 (skip limpo).
##
## Build (Colab/T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:test_mega_cuda \
##     tests/test_mega_cuda.nim
##   LD_LIBRARY_PATH=.:/usr/lib64-nvidia ./test_mega_cuda
import std/[math, random, strformat, unittest]
import torchnim
import torchnim/cuda

if not cudaAvailable():
  echo "SKIP: CUDA não disponível nesta máquina (sem GPU/libcudart)"
  quit(0)

suite "torchnim megakernel persistente":
  test "layout plano confere com numParams e pack/unpack é identidade":
    var rng = initRand(7)
    var model = initGPT[float32](vocabSize = 95, blockSize = 128,
                                 nLayer = 4, nHead = 4, nEmbd = 128, rng)
    check megaParamCount(95) == model.numParams
    check tnCudaMegaParamFloats(95) == model.numParams
    let flat = packMegaParams(model)
    var rng2 = initRand(99)
    var other = initGPT[float32](vocabSize = 95, blockSize = 128,
                                 nLayer = 4, nHead = 4, nEmbd = 128, rng2)
    unpackMegaParams(other, flat)
    check packMegaParams(other) == flat
    # config maior: embd 256, 6 camadas, 8 heads, ctx 256
    var rngBig = initRand(7)
    var big = initGPT[float32](vocabSize = 95, blockSize = 256,
                               nLayer = 6, nHead = 8, nEmbd = 256,
                               rngBig)
    check big.numParams == 4828928
    check megaParamCount(95, 256, 256, 6) == big.numParams
    check tnCudaMegaParamFloats(95, 256, 256, 6) == big.numParams
    check tnCudaMegaActFloats(32, 256, 256, 6, 8, 95) ==
      megaActFloats(32, 256, 256, 6, 8, 95)
    check tnCudaMegaScratchFloats(32, 256, 256, 6, 8, 95) ==
      megaScratchFloats(32, 256, 256, 6, 8, 95)
    let flatBig = packMegaParams(big)
    var rngBig2 = initRand(99)
    var big2 = initGPT[float32](vocabSize = 95, blockSize = 256,
                                nLayer = 6, nHead = 8, nEmbd = 256,
                                rngBig2)
    unpackMegaParams(big2, flatBig)
    check packMegaParams(big2) == flatBig

  test "50 steps em 1 launch: loss inicial sã e caindo":
    # corpus sintético com padrão aprendível (vocab 16)
    var corpus: seq[int]
    var crng = initRand(5)
    for i in 0 ..< 20000:
      corpus.add (i * 7 + i div 13 + crng.rand(1)) mod 16
    var rng = initRand(42)
    var model = initGPT[float32](vocabSize = 16, blockSize = 128,
                                 nLayer = 4, nHead = 4, nEmbd = 128, rng)
    # loss inicial pelo caminho atual, mesma inicialização: média de
    # alguns batches p/ comparar com a do megakernel (amostragem e
    # RNG diferem, tolerância declarada de 1,0)
    var modelGpu = model.cuda()
    setSyncAllGrads(false)
    defer: setSyncAllGrads(true)
    var evalRng = initRand(1)
    var baseLoss = 0.0
    for _ in 0 ..< 10:
      var idx, targets: seq[seq[int]]
      for _ in 0 ..< 32:
        let start = evalRng.rand(corpus.len - 129)
        idx.add corpus[start ..< start + 128]
        targets.add corpus[start + 1 ..< start + 129]
      let l = modelGpu.loss(idx, targets, evalRng, training = false)
      baseLoss += float64(l.item)
      freeGraph(l)
    baseLoss /= 10.0

    let res = megaTrain(model, corpus, steps = 50, seed = 42)
    echo &"  loss inicial caminho atual {baseLoss:.4f}  " &
         &"megakernel step1 {res.losses[0]:.4f}  " &
         &"step50 {res.losses[^1]:.4f}  launches {res.launches}  " &
         &"grid {res.blocks} blocos  " &
         &"{res.kernelSeconds / 50.0:.3f}s/step"
    check res.launches == 1
    check abs(float64(res.losses[0]) - baseLoss) <= 1.0
    check res.losses[^1] < res.losses[0] * 0.8'f32
    # pesos finais voltaram p/ o modelo CPU e geram sem NaN
    let flat = packMegaParams(model)
    for v in flat:
      check v == v and abs(v) < 1e6

  proc diagnostico(ctx, layers, heads, embd: int, tol: float64) =
    # Mesma inicialização e MESMO batch nos dois caminhos: os
    # starts do step 0 do megakernel são replicados aqui (xorshift32
    # de kernels.cu: seed ^ 1*2654435761 ^ (tid+1)*40503).
    # Compara os pesos após 1 step de AdamW tensor a tensor do
    # stateDict e imprime o maior erro por tensor — localiza
    # divergência de layout/gradiente (ex.: peso Linear [in,out]
    # no modelo vs [out,in] no kernel).
    const vocab = 95
    const batch = 32
    var corpus: seq[int]
    var crng = initRand(11)
    for i in 0 ..< 60000:
      corpus.add (i * 31 + i div 7 + crng.rand(3)) mod vocab
    proc megaStart(seed, tid, corpusLen: int): int =
      var s = uint32(seed) xor 2654435761'u32 xor
              uint32(tid + 1) * 40503'u32
      if s == 0: s = 1
      s = s xor (s shl 13)
      s = s xor (s shr 17)
      s = s xor (s shl 5)
      int(s mod uint32(corpusLen - ctx - 1))
    var idx, targets: seq[seq[int]]
    for b in 0 ..< batch:
      let start = megaStart(42, b, corpus.len)
      idx.add corpus[start ..< start + ctx]
      targets.add corpus[start + 1 ..< start + ctx + 1]

    var rngA = initRand(123)
    var modelA = initGPT[float32](vocabSize = vocab, blockSize = ctx,
                                  nLayer = layers, nHead = heads,
                                  nEmbd = embd, rngA)
    var rngB = initRand(123)
    var modelB = initGPT[float32](vocabSize = vocab, blockSize = ctx,
                                  nLayer = layers, nHead = heads,
                                  nEmbd = embd, rngB)
    check packMegaParams(modelA) == packMegaParams(modelB)

    # caminho atual: 1 step AdamW na GPU
    var modelGpu = modelA.cuda()
    setSyncAllGrads(false)
    defer: setSyncAllGrads(true)
    var opt = initAdamW(modelGpu.parameters, lr = 3e-3,
                        weightDecay = 0.01)
    var trainRng = initRand(1)
    opt.zeroGrad()
    let lossAtual = modelGpu.loss(idx, targets, trainRng)
    let lossAtualVal = float64(lossAtual.item)
    lossAtual.backward()
    opt.step()
    freeGraph(lossAtual)

    # megakernel: 1 step, mesmo seed => mesmo batch
    let res = megaTrain(modelB, corpus, steps = 1, seed = 42,
                        lr = 3e-3, weightDecay = 0.01, batch = batch)
    echo &"  config ctx{ctx} L{layers} H{heads} C{embd}: " &
         &"loss 1 step atual {lossAtualVal:.4f}  " &
         &"megakernel {res.losses[0]:.4f}  grid {res.blocks} blocos"
    check res.launches == 1
    check abs(lossAtualVal - float64(res.losses[0])) <= 0.01

    # pesos após o step, tensor a tensor
    let dictAtual = modelGpu.stateDict
    let dictMega = modelB.stateDict
    doAssert dictAtual.len == dictMega.len
    var worst = 0.0
    var worstName = ""
    for i in 0 ..< dictAtual.len:
      let (name, tAtual) = dictAtual[i]
      let tMega = dictMega[i][1]
      let dataAtual = tAtual.data  # baixa da GPU
      let dataMega = tMega.data
      var maxErr = 0.0
      for j in 0 ..< dataAtual.len:
        maxErr = max(maxErr,
                     abs(float64(dataAtual[j] - dataMega[j])))
      echo &"    {name}: erro máx {maxErr:.2e}"
      if maxErr > worst:
        worst = maxErr
        worstName = name
    echo &"  pior tensor: {worstName} erro máx {worst:.2e}"
    # tolerância declarada FP16: matmul do megakernel é half2/acc f32;
    # erro medido T4 6,0e-3 no pior tensor, loss a 0,6% do f32
    check worst <= tol

  test "diagnóstico v1: 1 step megakernel vs caminho atual":
    diagnostico(ctx = 128, layers = 4, heads = 4, embd = 128,
                tol = 1e-2)

  test "diagnóstico maior: 1 step megakernel vs caminho atual":
    diagnostico(ctx = 256, layers = 6, heads = 8, embd = 256,
                tol = 1e-2)
