## torchnim/mega — treino persistente do GPT dentro da GPU.
##
## Um único launch de CPU executa N steps inteiros no megakernel
## cooperativo de `kernels.cu`: amostragem do corpus residente na
## VRAM (RNG device), forward, backward, cross-entropy e AdamW em
## laço device-side com barreiras globais (grid.sync). A CPU sobe
## corpus e pesos uma vez, dispara o launch, sincroniza uma vez e
## lê losses + pesos finais. Sem sincronização por step.
##
## Configuração variável (dimensões runtime no kernel): a config
## vem do próprio modelo GPT (blockSize/nLayer/nHead/nEmbd/
## vocabSize) + `batch`. Limites declarados (validados com
## IOError claro em `megaTrain`):
##   batch 1..64, ctx 16..512, embd 32..512, camadas 1..12,
##   heads 1..16, embd mod heads == 0, headDim >= 8,
##   vocab <= 256, batch*ctx mod 32 == 0 (chunks de gradiente),
##   buffers fixos estimados <= 12 GiB.
## A config v1 (batch 32, ctx 128, embd 128, 4 camadas, 4 heads)
## é o default do exemplo e segue testada. AdamW lr/weightDecay
## configuráveis (beta1 0,9, beta2 0,999, eps 1e-8, como o
## caminho atual); dropout fora (o exemplo treina com dropout 0).
##
## Memória: ativações por camada incluem só (max,soma) da atenção flash
## materializado [batch, heads, ctx, ctx] (64 MiB/camada em
## batch 32/ctx 256/heads 8). Modelo alvo embd 256, 6 camadas,
## 8 heads, ctx 256, batch 32 (~4,83M parâmetros): buffers fixos
## ~1,7 GiB no total.
##
## Matmul das fases em WMMA (tensor cores FP16, acumulador f32,
## staging f32->half em shared): tile 128x128 com tiles bastantes,
## 64x128 + split-K nos gradientes de peso (dW), variante ragged
## p/ shapes não alinhados (ex.: vocab 95) e fallback half2 fora
## do dispatch (batch != 1 ou ponteiro sem alinhamento 16B). O
## split-K acumula com atomicAdd: ordem de soma do gradiente não
## determinística entre execuções (loss pode variar na última
## casa). Medição isolada em examples/mega_wmma_bench.cu.
##
## Fases não-matmul (2026-12-30, T4): perfil por fase com
## TN_MEGA_PROF=1 mostrou atenção backward ~56% e forward ~25%
## do step (matmul ~11%); o resto soma ~9%. Otimizações ligadas
## por default, bitmask TN_MEGA_OPT (0 = caminho original):
## balanceamento causal da atenção (o stride antigo prendia cada
## warp num t fixo, ~2x de desequilíbrio), dK/dV em shared por
## tile de j, tile K/V em shared no forward, fast-math
## (__expf/__tanhf) e elementwise float4/chunks maiores.
## Medido na mesma sessão (bench sintético, config v1):
## 38,8 -> 26,7 ms/step; gpt_mega 100 steps: 0,041 -> 0,027
## s/step com validação igual (2,8235). Detalhe e ressalvas em
## PROF-RESUMO.md; bench em examples/mega_prof_bench.cu.
## Atenção backward warp-por-j (2026-12-30, default ligado):
## bloco cobre (bh, tile de t) com Q/dY/dQ em shared e dK/dV em
## registrador; dot[t] dentro do bloco quando T >= 256. Mesma
## sessão T4: v1 26,0 -> 24,8 ms/step (attn_bwd+dot 14,5 ->
## 13,0), config maior 304,7 -> 279,8 (attn 201 -> 175);
## test_mega_cuda verde, validação gpt_mega comparável.
## Detalhe em ATTN-BWD-RESUMO.md.
##
## Layout dos pesos no buffer plano (espelho de kernels.cu):
##   tokEmb [V*C] | posEmb [T*C] | Lx bloco | lnF [2*C]
##   bloco: ln1 w/b, cAttn W/b, cProj W/b, ln2 w/b, mlpFc W/b,
##          mlpProj W/b — ordem de `stateDict`, mas com os pesos
##          Linear TRANSPOSTOS: no torchnim `Linear.weight` é
##          [in, out] (forward = x @ W), enquanto o kernel usa o
##          layout [out, in] (forward = x @ W^T). pack/unpack fazem
##          a transposição; sem ela o kernel treina a matriz
##          transposta e devolve pesos embaralhados.
import std/[math, strutils, times]
import ./tensor
import ./nn
import ./transformer
import ./cuda as cudabackend

const
  MegaBatch* = 32        ## batch default (config v1)
  MegaCtx* = 128         ## contexto da config v1
  MegaEmbd* = 128
  MegaLayers* = 4
  MegaHeads* = 4
  MegaMaxVocab* = 256
  MegaMaxBatch* = 64
  MegaMaxCtx* = 512
  MegaMaxEmbd* = 512
  MegaMaxLayers* = 12
  MegaMaxHeads* = 16
  MegaMaxBufferBytes* = 12 * 1024 * 1024 * 1024

type MegaResult* = object
  losses*: seq[float32]   ## loss de treino por step (antes do update)
  launches*: int          ## launches de CPU do treino (1)
  blocks*: int            ## blocos do grid cooperativo lançado
  kernelSeconds*: float64 ## launch + sincronização final
  bufferMiB*: float64     ## buffers fixos alocados (pesos/acts/...)

proc megaBlockParams*(embd: int): int =
  12 * embd * embd + 13 * embd

proc megaParamCount*(vocab, ctx, embd, layers: int): int =
  ## Total de parâmetros no layout plano (confere com numParams).
  vocab * embd + ctx * embd + layers * megaBlockParams(embd) +
    2 * embd

proc megaParamCount*(vocab: int): int =
  ## Config v1 (ctx 128, embd 128, 4 camadas).
  megaParamCount(vocab, MegaCtx, MegaEmbd, MegaLayers)

proc megaActFloats*(batch, ctx, embd, layers, heads,
                    vocab: int): int =
  ## Espelho Nim de actTotalFloats em kernels.cu.
  let btc = batch * ctx * embd
  let probs = 2 * batch * heads * ctx  # flash (max,soma)/linha
  let actLayer = 21 * btc + probs + 2 * batch * ctx
  layers * actLayer + 3 * btc + batch * ctx * vocab + batch * ctx

proc megaScratchFloats*(batch, ctx, embd, layers, heads,
                        vocab: int): int =
  ## Espelho Nim de scratchTotalFloats em kernels.cu.
  let btc = batch * ctx * embd
  13 * btc + batch * ctx * vocab + 1  # flash: sem dprobs

proc megaBufferBytes*(batch, ctx, embd, layers, heads, vocab,
                      corpusLen, steps: int): int64 =
  ## Estimativa dos buffers fixos (sem o arredondamento do
  ## allocator de buckets do backend CUDA).
  let nParams = megaParamCount(vocab, ctx, embd, layers)
  int64(corpusLen + 4 * nParams +
        megaActFloats(batch, ctx, embd, layers, heads, vocab) +
        megaScratchFloats(batch, ctx, embd, layers, heads, vocab) +
        steps + 2 * batch * ctx + batch) * 4

proc validateMegaDims*(batch, ctx, embd, layers, heads, vocab,
                       corpusLen, steps: int) =
  ## Limites declarados do megakernel a partir das dimensões, sem
  ## precisar do modelo criado: quem recebe config de fora (flags)
  ## valida ANTES de alocar qualquer coisa — config absurda vira
  ## IOError claro, não OOM criando o modelo na CPU. `corpusLen`
  ## <= 0 pula a checagem de corpus (ainda não carregado); nesse
  ## caso passe vocab = MegaMaxVocab p/ estimar o pior caso.
  template fail(msg: string) =
    raise newException(IOError, "megakernel: " & msg)
  if batch < 1 or batch > MegaMaxBatch:
    fail("batch " & $batch & " fora de 1.." & $MegaMaxBatch)
  if ctx < 16 or ctx > MegaMaxCtx:
    fail("ctx " & $ctx & " fora de 16.." & $MegaMaxCtx)
  if embd < 32 or embd > MegaMaxEmbd:
    fail("embd " & $embd & " fora de 32.." & $MegaMaxEmbd)
  if layers < 1 or layers > MegaMaxLayers:
    fail("camadas " & $layers & " fora de 1.." & $MegaMaxLayers)
  if heads < 1 or heads > MegaMaxHeads:
    fail("heads " & $heads & " fora de 1.." & $MegaMaxHeads)
  if embd mod heads != 0:
    fail("embd " & $embd & " não divide por heads " & $heads)
  if embd div heads < 8:
    fail("headDim " & $(embd div heads) & " < 8")
  if vocab > MegaMaxVocab:
    fail("vocab " & $vocab & " > " & $MegaMaxVocab)
  if (batch * ctx) mod 32 != 0:
    fail("batch*ctx = " & $(batch * ctx) &
         " precisa ser múltiplo de 32")
  if corpusLen > 0 and corpusLen <= ctx + 1:
    fail("corpus curto demais p/ ctx " & $ctx)
  if steps <= 0:
    fail("steps precisa ser > 0")
  let bytes = megaBufferBytes(batch, ctx, embd, layers, heads,
                              vocab, max(corpusLen, 0), steps)
  if bytes > MegaMaxBufferBytes:
    fail("buffers fixos estimados em " &
         $(bytes div (1024 * 1024)) & " MiB > limite de " &
         $(MegaMaxBufferBytes div (1024 * 1024)) & " MiB; " &
         "reduza batch/ctx/embd/camadas")

proc validateMegaConfig*(model: GPT[float32], batch, corpusLen,
                         steps: int) =
  ## Limites declarados do megakernel; fora deles, IOError claro
  ## (nada é lançado na GPU).
  validateMegaDims(batch, model.blockSize, model.nEmbd,
                   model.nLayer, model.nHead, model.vocabSize,
                   corpusLen, steps)

proc isLinearWeight(name: string): bool =
  ## Pesos Linear do GPT: [in, out] no modelo, [out, in] no kernel.
  name.endsWith("attn.cAttn.weight") or
    name.endsWith("attn.cProj.weight") or
    name.endsWith("mlpFc.weight") or
    name.endsWith("mlpProj.weight")

proc packMegaParams*(model: GPT[float32]): seq[float32] =
  ## Pesos do modelo (CPU) no layout plano do megakernel, com os
  ## pesos Linear transpostos para [out, in].
  result = newSeqOfCap[float32](megaParamCount(model.vocabSize,
      model.blockSize, model.nEmbd, model.nLayer))
  for (name, t) in model.stateDict:
    doAssert t.device == devCpu, "packMegaParams espera modelo CPU"
    if isLinearWeight(name):
      let (rows, cols) = (t.shape[0], t.shape[1])  # [in, out]
      let data = t.data
      for o in 0 ..< cols:
        for i in 0 ..< rows:
          result.add data[i * cols + o]
    else:
      result.add t.data
  doAssert result.len == megaParamCount(model.vocabSize,
      model.blockSize, model.nEmbd, model.nLayer)

proc unpackMegaParams*(model: var GPT[float32],
                       flat: openArray[float32]) =
  ## Escreve os pesos planos de volta no modelo CPU, destranspondo
  ## os pesos Linear de [out, in] para [in, out].
  doAssert flat.len == megaParamCount(model.vocabSize,
      model.blockSize, model.nEmbd, model.nLayer)
  var offset = 0
  for (name, t) in model.stateDict:
    let n = t.numel
    if isLinearWeight(name):
      let (rows, cols) = (t.shape[0], t.shape[1])  # [in, out]
      for o in 0 ..< cols:
        for i in 0 ..< rows:
          t.setFlat(i * cols + o, flat[offset + o * rows + i])
    else:
      for i in 0 ..< n:
        t.setFlat(i, flat[offset + i])
    offset += n

proc megaTrain*(model: var GPT[float32], corpus: openArray[int],
                steps: int, seed: uint32 = 42, lr = 3e-3,
                weightDecay = 0.01, batch = MegaBatch): MegaResult =
  ## Treina `steps` steps com 1 launch na config do próprio
  ## modelo; atualiza os pesos do modelo CPU ao final e devolve
  ## as losses por step. Config fora dos limites declarados ou
  ## grid que não cabe residente: IOError, nada lançado.
  validateMegaConfig(model, batch, corpus.len, steps)
  for tok in corpus:
    doAssert tok >= 0 and tok < model.vocabSize
  if not cudabackend.cudaAvailable():
    raise newException(IOError, "megakernel: CUDA não disponível")

  let (vocab, ctx, embd, layers, heads) = (model.vocabSize,
      model.blockSize, model.nEmbd, model.nLayer, model.nHead)
  let nParams = megaParamCount(vocab, ctx, embd, layers)
  doAssert nParams == cudabackend.tnCudaMegaParamFloats(
      vocab, ctx, embd, layers)
  let actFloats = cudabackend.tnCudaMegaActFloats(
      batch, ctx, embd, layers, heads, vocab)
  let scratchFloats = cudabackend.tnCudaMegaScratchFloats(
      batch, ctx, embd, layers, heads, vocab)
  doAssert actFloats == megaActFloats(batch, ctx, embd, layers,
                                      heads, vocab)
  doAssert scratchFloats == megaScratchFloats(batch, ctx, embd,
                                              layers, heads, vocab)

  let corpusDev = cudabackend.devUploadI32(corpus)
  let wDev = cudabackend.devUpload(packMegaParams(model))
  let gDev = cudabackend.devAlloc[float32](nParams)
  let mDev = cudabackend.devAlloc[float32](nParams)
  let vDev = cudabackend.devAlloc[float32](nParams)
  cudabackend.devZero(mDev, nParams)
  cudabackend.devZero(vDev, nParams)
  let actsDev = cudabackend.devAlloc[float32](actFloats)
  let scratchDev = cudabackend.devAlloc[float32](scratchFloats)
  let lossesDev = cudabackend.devAlloc[float32](steps)
  let idxDev = cudabackend.devAlloc[int32](batch * ctx)
  let targetsDev = cudabackend.devAlloc[int32](batch * ctx)
  let startsDev = cudabackend.devAlloc[int32](batch)
  defer:
    cudabackend.devFreeI32(corpusDev, corpus.len)
    cudabackend.devFree(wDev, nParams)
    cudabackend.devFree(gDev, nParams)
    cudabackend.devFree(mDev, nParams)
    cudabackend.devFree(vDev, nParams)
    cudabackend.devFree(actsDev, actFloats)
    cudabackend.devFree(scratchDev, scratchFloats)
    cudabackend.devFree(lossesDev, steps)
    cudabackend.devFreeI32(idxDev, batch * ctx)
    cudabackend.devFreeI32(targetsDev, batch * ctx)
    cudabackend.devFreeI32(startsDev, batch)

  result.bufferMiB = float64(megaBufferBytes(
      batch, ctx, embd, layers, heads, vocab, corpus.len, steps)) /
      (1024.0 * 1024.0)
  let t0 = cpuTime()
  result.blocks = cudabackend.tnCudaMegaTrain(
    corpusDev, corpus.len, vocab, batch, ctx, embd, layers, heads,
    steps, seed, float32(lr), float32(weightDecay), wDev, gDev,
    mDev, vDev, actsDev, scratchDev, lossesDev, idxDev, targetsDev,
    startsDev)
  result.launches = 1
  cudabackend.devSync()  # única sincronização do treino inteiro
  result.kernelSeconds = cpuTime() - t0
  result.losses = cudabackend.devDownload(lossesDev, steps)
  unpackMegaParams(model, cudabackend.devDownload(wDev, nParams))
