## torchnim/mega — treino persistente do GPT dentro da GPU.
##
## Um único launch de CPU executa N steps inteiros no megakernel
## cooperativo de `kernels.cu`: amostragem do corpus residente na
## VRAM (RNG device), forward, backward, cross-entropy e AdamW em
## laço device-side com barreiras globais (grid.sync). A CPU sobe
## corpus e pesos uma vez, dispara o launch, sincroniza uma vez e
## lê losses + pesos finais. Sem sincronização por step.
##
## Config fixa da v1 (compile-time no kernel): batch 32, contexto
## 128, embd 128, 4 camadas, 4 heads, MLP 512, float32, vocabulário
## runtime <= 128. AdamW lr/weightDecay configuráveis (beta1 0,9,
## beta2 0,999, eps 1e-8, como o caminho atual); dropout fora
## (o exemplo atual também treina com dropout 0).
##
## Layout dos pesos no buffer plano (espelho de kernels.cu):
##   tokEmb [V*C] | posEmb [T*C] | 4x bloco | lnF [2*C]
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
  MegaBatch* = 32
  MegaCtx* = 128
  MegaEmbd* = 128
  MegaLayers* = 4
  MegaHeads* = 4
  MegaMaxVocab* = 128

type MegaResult* = object
  losses*: seq[float32]   ## loss de treino por step (antes do update)
  launches*: int          ## launches de CPU do treino (1)
  blocks*: int            ## blocos do grid cooperativo lançado
  kernelSeconds*: float64 ## launch + sincronização final
  bufferMiB*: float64     ## buffers fixos alocados (pesos/acts/...)

proc megaParamCount*(vocab: int): int =
  ## Total de parâmetros no layout plano (confere com numParams).
  vocab * MegaEmbd + MegaCtx * MegaEmbd +
    MegaLayers * 198272 + 2 * MegaEmbd

proc isLinearWeight(name: string): bool =
  ## Pesos Linear do GPT: [in, out] no modelo, [out, in] no kernel.
  name.endsWith("attn.cAttn.weight") or
    name.endsWith("attn.cProj.weight") or
    name.endsWith("mlpFc.weight") or
    name.endsWith("mlpProj.weight")

proc packMegaParams*(model: GPT[float32]): seq[float32] =
  ## Pesos do modelo (CPU) no layout plano do megakernel, com os
  ## pesos Linear transpostos para [out, in].
  result = newSeqOfCap[float32](megaParamCount(model.vocabSize))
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
  doAssert result.len == megaParamCount(model.vocabSize)

proc unpackMegaParams*(model: var GPT[float32],
                       flat: openArray[float32]) =
  ## Escreve os pesos planos de volta no modelo CPU, destranspondo
  ## os pesos Linear de [out, in] para [in, out].
  doAssert flat.len == megaParamCount(model.vocabSize)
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
                weightDecay = 0.01): MegaResult =
  ## Treina `steps` steps com 1 launch; atualiza os pesos do modelo
  ## CPU ao final e devolve as losses por step.
  doAssert model.blockSize == MegaCtx and model.nLayer == MegaLayers and
           model.nHead == MegaHeads and model.nEmbd == MegaEmbd,
    "megakernel v1 é config fixa: ctx 128, 4 camadas, 4 heads, embd 128"
  doAssert model.vocabSize <= MegaMaxVocab
  doAssert corpus.len > MegaCtx + 1
  doAssert steps > 0
  for tok in corpus:
    doAssert tok >= 0 and tok < model.vocabSize
  if not cudabackend.cudaAvailable():
    raise newException(IOError, "megakernel: CUDA não disponível")

  let vocab = model.vocabSize
  let nParams = megaParamCount(vocab)
  doAssert nParams == cudabackend.tnCudaMegaParamFloats(vocab)
  let actFloats = cudabackend.tnCudaMegaActFloats()
  let scratchFloats = cudabackend.tnCudaMegaScratchFloats()

  let corpusDev = cudabackend.devUploadI32(corpus)
  let wDev = cudabackend.devUpload(packMegaParams(model))
  let gDev = cudabackend.devAlloc(nParams)
  let mDev = cudabackend.devAlloc(nParams)
  let vDev = cudabackend.devAlloc(nParams)
  cudabackend.devZero(mDev, nParams)
  cudabackend.devZero(vDev, nParams)
  let actsDev = cudabackend.devAlloc(actFloats)
  let scratchDev = cudabackend.devAlloc(scratchFloats)
  let lossesDev = cudabackend.devAlloc(steps)
  let idxDev = cast[ptr int32](
    cudabackend.devAlloc(MegaBatch * MegaCtx))
  let targetsDev = cast[ptr int32](
    cudabackend.devAlloc(MegaBatch * MegaCtx))
  let startsDev = cast[ptr int32](cudabackend.devAlloc(MegaBatch))
  defer:
    cudabackend.devFreeI32(corpusDev, corpus.len)
    cudabackend.devFree(wDev, nParams)
    cudabackend.devFree(gDev, nParams)
    cudabackend.devFree(mDev, nParams)
    cudabackend.devFree(vDev, nParams)
    cudabackend.devFree(actsDev, actFloats)
    cudabackend.devFree(scratchDev, scratchFloats)
    cudabackend.devFree(lossesDev, steps)
    cudabackend.devFreeI32(idxDev, MegaBatch * MegaCtx)
    cudabackend.devFreeI32(targetsDev, MegaBatch * MegaCtx)
    cudabackend.devFreeI32(startsDev, MegaBatch)

  result.bufferMiB = float64(
    (corpus.len + 4 * nParams + actFloats + scratchFloats + steps +
     2 * MegaBatch * MegaCtx + MegaBatch) * 4) / (1024.0 * 1024.0)
  let t0 = cpuTime()
  result.blocks = cudabackend.tnCudaMegaTrain(
    corpusDev, corpus.len, vocab, steps, seed, float32(lr),
    float32(weightDecay), wDev, gDev, mDev, vDev, actsDev,
    scratchDev, lossesDev, idxDev, targetsDev, startsDev)
  result.launches = 1
  cudabackend.devSync()  # única sincronização do treino inteiro
  result.kernelSeconds = cpuTime() - t0
  result.losses = cudabackend.devDownload(lossesDev, steps)
  unpackMegaParams(model, cudabackend.devDownload(wDev, nParams))
