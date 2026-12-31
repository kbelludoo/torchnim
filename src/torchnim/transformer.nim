## torchnim/transformer — GPT decoder-only estilo nanoGPT:
## atenção causal multi-head, blocos pre-LN, embeddings de token+posição,
## cabeça de linguagem com pesos amarrados ao embedding de token.
import std/[algorithm, math, random]
import ./tensor
import ./nn

type
  CausalSelfAttention*[T: float32 | float64] = object
    cAttn*: Linear[T]
    cProj*: Linear[T]
    nHead*: int
    nEmbd*: int
    bitLinear*: bool
    mask: Tensor[T]  ## [blockSize, blockSize], -1e9 acima da diagonal

  TransformerBlock*[T: float32 | float64] = object
    ln1*, ln2*: LayerNorm[T]
    attn*: CausalSelfAttention[T]
    mlpFc*, mlpProj*: Linear[T]
    dropoutP*: float64
    bitLinear*: bool  ## Linears do bloco como BitLinear 1,58-bit

  GPT*[T: float32 | float64] = object
    vocabSize*, blockSize*, nLayer*, nHead*, nEmbd*: int
    tokEmb*, posEmb*: Embedding[T]
    blocks*: seq[TransformerBlock[T]]
    lnF*: LayerNorm[T]
    dropoutP*: float64
    bitLinear*: bool

proc initAttention[T](nEmbd, nHead, blockSize: int,
                      rng: var Rand, bitLinear = false): CausalSelfAttention[T] =
  doAssert nEmbd mod nHead == 0
  var maskData = newSeq[T](blockSize * blockSize)
  for i in 0 ..< blockSize:
    for j in 0 ..< blockSize:
      if j > i:
        maskData[i * blockSize + j] = T(-1e9)
  CausalSelfAttention[T](
    cAttn: initLinear[T](nEmbd, 3 * nEmbd, rng),
    cProj: initLinear[T](nEmbd, nEmbd, rng),
    nHead: nHead, nEmbd: nEmbd, bitLinear: bitLinear,
    mask: tensor(maskData, @[blockSize, blockSize]))

proc forward*[T](attn: CausalSelfAttention[T], x: Tensor[T],
                 rng: var Rand, training: bool): Tensor[T] =
  ## x: [B, T, C] -> [B, T, C]
  let (b, t, c) = (x.shape[0], x.shape[1], x.shape[2])
  let hs = c div attn.nHead
  let qkv = if attn.bitLinear: attn.cAttn.forwardBit(x)
            else: attn.cAttn.forward(x)
  proc splitHeads(part: Tensor[T]): Tensor[T] =
    contiguous(permute(reshape(part, @[b, t, attn.nHead, hs]),
                       @[0, 2, 1, 3]))
  let q = splitHeads(slice(qkv, 2, 0, c))
  let k = splitHeads(slice(qkv, 2, c, 2 * c))
  let v = splitHeads(slice(qkv, 2, 2 * c, 3 * c))
  var att = matmul(q, contiguous(transpose(k, -2, -1))) *
            (1.0 / sqrt(hs.float64))
  att = att + slice(slice(attn.mask, 0, 0, t), 1, 0, t)
  att = softmax(att, dim = -1)
  let y = matmul(att, v)                       # [B, nh, T, hs]
  let merged = reshape(permute(y, @[0, 2, 1, 3]), @[b, t, c])
  if attn.bitLinear: attn.cProj.forwardBit(merged)
  else: attn.cProj.forward(merged)

proc parameters*[T](attn: CausalSelfAttention[T]): seq[Tensor[T]] =
  attn.cAttn.parameters & attn.cProj.parameters

proc initBlock[T](nEmbd, nHead, blockSize: int, rng: var Rand,
                  dropoutP: float64, bitLinear = false): TransformerBlock[T] =
  TransformerBlock[T](
    ln1: initLayerNorm[T](nEmbd),
    ln2: initLayerNorm[T](nEmbd),
    attn: initAttention[T](nEmbd, nHead, blockSize, rng, bitLinear),
    mlpFc: initLinear[T](nEmbd, 4 * nEmbd, rng),
    mlpProj: initLinear[T](4 * nEmbd, nEmbd, rng),
    dropoutP: dropoutP, bitLinear: bitLinear)

proc forward*[T](blk: TransformerBlock[T], x: Tensor[T],
                 rng: var Rand, training: bool): Tensor[T] =
  var h = x + dropout(blk.attn.forward(blk.ln1.forward(x), rng, training),
                      blk.dropoutP, rng, training)
  let mlpIn = gelu(if blk.bitLinear: blk.mlpFc.forwardBit(blk.ln2.forward(h))
                   else: blk.mlpFc.forward(blk.ln2.forward(h)))
  h = h + dropout(if blk.bitLinear: blk.mlpProj.forwardBit(mlpIn)
                  else: blk.mlpProj.forward(mlpIn),
                  blk.dropoutP, rng, training)
  h

proc parameters*[T](blk: TransformerBlock[T]): seq[Tensor[T]] =
  blk.ln1.parameters & blk.attn.parameters & blk.ln2.parameters &
    blk.mlpFc.parameters & blk.mlpProj.parameters

proc scaleDown[T](t: Tensor[T], factor: float64) =
  for i in 0 ..< t.numel:
    t.setFlat(i, t.getFlat(i) * T(factor))

proc initGPT*[T: float32 | float64](vocabSize, blockSize, nLayer, nHead,
                                    nEmbd: int, rng: var Rand,
                                    dropoutP = 0.0,
                                    bitLinear = false): GPT[T] =
  result = GPT[T](vocabSize: vocabSize, blockSize: blockSize,
                  nLayer: nLayer, nHead: nHead, nEmbd: nEmbd,
                  tokEmb: initEmbedding[T](vocabSize, nEmbd, rng),
                  posEmb: initEmbedding[T](blockSize, nEmbd, rng),
                  lnF: initLayerNorm[T](nEmbd), dropoutP: dropoutP,
                  bitLinear: bitLinear)
  # init estilo GPT-2: embeddings pequenos (0.02)
  scaleDown(result.tokEmb.weight, 0.02)
  scaleDown(result.posEmb.weight, 0.02)
  for _ in 0 ..< nLayer:
    result.blocks.add initBlock[T](nEmbd, nHead, blockSize, rng, dropoutP,
                                   bitLinear)

proc forwardHidden*[T](model: GPT[T], idx: seq[seq[int]],
                       rng: var Rand, training = false): Tensor[T] =
  ## idx: [B, T] -> estados [B, T, nEmbd] antes da cabeça.
  let t = idx[0].len
  doAssert t <= model.blockSize
  var positions = newSeq[int](t)
  for i in 0 ..< t: positions[i] = i
  var h = model.tokEmb.forward(idx) + model.posEmb.forward(positions)
  h = dropout(h, model.dropoutP, rng, training)
  for blk in model.blocks:
    h = blk.forward(h, rng, training)
  model.lnF.forward(h)

proc forward*[T](model: GPT[T], idx: seq[seq[int]],
                 rng: var Rand, training = false): Tensor[T] =
  ## idx: [B, T] -> logits [B, T, vocabSize]
  let h = model.forwardHidden(idx, rng, training)
  # cabeça amarrada ao embedding, achatada pro matmul 2D rápido
  let flat = reshape(h, @[idx.len * idx[0].len, model.nEmbd])
  reshape(matmul(flat, contiguous(model.tokEmb.weight.t)),
          @[idx.len, idx[0].len, model.vocabSize])

proc loss*[T](model: GPT[T], idx, targets: seq[seq[int]],
              rng: var Rand, training = true): Tensor[T] =
  ## Cabeça + cross-entropy fundidos (linearCrossEntropyLoss):
  ## sem materializar logits/probs/dlogits em buffers separados
  ## nem copiar o peso transposto a cada step. Loss equivalente
  ## à composição antiga (ver tensor.nim).
  let h = model.forwardHidden(idx, rng, training)
  var flatTargets: seq[int]
  for row in targets: flatTargets.add row
  linearCrossEntropyLoss(
    reshape(h, @[idx.len * idx[0].len, model.nEmbd]),
    model.tokEmb.weight, flatTargets)

proc cuda*[T](model: GPT[T]): GPT[T] =
  ## Cópia do modelo com parâmetros (e máscara causal) na GPU, como
  ## folhas persistentes: forward/backward/treino rodam em CUDA,
  ## índices sobem por chamada. O modelo CPU original fica intacto.
  result = model
  result.tokEmb.weight = cudaLeaf(model.tokEmb.weight)
  result.posEmb.weight = cudaLeaf(model.posEmb.weight)
  result.lnF.weight = cudaLeaf(model.lnF.weight)
  result.lnF.bias = cudaLeaf(model.lnF.bias)
  for i in 0 ..< result.blocks.len:
    let blk = model.blocks[i]
    result.blocks[i].ln1.weight = cudaLeaf(blk.ln1.weight)
    result.blocks[i].ln1.bias = cudaLeaf(blk.ln1.bias)
    result.blocks[i].ln2.weight = cudaLeaf(blk.ln2.weight)
    result.blocks[i].ln2.bias = cudaLeaf(blk.ln2.bias)
    result.blocks[i].attn.cAttn.weight = cudaLeaf(blk.attn.cAttn.weight)
    result.blocks[i].attn.cAttn.bias = cudaLeaf(blk.attn.cAttn.bias)
    result.blocks[i].attn.cProj.weight = cudaLeaf(blk.attn.cProj.weight)
    result.blocks[i].attn.cProj.bias = cudaLeaf(blk.attn.cProj.bias)
    result.blocks[i].attn.mask = cudaLeaf(blk.attn.mask)
    result.blocks[i].mlpFc.weight = cudaLeaf(blk.mlpFc.weight)
    result.blocks[i].mlpFc.bias = cudaLeaf(blk.mlpFc.bias)
    result.blocks[i].mlpProj.weight = cudaLeaf(blk.mlpProj.weight)
    result.blocks[i].mlpProj.bias = cudaLeaf(blk.mlpProj.bias)

proc parameters*[T](model: GPT[T]): seq[Tensor[T]] =
  result = model.tokEmb.parameters & model.posEmb.parameters
  for blk in model.blocks:
    result.add blk.parameters
  result.add model.lnF.parameters

proc numParams*[T](model: GPT[T]): int =
  for p in model.parameters:
    result += p.numel

proc stateDict*[T](model: GPT[T]): seq[(string, Tensor[T])] =
  result = @[("tokEmb.weight", model.tokEmb.weight),
             ("posEmb.weight", model.posEmb.weight)]
  for i, blk in model.blocks:
    let prefix = "blocks." & $i & "."
    result.add (prefix & "ln1.weight", blk.ln1.weight)
    result.add (prefix & "ln1.bias", blk.ln1.bias)
    result.add (prefix & "attn.cAttn.weight", blk.attn.cAttn.weight)
    result.add (prefix & "attn.cAttn.bias", blk.attn.cAttn.bias)
    result.add (prefix & "attn.cProj.weight", blk.attn.cProj.weight)
    result.add (prefix & "attn.cProj.bias", blk.attn.cProj.bias)
    result.add (prefix & "ln2.weight", blk.ln2.weight)
    result.add (prefix & "ln2.bias", blk.ln2.bias)
    result.add (prefix & "mlpFc.weight", blk.mlpFc.weight)
    result.add (prefix & "mlpFc.bias", blk.mlpFc.bias)
    result.add (prefix & "mlpProj.weight", blk.mlpProj.weight)
    result.add (prefix & "mlpProj.bias", blk.mlpProj.bias)
  result.add ("lnF.weight", model.lnF.weight)
  result.add ("lnF.bias", model.lnF.bias)

proc generate*[T](model: GPT[T], prompt: seq[int], maxNewTokens: int,
                  rng: var Rand, temperature = 0.8,
                  topK = 0): seq[int] =
  ## Amostragem autoregressiva; devolve prompt + tokens gerados.
  ## temperature <= 0 vira greedy (argmax).
  result = prompt
  for _ in 0 ..< maxNewTokens:
    let start = max(0, result.len - model.blockSize)
    let context = result[start .. ^1]
    let logits = model.forward(@[context], rng, training = false)
    let t = context.len
    let flat = logits.data  # baixa uma vez (GPU: 1 memcpy, não vocab)
    var scores = newSeq[float64](model.vocabSize)
    for v in 0 ..< model.vocabSize:
      scores[v] = float64(flat[(t - 1) * model.vocabSize + v])
    freeGraph(logits)
    var next: int
    if temperature <= 0.0:
      next = 0
      for v in 1 ..< model.vocabSize:
        if scores[v] > scores[next]: next = v
    else:
      for v in 0 ..< scores.len:
        scores[v] /= temperature
      if topK > 0 and topK < scores.len:
        var sorted = scores
        sorted.sort(Descending)
        let threshold = sorted[topK - 1]
        for v in 0 ..< scores.len:
          if scores[v] < threshold:
            scores[v] = -Inf
      let mx = max(scores)
      var total = 0.0
      for v in 0 ..< scores.len:
        scores[v] = exp(scores[v] - mx)
        total += scores[v]
      var draw = rng.rand(total)
      next = scores.high
      for v in 0 ..< scores.len:
        draw -= scores[v]
        if draw <= 0.0:
          next = v
          break
    result.add next
