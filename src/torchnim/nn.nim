## torchnim/nn — camadas e losses, no espírito do torch.nn.
## Linear mora no módulo tensor (fase 0); aqui entram Conv2d, pooling,
## Embedding, LayerNorm, Dropout e CrossEntropy.
import std/[math, random]
import ./tensor

# Kernel da inferência BitLinear empacotada em C emitido: decodifica
# os códigos de 2 bits (-1/0/+1) direto no FMA, sem materializar o
# peso float (antes: unpack escalar em Nim + matmul, ~208 cpu_ms num
# 4096x4096 m=1 contra ~15 do matmul float). m <= 4 funde decode+FMA
# com um acumulador vetorial por linha de x; m maior decodifica a
# matriz inteira vetorizado e cai no GEMM existente. A ordem de soma
# muda contra o caminho antigo (acumuladores vetoriais): diferença
# de arredondamento float, declarada no bench/README.
{.emit: """
#if defined(__AVX2__) && !defined(_MSC_VER)
#include <immintrin.h>
#define TN_NN_AVX2 1
#endif
/* Decodifica 8 codigos (2 bytes) para float -1/0/+1. */
#ifdef TN_NN_AVX2
static __m256 tn_dec8(const unsigned char* p) {
  unsigned w = (unsigned)p[0] | ((unsigned)p[1] << 8);
  __m256i v = _mm256_set1_epi32((int)w);
  __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
  __m256i code = _mm256_and_si256(_mm256_srlv_epi32(v, sh),
                                  _mm256_set1_epi32(3));
  return _mm256_cvtepi32_ps(
    _mm256_sub_epi32(code, _mm256_set1_epi32(1)));
}
static float tn_hsum256(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                        _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}
#endif
/* out[mi*rows + r] = scale[r] * sum_c q[r,c]*x[mi,c] + bias[r],
   q do pacote de 2 bits (indice i=r*cols+c, byte i/4, shift
   2*(i%4), codigo q+1). Exige cols % 4 == 0 (linha alinhada em
   byte) e m <= 4. */
static void tn_packed_ternary_f32(const unsigned char* __restrict__ pk,
    const float* __restrict__ x, const float* __restrict__ scales,
    const float* __restrict__ bias, float* __restrict__ out,
    int m, int rows, int cols) {
  int rowBytes = cols / 4;
  for (int r = 0; r < rows; r++) {
    const unsigned char* prow = pk + (long)r * rowBytes;
    float acc[4] = {0, 0, 0, 0};
    int c = 0;
#ifdef TN_NN_AVX2
    __m256 vacc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                      _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (; c + 8 <= cols; c += 8) {
      __m256 q = tn_dec8(prow + c / 4);
      for (int mi = 0; mi < m; mi++)
        vacc[mi] = _mm256_fmadd_ps(
          q, _mm256_loadu_ps(x + (long)mi * cols + c), vacc[mi]);
    }
    for (int mi = 0; mi < m; mi++) acc[mi] = tn_hsum256(vacc[mi]);
#endif
    for (; c < cols; c++) {
      int code = (prow[c / 4] >> (2 * (c % 4))) & 3;
      float q = (float)(code - 1);
      if (q != 0.0f)
        for (int mi = 0; mi < m; mi++)
          acc[mi] += q * x[(long)mi * cols + c];
    }
    for (int mi = 0; mi < m; mi++)
      out[(long)mi * rows + r] = acc[mi] * scales[r] + bias[r];
  }
}
/* Decodifica a matriz inteira p/ float ja multiplicada pela escala
   da linha (caminho m grande: decode vetorizado + GEMM). */
static void tn_unpack_ternary_f32(const unsigned char* __restrict__ pk,
    const float* __restrict__ scales, float* __restrict__ out,
    int rows, int cols) {
  for (int r = 0; r < rows; r++) {
    float sc = scales[r];
    const unsigned char* prow = pk + (long)r * (cols / 4);
    float* orow = out + (long)r * cols;
    int c = 0;
#ifdef TN_NN_AVX2
    __m256 vsc = _mm256_set1_ps(sc);
    for (; c + 8 <= cols; c += 8)
      _mm256_storeu_ps(orow + c,
                       _mm256_mul_ps(tn_dec8(prow + c / 4), vsc));
#endif
    for (; c < cols; c++) {
      int code = (prow[c / 4] >> (2 * (c % 4))) & 3;
      orow[c] = (float)(code - 1) * sc;
    }
  }
}
""".}

proc tnPackedTernaryF32(pk: ptr byte, x, scales, bias,
                        outp: ptr UncheckedArray[float32],
                        m, rows, cols: cint)
  {.importc: "tn_packed_ternary_f32", nodecl.}
proc tnUnpackTernaryF32(pk: ptr byte, scales,
                        outp: ptr UncheckedArray[float32],
                        rows, cols: cint)
  {.importc: "tn_unpack_ternary_f32", nodecl.}

# ------------------------------------------------------------------ Conv2d

type
  Conv2d*[T: float32 | float64] = object
    weight*: Tensor[T]  ## [outChannels, inChannels, kh, kw]
    bias*: Tensor[T]    ## [outChannels]
    stride*: int
    padding*: int

proc initConv2d*[T: float32 | float64](inChannels, outChannels, kernelSize: int,
                                       rng: var Rand, stride = 1,
                                       padding = 0): Conv2d[T] =
  ## Init uniforme estilo PyTorch: U(-k, k), k = 1/sqrt(fan_in).
  let fanIn = inChannels * kernelSize * kernelSize
  let k = 1.0 / sqrt(fanIn.float64)
  var w = newSeq[T](outChannels * fanIn)
  for i in 0 ..< w.len:
    w[i] = T(rng.rand(2.0 * k) - k)
  var b = newSeq[T](outChannels)
  for i in 0 ..< b.len:
    b[i] = T(rng.rand(2.0 * k) - k)
  Conv2d[T](weight: tensor(w, @[outChannels, inChannels, kernelSize,
                                 kernelSize], true),
            bias: tensor(b, @[outChannels], true),
            stride: stride, padding: padding)

proc conv2d*[T](inChannels, outChannels, kernelSize: int, rng: var Rand,
                stride = 1, padding = 0): Conv2d[float64] =
  initConv2d[float64](inChannels, outChannels, kernelSize, rng, stride, padding)

proc forward*[T](c: Conv2d[T], x: Tensor[T]): Tensor[T] =
  ## x: [N, Cin, H, W] -> [N, Cout, Hout, Wout], via im2col + matmul
  ## (o autograd atravessa o gather e o matmul sozinho).
  doAssert x.ndim == 4
  let (n, cin, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
  let cout = c.weight.shape[0]
  doAssert c.weight.shape[1] == cin
  let kh = c.weight.shape[2]
  let kw = c.weight.shape[3]
  let hout = (h + 2 * c.padding - kh) div c.stride + 1
  let wout = (w + 2 * c.padding - kw) div c.stride + 1
  doAssert hout > 0 and wout > 0
  # im2col: linhas = posições de saída, colunas = janela achatada
  var indices = newSeq[int](n * hout * wout * cin * kh * kw)
  var pos = 0
  for ni in 0 ..< n:
    for ho in 0 ..< hout:
      for wo in 0 ..< wout:
        for ci in 0 ..< cin:
          for ki in 0 ..< kh:
            let hi = ho * c.stride + ki - c.padding
            for kj in 0 ..< kw:
              let wi = wo * c.stride + kj - c.padding
              indices[pos] = if hi >= 0 and hi < h and wi >= 0 and wi < w:
                               ((ni * cin + ci) * h + hi) * w + wi
                             else: -1
              inc pos
  let col = gatherFlat(x, indices, @[n * hout * wout, cin * kh * kw])
  let wmat = reshape(c.weight, @[cout, cin * kh * kw]).t
  let outFlat = matmul(col, wmat) + c.bias        # [N*Hout*Wout, Cout]
  permute(reshape(outFlat, @[n, hout, wout, cout]), @[0, 3, 1, 2])

proc parameters*[T](c: Conv2d[T]): seq[Tensor[T]] = @[c.weight, c.bias]

proc cuda*[T](c: Conv2d[T]): Conv2d[T] =
  ## Move peso/bias para a GPU (float32); o forward roda o im2col
  ## (gatherFlat CUDA) + matmul na placa.
  Conv2d[T](weight: cudaLeaf(c.weight), bias: cudaLeaf(c.bias),
            stride: c.stride, padding: c.padding)

# ----------------------------------------------------------------- pooling

proc pool2d[T](x: Tensor[T], kernel, stride: int,
               isMax: bool): Tensor[T] =
  doAssert x.ndim == 4
  let (n, ch, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
  let hout = (h - kernel) div stride + 1
  let wout = (w - kernel) div stride + 1
  doAssert hout > 0 and wout > 0
  var data = newSeq[T](n * ch * hout * wout)
  var argmaxIdx = newSeq[int](data.len)
  for ni in 0 ..< n:
    for ci in 0 ..< ch:
      for ho in 0 ..< hout:
        for wo in 0 ..< wout:
          let outFlat = ravel(@[ni, ci, ho, wo], @[n, ch, hout, wout])
          var best = T(-Inf)
          var total = T(0)
          for ki in 0 ..< kernel:
            for kj in 0 ..< kernel:
              let inFlat = ravel(@[ni, ci, ho * stride + ki,
                                   wo * stride + kj], x.shape)
              let v = x.getFlat(inFlat)
              total += v
              if v > best:
                best = v
                argmaxIdx[outFlat] = inFlat
          data[outFlat] = if isMax: best
                          else: total / T(kernel * kernel)
  node(@[n, ch, hout, wout], data, [x], proc (grad: seq[T]) =
    if x.requiresGrad:
      if isMax:
        for i in 0 ..< grad.len:
          x.grad[argmaxIdx[i]] += grad[i]
      else:
        # média: cada janela distribui grad/(k*k) pros seus elementos
        for ni in 0 ..< n:
          for ci in 0 ..< ch:
            for ho in 0 ..< hout:
              for wo in 0 ..< wout:
                let g = grad[ravel(@[ni, ci, ho, wo],
                                   @[n, ch, hout, wout])] / T(kernel * kernel)
                for ki in 0 ..< kernel:
                  for kj in 0 ..< kernel:
                    x.grad[ravel(@[ni, ci, ho * stride + ki,
                                   wo * stride + kj], x.shape)] += g)

proc maxPool2d*[T](x: Tensor[T], kernel: int, stride = -1): Tensor[T] =
  pool2d(x, kernel, if stride < 0: kernel else: stride, true)

proc avgPool2d*[T](x: Tensor[T], kernel: int, stride = -1): Tensor[T] =
  pool2d(x, kernel, if stride < 0: kernel else: stride, false)

proc flatten*[T](x: Tensor[T], startDim = 1): Tensor[T] =
  ## [N, ...] -> [N, resto], como `torch.flatten(x, 1)`.
  let nd = normalizeDim(startDim, x.ndim)
  var shape = x.shape[0 ..< nd]
  var rest = 1
  for i in nd ..< x.ndim: rest *= x.shape[i]
  shape.add rest
  reshape(x, shape)

# --------------------------------------------------------------- Embedding

type
  Embedding*[T: float32 | float64] = object
    weight*: Tensor[T]  ## [numEmbeddings, embeddingDim]

proc initEmbedding*[T: float32 | float64](numEmbeddings, embeddingDim: int,
                                          rng: var Rand): Embedding[T] =
  Embedding[T](weight: randn[T](@[numEmbeddings, embeddingDim], rng, 1.0, true))

proc forward*[T](e: Embedding[T], indices: openArray[int]): Tensor[T] =
  ## indices: [n] -> [n, embeddingDim]. Índice repetido acumula grad.
  indexSelect(e.weight, 0, indices)

proc forward*[T](e: Embedding[T], indices: seq[seq[int]]): Tensor[T] =
  ## indices: [batch, seq] -> [batch, seq, embeddingDim].
  var flat: seq[int]
  for row in indices: flat.add row
  reshape(indexSelect(e.weight, 0, flat),
          @[indices.len, indices[0].len, e.weight.shape[1]])

proc parameters*[T](e: Embedding[T]): seq[Tensor[T]] = @[e.weight]

# --------------------------------------------------------------- LayerNorm

type
  LayerNorm*[T: float32 | float64] = object
    weight*: Tensor[T]  ## gamma [normalizedShape]
    bias*: Tensor[T]    ## beta  [normalizedShape]
    eps*: float64

proc initLayerNorm*[T: float32 | float64](normalizedShape: int,
                                          eps = 1e-5): LayerNorm[T] =
  LayerNorm[T](weight: ones[T](@[normalizedShape], true),
               bias: zeros[T](@[normalizedShape], true), eps: eps)

proc forward*[T](ln: LayerNorm[T], x: Tensor[T]): Tensor[T] =
  ## Normaliza na última dim: (x - mean) / sqrt(var + eps) * gamma + beta.
  let mu = mean(x, dim = -1, keepdim = true)
  let centered = x - mu
  let variance = mean(centered * centered, dim = -1, keepdim = true)
  centered * pow(variance + ln.eps, -0.5) * ln.weight + ln.bias

proc parameters*[T](ln: LayerNorm[T]): seq[Tensor[T]] = @[ln.weight, ln.bias]

# ----------------------------------------------------------------- Dropout

proc dropout*[T](x: Tensor[T], p: float64, rng: var Rand,
                 training = true): Tensor[T] =
  ## Inverted dropout, como o PyTorch: escala por 1/(1-p) no treino,
  ## identidade na avaliação.
  if not training or p == 0.0:
    return x
  doAssert p > 0.0 and p < 1.0
  var mask = newSeq[T](x.numel)
  let scale = T(1.0 / (1.0 - p))
  for i in 0 ..< mask.len:
    mask[i] = if rng.rand(1.0) >= p: scale else: T(0)
  var maskT = tensor(mask, x.shape)
  if x.device == devCuda:
    maskT = maskT.cuda()
  x * maskT

# ------------------------------------------------------------------ losses

proc crossEntropyLoss*[T](logits: Tensor[T],
                          targets: openArray[int]): Tensor[T] =
  ## logits: [N, classes], targets: classe certa de cada linha.
  ## Equivale a log_softmax + NLL, numericamente estável.
  doAssert logits.ndim == 2 and targets.len == logits.shape[0]
  if logits.device == devCuda:
    return crossEntropyLossCuda(logits, targets)
  let logProbs = logSoftmax(logits, dim = 1)
  var indices = newSeq[int](targets.len)
  for i, t in targets:
    doAssert t >= 0 and t < logits.shape[1]
    indices[i] = i * logits.shape[1] + t
  neg(mean(gatherFlat(logProbs, indices, @[targets.len])))

# ---------------------------------------------------------------- BitLinear
# Pesos ternários {-1, 0, +1} (1,58-bit, estilo BitNet b1.58):
# escala por linha (neurônio de saída) = média dos |w| da linha;
# q = clamp(round(w / escala), -1, 1); peso efetivo = q * escala.
# Treino com STE (straight-through estimator): forward usa o peso
# ternário, backward passa o gradiente direto pro peso mestre float
# via truque Wq + (W - detach(W)). Inferência empacota 2 bits/peso.

type
  BitLinear*[T: float32 | float64] = object
    weight*: Tensor[T]  ## mestre float [outFeatures, inFeatures]
    bias*: Tensor[T]    ## [outFeatures]

  PackedBitLinear*[T: float32 | float64] = object
    packed*: seq[byte]  ## 2 bits por peso (código q+1 em 0..2)
    scales*: seq[T]     ## uma escala por linha de saída
    bias*: seq[T]
    inFeatures*: int
    outFeatures*: int

proc initBitLinear*[T: float32 | float64](inFeatures, outFeatures: int,
                                          rng: var Rand): BitLinear[T] =
  let scale = sqrt(2.0 / (inFeatures + outFeatures).float64)
  BitLinear[T](weight: randn[T](@[outFeatures, inFeatures], rng, scale, true),
               bias: zeros[T](@[outFeatures], true))

proc ternaryScales*[T](w: Tensor[T]): seq[T] =
  ## Escala por linha: média dos |w| (como no BitNet).
  doAssert w.ndim == 2
  let (rows, cols) = (w.shape[0], w.shape[1])
  let data = w.data
  result = newSeq[T](rows)
  for r in 0 ..< rows:
    var s = 0.0
    for c in 0 ..< cols:
      s += abs(float64(data[r * cols + c]))
    result[r] = T(s / cols.float64)

proc ternaryQuantize*[T](w: Tensor[T]): Tensor[T] =
  ## Peso efetivo ternário (sem grafo), no mesmo device de `w`.
  let (rows, cols) = (w.shape[0], w.shape[1])
  let scales = ternaryScales(w)
  let data = w.data
  var q = newSeq[T](data.len)
  for r in 0 ..< rows:
    let sc = float64(scales[r])
    for c in 0 ..< cols:
      let v = if sc == 0: 0.0
              else: clamp(round(float64(data[r * cols + c]) / sc),
                          -1.0, 1.0)
      q[r * cols + c] = T(v * sc)
  let qt = tensor(q, @[rows, cols])
  if w.device == devCuda: qt.cuda() else: qt

proc forward*[T](l: BitLinear[T], x: Tensor[T]): Tensor[T] =
  ## x: [..., inFeatures] -> [..., outFeatures], STE no peso.
  let wq = ternaryQuantize(l.weight)
  let wSte = wq + (l.weight - detach(l.weight))
  let lin = Linear[T](weight: contiguous(wSte.t), bias: l.bias)
  lin.forward(x)

proc forwardBit*[T](l: Linear[T], x: Tensor[T]): Tensor[T] =
  ## Linear comum rodando como BitLinear 1,58-bit: peso [in, out]
  ## ternarizado por coluna de saída (escala = média |w| da coluna),
  ## STE no backward. É o caminho do transformer BitNet: mesmos
  ## parâmetros, forward com peso ternário.
  let wT = contiguous(l.weight.t)          # [out, in]
  let wq = ternaryQuantize(wT)
  let wSte = contiguous((wq + (wT - detach(wT))).t)
  Linear[T](weight: wSte, bias: l.bias).forward(x)

proc parameters*[T](l: BitLinear[T]): seq[Tensor[T]] =
  @[l.weight, l.bias]

proc packWeights*[T](l: BitLinear[T]): PackedBitLinear[T] =
  ## Empacota os pesos ternários em 2 bits/peso + escalas + bias.
  let (rows, cols) = (l.weight.shape[0], l.weight.shape[1])
  let scales = ternaryScales(l.weight)
  let data = l.weight.data
  var packed = newSeq[byte]((rows * cols + 3) div 4)
  for r in 0 ..< rows:
    let sc = float64(scales[r])
    for c in 0 ..< cols:
      let i = r * cols + c
      let q = if sc == 0: 0
              else: int(clamp(round(float64(data[i]) / sc), -1.0, 1.0))
      packed[i div 4] = packed[i div 4] or
        byte((q + 1) shl (2 * (i mod 4)))
  PackedBitLinear[T](packed: packed, scales: scales, bias: l.bias.data,
                     inFeatures: cols, outFeatures: rows)

proc packedBytes*[T](p: PackedBitLinear[T]): int =
  p.packed.len + (p.scales.len + p.bias.len) * sizeof(T)

proc floatBytes*[T](p: PackedBitLinear[T]): int =
  (p.inFeatures * p.outFeatures + p.outFeatures) * sizeof(T)

proc unpackWeights*[T](p: PackedBitLinear[T]): Tensor[T] =
  ## Reconstrói o peso efetivo ternário [out, in] a partir do pacote.
  var q = newSeq[T](p.inFeatures * p.outFeatures)
  for r in 0 ..< p.outFeatures:
    for c in 0 ..< p.inFeatures:
      let i = r * p.inFeatures + c
      let code = int((p.packed[i div 4] shr (2 * (i mod 4))) and 3'u8)
      q[i] = T(float64(code - 1) * float64(p.scales[r]))
  tensor(q, @[p.outFeatures, p.inFeatures])

proc forwardPacked*[T](p: PackedBitLinear[T], x: Tensor[T]): Tensor[T] =
  ## Inferência a partir do pacote de 2 bits/peso. CPU float32 sem
  ## gradiente e x 2D contíguo: kernel direto do pacote (m <= 4) ou
  ## decode vetorizado + GEMM (m maior), sem materializar peso via
  ## laço escalar. Demais casos: dequant + matmul como antes.
  when T is float32:
    if x.device == devCpu and not x.requiresGrad and x.ndim == 2 and
       x.isContiguous and x.shape[1] == p.inFeatures and
       p.inFeatures mod 4 == 0 and p.packed.len > 0:
      let m = x.shape[0]
      let pk = cast[ptr byte](addr p.packed[0])
      let scales = cast[ptr UncheckedArray[float32]](
        addr p.scales[0])
      if m <= 4:
        result = zeros[float32](@[m, p.outFeatures])
        let bias = cast[ptr UncheckedArray[float32]](
          addr p.bias[0])
        tnPackedTernaryF32(pk, x.dataPtr, scales, bias,
                           result.dataPtr, m.cint,
                           p.outFeatures.cint, p.inFeatures.cint)
        return result
      var w = zeros[float32](@[p.outFeatures, p.inFeatures])
      tnUnpackTernaryF32(pk, scales, w.dataPtr,
                         p.outFeatures.cint, p.inFeatures.cint)
      return matmul(x, contiguous(w.t)) + tensor(p.bias)
  var w = unpackWeights(p)
  var b = tensor(p.bias)
  if x.device == devCuda:
    w = w.cuda()
    b = b.cuda()
  matmul(x, contiguous(w.t)) + b
