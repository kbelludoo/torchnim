## torchnim — núcleo tipo PyTorch em Nim puro.
##
## Fase 1: Tensor N-d genérico (float32/float64) com shape/strides/offset,
## views que compartilham storage (transpose, permute, reshape, slice,
## select, squeeze/unsqueeze, expand), broadcasting geral nas ops
## elementwise, reduções, softmax, cat, matmul 2D e em lote (batch com
## broadcasting), autograd reverse-mode, Linear e SGD.
## Sem Python, sem libtorch, sem dependência nenhuma além da stdlib.
##
## A API imita o PyTorch onde isso ajuda quem vem de lá:
##   let loss = mseLoss(model.forward(x), y)
##   zeroGrad(params); loss.backward(); sgdStep(params, lr)
##
## Backend CUDA (float32/float64): `t.cuda()` / `t.cpu()` / `t.device`, com
## dispatch GPU em unary/binary (mesmo shape e bias), matmul 2D e em
## lote, softmax na última dim, sum/mean, mseLoss, embedding
## (indexSelect dim 0), cross-entropy fundida e views/contiguous
## strided na GPU — o suficiente p/ treinar o GPT inteiro na GPU.
## Gradiente mora na GPU durante o backward e é sincronizado para
## `grad` (seq CPU) no fim (desligável com `setSyncAllGrads(false)`
## p/ treino longo). Intermediários GPU são liberados p/ um cache com
## free-list no fim do backward/freeGraph: depois disso os dados dos
## intermediários não são mais válidos (o loss raiz sobrevive ao
## backward). Limitações: sem ops in-place com autograd.

import std/[math, random, sequtils, sets, strformat, strutils]
import ./cuda as cudabackend
when defined(torchnimMiniIa):
  import ./matmul_observer

# Fase 4 (performance CPU): kernels em C emitido com threads no matmul
# (elementwise com threads foi medido e piorou: é limitado por memória)
# e AVX2/FMA em x86_64, com AVX-512 quando ele mede mais rápido que o
# AVX2 na máquina (sonda no primeiro GEMM grande; TORCHNIM_GEMM=avx2|
# avx512 força). No Linux as threads são um pool próprio de pthreads
# com espera passiva: o spin do OpenMP/libgomp queimava cpu-time e
# roubava núcleo em máquina disputada (medido; ver o emit do GEMM).
# Fora do Linux segue OpenMP. Compilar com -d:torchnimNoThreads
# desliga as threads; -d:torchnimNoAvx2 desliga AVX2/FMA (CPU
# anterior a ~2013). Sem as flags o código continua correto, só mais
# lento. macOS fica fora das threads (clang sem libomp padrão).
# Número de threads: OMP_NUM_THREADS ou núcleos online.
#
# Elementwise/redução CPU: op sem gradiente NÃO monta grafo nem aloca
# grad (como inferência no PyTorch) — antes cada saída segurava um
# ciclo nó<->closure com data+grad zerados, e um laço de inferência
# acumulava ~3x o tamanho da saída por iteração até o coletor ORC
# passar (medido: add 8M f32, RSS +96 MB/rep e cpu_ms ~199 contra
# ~10 com freeGraph manual). Saída que o kernel sobrescreve inteira
# nasce sem zero (newSeqUninit). Transcendentais (tanh/exp/log e os
# compostos sigmoid/gelu/softmax) usam libmvec no Linux/glibc
# (dlopen, fallback escalar; erro ~1 ulp contra o libm
# escalar, como o Sleef do PyTorch; TORCHNIM_NO_VEC_MATH=1 desliga):
# variantes AVX-512 (16 vias f32) quando CPUID+símbolos permitem
# (TORCHNIM_NO_VEC512=1 força AVX2), senão AVX2. Binária
# mesmo-shape com faixa >= 1M elementos usa NT store na saída
# (TORCHNIM_NO_NT=1 desliga).
# Soma grande vetoriza com acumuladores em registrador: a ordem de
# soma muda (erro menor ou igual ao da soma sequencial, em geral).
when not defined(vcc) and not defined(macosx) and
     not defined(torchnimNoThreads):
  {.passC: "-fopenmp".}
  {.passL: "-fopenmp".}
when (defined(amd64) or defined(i386)) and not defined(vcc) and
     not defined(torchnimNoAvx2):
  {.passC: "-mavx2 -mfma".}

type
  Device* = enum
    devCpu = "cpu"
    devCuda = "cuda"

  Storage[T] = ref object
    data: seq[T]           ## CPU; vazio quando o tensor mora na GPU
    dev: ptr T             ## GPU; nil na CPU
    n: int                 ## elementos no storage
    temp: bool             ## intermediário GPU: liberado p/ o cache no
                           ## fim do backward/freeGraph

  Tensor*[T: float32 | float64] = ref object
    id: int
    shape*: seq[int]
    strides*: seq[int]
    offset*: int
    storage: Storage[T]
    grad*: seq[T]          ## sempre contíguo, na ordem lógica do tensor
    gradZero: bool         ## grad sabidamente zerado (zeroGrad/alocação
                           ## nova): backward pode escrever sem acumular.
                           ## Escrita manual em grad depois de zeroGrad
                           ## exige touchGrad (senão é sobrescrita).
    gradDev: ptr T   ## gradiente na GPU (nil até o 1º uso)
    device*: Device
    requiresGrad*: bool
    parents: seq[Tensor[T]]
    backwardFn: proc () {.closure.}
    devScratch: seq[tuple[p: ptr float32, n: int]]
      ## buffers GPU auxiliares da op (índices/targets); voltam ao
      ## cache no fim do backward/freeGraph

  Linear*[T: float32 | float64] = object
    weight*: Tensor[T]     ## [inFeatures, outFeatures]
    bias*: Tensor[T]       ## [outFeatures]

var nextId = 0

proc numel*[T](t: Tensor[T]): int  ## declaração antecipada
proc ndim*[T](t: Tensor[T]): int  ## declaração antecipada

# ------------------------------------------------------------ shape utils

proc numel*(shape: openArray[int]): int =
  result = 1
  for d in shape: result *= d

proc contiguousStrides(shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  var acc = 1
  for i in countdown(shape.high, 0):
    result[i] = acc
    acc *= shape[i]

proc unravel*(flat: int, shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  var rest = flat
  for i in countdown(shape.high, 0):
    result[i] = rest mod shape[i]
    rest = rest div shape[i]

proc ravel*(idx: openArray[int], shape: openArray[int]): int =
  doAssert idx.len == shape.len,
    &"ravel: idx com {idx.len} dims para shape com {shape.len} dims"
  for i in 0 ..< shape.len:
    result = result * shape[i] + idx[i]

proc normalizeDim*(dim, ndim: int): int =
  result = if dim < 0: dim + ndim else: dim
  doAssert result >= 0 and result < ndim, &"dim {dim} fora de {ndim} dims"

proc broadcastShape*(a, b: openArray[int]): seq[int] =
  ## Regras do NumPy/PyTorch: alinha pela direita, dim 1 estica,
  ## dim ausente conta como 1.
  let n = max(a.len, b.len)
  result = newSeq[int](n)
  for i in 0 ..< n:
    let da = if i < n - a.len: 1 else: a[i - (n - a.len)]
    let db = if i < n - b.len: 1 else: b[i - (n - b.len)]
    doAssert da == db or da == 1 or db == 1,
      &"shapes {a} e {b} não fazem broadcast"
    result[i] = max(da, db)

proc broadcastFlat(flat: int, outShape, inShape: openArray[int]): int =
  ## Posição lógica plana no tensor de entrada que alimenta a posição
  ## `flat` da saída broadcast.
  if inShape.len == 0: return 0
  let outIdx = unravel(flat, outShape)
  let shift = outShape.len - inShape.len
  var inIdx = newSeq[int](inShape.len)
  for i in 0 ..< inShape.len:
    inIdx[i] = if inShape[i] == 1: 0 else: outIdx[shift + i]
  ravel(inIdx, inShape)

# --------------------------------------------------------------- criação

proc newTensor[T](shape: seq[int], storage: Storage[T], strides: seq[int],
                  offset: int, requiresGrad: bool,
                  device = devCpu): Tensor[T] =
  inc nextId
  # grad nasce preguiçoso (vazio, como o `.grad is None` do
  # PyTorch): alocar+zerar grad de todo intermediário custava
  # ~104 cpu_ms num mul 4096x1024 com gradiente (page faults de
  # alocação nova a cada op). `ensureGrad` materializa sob
  # demanda (backward garante em todo o grafo, zeroGrad,
  # otimizador, gradPtr).
  Tensor[T](id: nextId, shape: shape, strides: strides, offset: offset,
            storage: storage,
            grad: newSeq[T](),
            device: device, requiresGrad: requiresGrad)

proc ensureGrad*[T](t: Tensor[T]) =
  ## Garante `t.grad` alocado e zerado se ainda não existir.
  if t.grad.len != t.numel:
    t.grad = newSeq[T](t.numel)
    t.gradZero = true

proc touchGrad*[T](t: Tensor[T]) =
  ## Marca o grad como sujo: chame após escrever em `t.grad` à mão
  ## (depois de zeroGrad) para o backward acumular em vez de
  ## sobrescrever.
  t.gradZero = false

proc gradIsZero*[T](t: Tensor[T]): bool =
  ## O grad está sabidamente zerado (backward pode sobrescrever).
  t.gradZero and t.grad.len == t.numel

proc gradAddr[T](t: Tensor[T]): ptr UncheckedArray[T] =
  ## Endereço do grad, ou nil se não alocado (pai sem gradiente:
  ## kernel de backward não dereferencia o lado desligado).
  if t.grad.len == 0:
    nil
  else:
    cast[ptr UncheckedArray[T]](addr t.grad[0])

template attachGraph[T](res: Tensor[T], ps: openArray[Tensor[T]],
                        body: untyped) =
  ## Liga `res` aos pais só quando o grafo pode ser usado: saída com
  ## gradiente, ou qualquer lado na GPU (o backward/freeGraph é quem
  ## devolve o storage temporário ao cache do allocator CUDA).
  ## Sem gradiente na CPU não há parents nem closure: nada de ciclo
  ## nó<->closure segurando a saída até o coletor ORC passar, e a
  ## memória volta por refcount assim que o usuário solta o tensor.
  ## O corpo é o backward; `outT` (= res) fica disponível nele.
  var tnNeedGraph = res.requiresGrad or res.device == devCuda
  if not tnNeedGraph:
    for tnP in ps:
      if tnP.device == devCuda:
        tnNeedGraph = true
        break
  if tnNeedGraph:
    res.parents = @ps
    let outT {.inject.} = res
    res.backwardFn = proc () =
      body

proc fromData[T](shape: seq[int], data: sink seq[T],
                 requiresGrad = false): Tensor[T] =
  # `sink`: sem ele, passar a saída de uma op p/ cá copiava o
  # buffer inteiro (32 MiB num add 8M f32). Medido em 2026-12-30:
  # alocar+liberar `empty` 8M em laço custava ~4,8 cpu_ms/rep com
  # a cópia e ~0,0003 sem — o gargalo das ops puras era essa
  # cópia escondida, não kernel nem alocação. Cache de buffers
  # CPU por tamanho (free-list no destrutor do storage) foi
  # implementado e medido na mesma fatia e PIOROU (silu 4M
  # 3,9 -> 7,2 cpu_ms; cadeia mul+add +18%): o alocador do Nim já
  # reusa os chunks grandes e o cache só fixava as mesmas páginas
  # físicas contra os fluxos de entrada (conflito de cache com
  # tamanhos potência de 2). Não reintroduzir sem medir.
  doAssert data.len == numel(shape)
  let n = data.len
  newTensor(shape, Storage[T](data: move(data), n: n),
            contiguousStrides(shape), 0, requiresGrad)

# ------------------------------------------------------------ device/CUDA

proc isCuda*[T](t: Tensor[T]): bool = t.device == devCuda

proc devPtr[T](t: Tensor[T]): ptr T =
  doAssert t.device == devCuda and t.isContiguous
  doAssert t.storage.dev != nil,
    "tensor CUDA com storage já liberado (freeDev/backward)"
  cudabackend.devOffset(t.storage.dev, t.offset)

proc freeDev*[T](t: Tensor[T]) =
  ## Devolve o storage GPU ao cache do allocator e marca o tensor
  ## como liberado (uso posterior falha com assert claro, não com
  ## illegal memory access). Para lote descartável subido com
  ## `cuda()` a cada step. Views compartilham storage: liberar uma
  ## libera todas.
  if t.device == devCuda and t.storage.dev != nil:
    cudabackend.devFree(t.storage.dev, t.storage.n)
    t.storage.dev = nil
  if t.gradDev != nil:
    cudabackend.devFree(t.gradDev, t.numel)
    t.gradDev = nil

proc fromDevData[T: float32 | float64](shape: seq[int], dev: ptr T,
                    requiresGrad = false, temp = true): Tensor[T] =
  ## `temp`: intermediário de op, liberado no fim do backward/freeGraph.
  ## Parâmetros e cópias do usuário usam temp=false.
  newTensor[T](shape, Storage[T](dev: dev, n: numel(shape), temp: temp),
            contiguousStrides(shape), 0, requiresGrad, devCuda)

proc ensureGradDev[T](t: Tensor[T]): ptr T =
  doAssert t.device == devCuda
  if t.gradDev == nil:
    t.gradDev = cudabackend.devAlloc[T](t.numel)
    cudabackend.devZero(t.gradDev, t.numel)
  t.gradDev

proc syncGrad*[T](t: Tensor[T]) =
  ## Baixa o gradiente da GPU para `t.grad` (seq CPU).
  if t.device == devCuda and t.gradDev != nil:
    t.grad = cudabackend.devDownload(t.gradDev, t.numel).mapIt(T(it))

proc data*[T](t: Tensor[T]): seq[T]  ## declaração antecipada
proc contiguous*[T](t: Tensor[T]): Tensor[T]  ## declaração antecipada

proc cuda*[T](t: Tensor[T]): Tensor[T] =
  ## Cópia diferenciável para a GPU. Já na GPU: devolve `t`.
  if t.device == devCuda:
    return t
  let src = contiguous(t)
  # Cópia do usuário é persistente (temp=false), com ou sem
  # gradiente: ela é reusada entre steps (x/y de treino) e o
  # backward não pode liberar o storage dela. Marcar entrada sem
  # gradiente como temp fazia o 2º step ler ponteiro nulo
  # (illegal memory access, achado pelo compute-sanitizer no
  # test_cuda). Lote descartável: libere com `freeDev` no fim do
  # step para o buffer voltar ao cache do allocator.
  result = fromDevData[T](src.shape, cudabackend.devUpload(src.data),
                       src.requiresGrad, temp = false)
  attachGraph(result, [src]):
    if src.requiresGrad:
      let g = cudabackend.devDownload(ensureGradDev(outT), outT.numel)
      for i in 0 ..< g.len:
        src.grad[i] += g[i]

proc cudaLeaf*[T](t: Tensor[T]): Tensor[T] =
  ## Como `cuda()`, mas folha persistente sem grafo: é o caminho dos
  ## parâmetros de um modelo (sem baixar gradiente p/ a cópia CPU a
  ## cada backward). Já na GPU: devolve `t`.
  if t.device == devCuda:
    return t
  let src = contiguous(t)
  fromDevData[T](src.shape, cudabackend.devUpload(src.data),
                 src.requiresGrad, temp = false)

proc cpu*[T](t: Tensor[T]): Tensor[T] =
  ## Cópia diferenciável para a CPU. Já na CPU: devolve `t`.
  if t.device == devCpu:
    return t
  result = fromData(t.shape, t.data, t.requiresGrad)
  attachGraph(result, [t]):
    if t.requiresGrad:
      let g = cudabackend.devUpload(outT.grad)
      cudabackend.tnCudaAxpy(T(1), g, ensureGradDev(t), t.numel.cint)
      cudabackend.devFree(g, outT.numel)

proc detach*[T](t: Tensor[T]): Tensor[T] =
  ## Cópia sem grafo (como `tensor.detach()`), no mesmo device.
  if t.device == devCuda:
    let src = contiguous(t)
    let dev = cudabackend.devAlloc[T](src.numel)
    cudabackend.devCopy(dev, devPtr(src), src.numel)
    return fromDevData[T](src.shape, dev, false, temp = false)
  fromData(t.shape, t.data, false)

proc tensor*[T](data: openArray[T], shape: openArray[int],
                requiresGrad = false): Tensor[T] =
  fromData(@shape, @data, requiresGrad)

proc tensor*[T](data: seq[T], requiresGrad = false): Tensor[T] =
  ## Vetor 1D.
  fromData(@[data.len], data, requiresGrad)

proc tensor*[T](data: seq[seq[T]], requiresGrad = false): Tensor[T] =
  ## Matriz 2D a partir de linhas, como `torch.tensor([[..], [..]])`.
  doAssert data.len > 0 and data[0].len > 0
  let cols = data[0].len
  var flat = newSeqOfCap[T](data.len * cols)
  for row in data:
    doAssert row.len == cols, "linhas com tamanhos diferentes"
    flat.add row
  fromData(@[data.len, cols], flat, requiresGrad)

proc scalar*[T](x: T, requiresGrad = false): Tensor[T] =
  fromData(newSeq[int](), @[x], requiresGrad)

proc zeros*[T](shape: openArray[int], requiresGrad = false): Tensor[T] =
  fromData(@shape, newSeq[T](numel(shape)), requiresGrad)

proc zeros*(rows, cols: int, requiresGrad = false): Tensor[float64] =
  zeros[float64](@[rows, cols], requiresGrad)

proc empty*[T](shape: openArray[int]): Tensor[T] =
  ## Como `torch.empty`: aloca sem inicializar (o chamador escreve
  ## todos os elementos antes de ler). Sem gradiente.
  fromData(@shape, newSeqUninit[T](numel(shape)), false)

proc ones*[T](shape: openArray[int], requiresGrad = false): Tensor[T] =
  var data = newSeqUninit[T](numel(shape))
  for i in 0 ..< data.len: data[i] = T(1)
  fromData(@shape, data, requiresGrad)

proc randn*[T](shape: openArray[int], rng: var Rand, scale = 1.0,
               requiresGrad = false): Tensor[T] =
  var data = newSeqUninit[T](numel(shape))
  for i in 0 ..< data.len:
    data[i] = T(rng.gauss(mu = 0.0, sigma = scale))
  fromData(@shape, data, requiresGrad)

proc randn*(rows, cols: int, rng: var Rand, scale = 1.0,
            requiresGrad = false): Tensor[float64] =
  randn[float64](@[rows, cols], rng, scale, requiresGrad)

# --------------------------------------------------------------- acesso

proc ndim*[T](t: Tensor[T]): int = t.shape.len
proc numel*[T](t: Tensor[T]): int = numel(t.shape)
proc rows*[T](t: Tensor[T]): int =
  doAssert t.ndim == 2; t.shape[0]
proc cols*[T](t: Tensor[T]): int =
  doAssert t.ndim == 2; t.shape[1]

proc isContiguous*[T](t: Tensor[T]): bool =
  var expected = 1
  for i in countdown(t.shape.high, 0):
    if t.shape[i] != 1 and t.strides[i] != expected:
      return false
    expected *= t.shape[i]
  true

proc storageIndex[T](t: Tensor[T], idx: openArray[int]): int =
  result = t.offset
  for i in 0 ..< idx.len:
    result += idx[i] * t.strides[i]

proc `[]`*[T](t: Tensor[T], idx: varargs[int]): T =
  doAssert idx.len == t.ndim
  t.getFlat(ravel(idx, t.shape))

proc dataPtr*[T](t: Tensor[T]): ptr UncheckedArray[T]
  ## declaração antecipada; definição no fim do módulo

proc getFlat*[T](t: Tensor[T], flat: int): T
  ## declaração antecipada (usada por `[]`)

proc getFlat*[T](t: Tensor[T], flat: int): T =
  ## Elemento pela posição lógica plana (ordem row-major do shape).
  ## Na GPU baixa 1 elemento (lento; prefira `data()`).
  if t.device == devCuda:
    let idx = if t.isContiguous: t.offset + flat
              else: t.storageIndex(unravel(flat, t.shape))
    return T(cudabackend.devDownloadAt(t.storage.dev, idx))
  if t.isContiguous:
    t.storage.data[t.offset + flat]
  else:
    t.storage.data[t.storageIndex(unravel(flat, t.shape))]

proc setFlat*[T](t: Tensor[T], flat: int, v: T) =
  if t.device == devCuda:
    let idx = if t.isContiguous: t.offset + flat
              else: t.storageIndex(unravel(flat, t.shape))
    cudabackend.devUploadAt(t.storage.dev, idx, v)
    return
  if t.isContiguous:
    t.storage.data[t.offset + flat] = v
  else:
    t.storage.data[t.storageIndex(unravel(flat, t.shape))] = v

proc tnCopyStridedF32(src, dst: ptr UncheckedArray[float32],
                      shape, strides: ptr cint, ndim: cint,
                      numel: int64)
  {.importc: "tn_copy_strided_f32", nodecl.}
proc tnCopyStridedF64(src, dst: ptr UncheckedArray[float64],
                      shape, strides: ptr cint, ndim: cint,
                      numel: int64)
  {.importc: "tn_copy_strided_f64", nodecl.}

proc data*[T](t: Tensor[T]): seq[T] =
  ## Cópia dos elementos na ordem lógica (baixa da GPU se preciso).
  result = newSeqUninit[T](t.numel)  # cópia abaixo escreve tudo
  if t.numel == 0:
    return result
  var srcData: seq[T]
  srcData = if t.device == devCuda:
              cudabackend.devDownload(t.storage.dev, t.storage.n)
            else:
              t.storage.data
  if t.isContiguous:
    copyMem(addr result[0], addr srcData[t.offset],
            t.numel * sizeof(T))
    return result
  # cópia com strides: kernel C (transposta em blocos, threads)
  let dst = cast[ptr UncheckedArray[T]](addr result[0])
  let src = cast[ptr UncheckedArray[T]](addr srcData[0])
  if t.device == devCpu and t.ndim >= 1 and t.ndim <= 4:
    var shapeC: array[4, cint]
    var stridesC: array[4, cint]
    for d in 0 ..< t.ndim:
      shapeC[d] = t.shape[d].cint
      stridesC[d] = t.strides[d].cint
    let srcOff = cast[ptr UncheckedArray[T]](
      addr srcData[t.offset])
    when T is float32:
      tnCopyStridedF32(srcOff, dst, addr shapeC[0],
                       addr stridesC[0], t.ndim.cint,
                       t.numel.int64)
    else:
      tnCopyStridedF64(srcOff, dst, addr shapeC[0],
                       addr stridesC[0], t.ndim.cint,
                       t.numel.int64)
    return result
  proc copyDim(dim, srcOff, dstOff: int) =
    if dim == t.ndim - 1:
      if t.strides[dim] == 1:
        copyMem(addr dst[dstOff], addr src[srcOff],
                t.shape[dim] * sizeof(T))
      else:
        for i in 0 ..< t.shape[dim]:
          dst[dstOff + i] = src[srcOff + i * t.strides[dim]]
    else:
      var inner = 1
      for d in dim + 1 ..< t.ndim:
        inner *= t.shape[d]
      for i in 0 ..< t.shape[dim]:
        copyDim(dim + 1, srcOff + i * t.strides[dim],
                dstOff + i * inner)
  if t.ndim == 0:
    result[0] = srcData[t.offset]
  else:
    copyDim(0, t.offset, 0)

proc item*[T](t: Tensor[T]): T =
  doAssert t.numel == 1
  t.getFlat(0)

proc `$`*[T](t: Tensor[T]): string =
  proc fmt(dim: int, prefix: seq[int]): string =
    if dim == t.ndim:
      return &"{t[prefix]:.4f}"
    var parts: seq[string]
    for i in 0 ..< t.shape[dim]:
      parts.add fmt(dim + 1, prefix & @[i])
    "[" & parts.join(", ") & "]"
  "tensor(" & fmt(0, @[]) & ")"

# ---------------------------------------------------------------- autograd

var syncAllGrads = true
  ## Se true (padrão), o backward baixa o grad de todos os nós p/
  ## `t.grad` (seq CPU) — conveniente p/ testes, caro em treino GPU
  ## longo (sincroniza cada ativação). Treino na GPU desliga e usa o
  ## gradiente na própria GPU (AdamW GPU / sgdStep).

proc setSyncAllGrads*(v: bool) = syncAllGrads = v

proc releaseTemp[T](t: Tensor[T], freed: var HashSet[uint],
                    keepGradDev = false) =
  ## Devolve storage intermediário e gradDev ao cache do allocator.
  ## Views compartilham storage: o HashSet evita liberar duas vezes.
  ## O gradDev só sobrevive em folha persistente (parâmetro), que o
  ## otimizador e o zeroGrad reusam entre steps.
  if t.device != devCuda:
    return
  if t.storage.temp and t.storage.dev != nil and
     cast[uint](t.storage.dev) notin freed:
    freed.incl cast[uint](t.storage.dev)
    cudabackend.devFree(t.storage.dev, t.storage.n)
    t.storage.dev = nil
  if not keepGradDev and t.gradDev != nil:
    cudabackend.devFree(t.gradDev, t.numel)
    t.gradDev = nil
  for sc in t.devScratch:
    cudabackend.devFree(sc.p, sc.n)
  t.devScratch.setLen(0)

proc freeGraph*[T](root: Tensor[T]) =
  ## Desfaz o grafo a partir de `root`: limpa parents/backwardFn de
  ## todos os nós e libera os intermediários GPU p/ o cache. Sem
  ## isso, os ciclos (nó -> closure -> nó) seguram as ativações na
  ## memória e um treino longo estoura a RAM/VRAM. Use depois de
  ## inferência (avaliação/generate); o backward já chama isto
  ## sozinho no fim. Parâmetros (storage não-temp) sobrevivem.
  var stack = @[root]
  var seen = initHashSet[int]()
  var freed = initHashSet[uint]()
  while stack.len > 0:
    let t = stack.pop()
    if t.id in seen: continue
    seen.incl t.id
    for p in t.parents:
      stack.add p
    let keepGrad = not t.storage.temp and t.parents.len == 0
    t.parents.setLen(0)
    t.backwardFn = nil
    releaseTemp(t, freed, keepGrad)

proc backward*[T](loss: Tensor[T]) =
  ## Reverse-mode: ordena o grafo topologicamente e propaga a partir
  ## de dLoss/dLoss = 1. Como no PyTorch, grad acumula até zeroGrad.
  ## O grafo é liberado no fim (sem retain_graph): um segundo backward
  ## no mesmo loss não propaga de novo.
  var topo: seq[Tensor[T]]
  var seen = initHashSet[int]()
  proc visit(t: Tensor[T]) =
    if t.id in seen: return
    seen.incl t.id
    for p in t.parents: visit(p)
    topo.add t
  visit(loss)
  # requiresGrad ligado à mão depois da criação: grad nasce aqui.
  for t in topo:
    if t.requiresGrad:
      ensureGrad(t)
  if loss.device == devCuda:
    let ones = cudabackend.devAlloc[T](loss.numel)
    cudabackend.tnCudaFill(ones, loss.numel.cint, T(1))
    cudabackend.tnCudaAxpy(T(1), ones, ensureGradDev(loss),
                           loss.numel.cint)
    cudabackend.devFree(ones, loss.numel)
  else:
    for i in 0 ..< loss.grad.len:
      loss.grad[i] += T(1)
  loss.gradZero = false
  for i in countdown(topo.high, 0):
    # nó sem requiresGrad tem ancestrais sem requiresGrad: nada a propagar
    if topo[i].requiresGrad and topo[i].backwardFn != nil:
      topo[i].backwardFn()
      # quem recebeu gradiente não está mais zerado: o próximo
      # ramo que apontar p/ o mesmo pai acumula
      for p in topo[i].parents:
        p.gradZero = false
  var freed = initHashSet[uint]()
  for t in topo:
    if t.device == devCuda and syncAllGrads:
      syncGrad(t)
    let keepGrad = not t.storage.temp and t.parents.len == 0
    t.parents.setLen(0)
    t.backwardFn = nil
    if t.id != loss.id:  # o loss raiz sobrevive (item() depois)
      releaseTemp(t, freed, keepGrad)
    elif t.device == devCuda:
      for sc in t.devScratch:
        cudabackend.devFree(sc.p, sc.n)
      t.devScratch.setLen(0)

proc zeroGrad*[T](params: openArray[Tensor[T]]) =
  for p in params:
    ensureGrad(p)
    if p.grad.len > 0:
      zeroMem(addr p.grad[0], p.grad.len * sizeof(T))
    p.gradZero = true
    if p.gradDev != nil:
      cudabackend.devZero(p.gradDev, p.numel)

proc sgdStep*[T](params: openArray[Tensor[T]], lr: float64) =
  for p in params:
    ensureGrad(p)
    if p.device == devCuda:
      cudabackend.tnCudaAxpy(T(-lr), ensureGradDev(p), devPtr(p),
                             p.numel.cint)
    else:
      for i in 0 ..< p.numel:
        p.setFlat(i, p.getFlat(i) - T(lr) * p.grad[i])

# ------------------------------------------------------------------ views
# Uma view compartilha o storage do pai. O backward dela usa um mapa
# explícito posição-da-view -> posição-lógica-do-pai, o que cobre
# transpose/permute/slice/reshape/expand com a mesma mecânica.

{.emit: """

/* Backward de view CPU como scatter afim: parentIdx =
   base + soma coord[i]*mapStride[i]. Antes cada view com
   gradiente construia um indexMap em Nim (unravel/ravel com
   alocacao por elemento): transpose 1024x1024 fwd+bwd custava
   ~239 cpu_ms, expand ~686. Threads so quando o mapa e
   injetivo (permute/slice/select/reshape); expand e sequencial
   (muitos-para-um acumula sem corrida). */
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
#define TN_VIEW_SCATTER(T, NAME) \
typedef struct { \
  const T* g; T* gx; int shape[4]; long map_stride[4]; \
  long base; int ndim; long n; long chunk; \
} NAME##_ctx; \
static void NAME##_range(const T* g, T* gx, const int* shape, \
                         const long* map_stride, long base, \
                         int ndim, long begin, long end) { \
  for (long flat = begin; flat < end; flat++) { \
    long tmp = flat; \
    long idx = base; \
    for (int d = ndim - 1; d >= 0; d--) { \
      int coord = (int)(tmp % shape[d]); \
      tmp /= shape[d]; \
      idx += (long)coord * map_stride[d]; \
    } \
    gx[idx] += g[flat]; \
  } \
} \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * c->chunk; \
  long end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  if (begin < end) \
    NAME##_range(c->g, c->gx, c->shape, c->map_stride, c->base, \
                 c->ndim, begin, end); \
} \
static void NAME(const T* g, T* gx, const int* shape, \
                 const long* map_stride, long base, int ndim, \
                 long n, int injective) { \
  const char* e = getenv("TORCHNIM_EW_THREADS"); \
  if (!injective || n < 262144 || tn_gemm_threads() <= 1 || \
      (e && e[0] == '0')) { \
    NAME##_range(g, gx, shape, map_stride, base, ndim, 0, n); \
    return; \
  } \
  NAME##_ctx c; \
  c.g = g; c.gx = gx; c.base = base; c.ndim = ndim; c.n = n; \
  for (int d = 0; d < 4; d++) { \
    c.shape[d] = d < ndim ? shape[d] : 1; \
    c.map_stride[d] = d < ndim ? map_stride[d] : 0; \
  } \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (n + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_task, &c, (int)((n + c.chunk - 1) / c.chunk), n); \
}
TN_VIEW_SCATTER(float, tn_view_scatter_f32)
TN_VIEW_SCATTER(double, tn_view_scatter_f64)
""".}

proc tnViewScatterF32(g, gx: ptr UncheckedArray[float32],
                      shape: ptr UncheckedArray[cint],
                      mapStride: ptr UncheckedArray[clong],
                      base: clong, ndim: cint, n: clong,
                      injective: cint)
  {.importc: "tn_view_scatter_f32", nodecl.}
proc tnViewScatterF64(g, gx: ptr UncheckedArray[float64],
                      shape: ptr UncheckedArray[cint],
                      mapStride: ptr UncheckedArray[clong],
                      base: clong, ndim: cint, n: clong,
                      injective: cint)
  {.importc: "tn_view_scatter_f64", nodecl.}

proc view[T](parent: Tensor[T], shape, strides: seq[int], offset: int,
             mapStrides: seq[int], mapBase: int,
             injective: bool): Tensor[T] =
  result = newTensor(shape, parent.storage, strides, offset,
                     parent.requiresGrad, parent.device)
  attachGraph(result, [parent]):
    if not parent.requiresGrad:
      return
    if parent.device == devCuda:
      if outT.numel == parent.numel and parent.isContiguous and
         strides == contiguousStrides(shape) and
         offset == parent.offset:
        # reshape identidade: grad lógico é o mesmo dos dois lados
        cudabackend.tnCudaAxpy(T(1), ensureGradDev(outT),
                               ensureGradDev(parent), outT.numel.cint)
      else:
        doAssert shape.len <= 4 and parent.ndim <= 4,
          "view CUDA: até 4 dims no backward strided"
        cudabackend.tnCudaViewScatterBwd(
          ensureGradDev(outT), ensureGradDev(parent), outT.numel,
          shape, strides, offset, parent.shape, parent.strides,
          parent.offset)
    elif shape.len <= 4:
      var shapeC = newSeq[cint](4)
      var mapC = newSeq[clong](4)
      for d in 0 ..< shape.len:
        shapeC[d] = shape[d].cint
        mapC[d] = mapStrides[d].clong
      when T is float32:
        tnViewScatterF32(gradAddr(outT), gradAddr(parent),
          cast[ptr UncheckedArray[cint]](addr shapeC[0]),
          cast[ptr UncheckedArray[clong]](addr mapC[0]),
          mapBase.clong, shape.len.cint, outT.numel.clong,
          injective.cint)
      else:
        tnViewScatterF64(gradAddr(outT), gradAddr(parent),
          cast[ptr UncheckedArray[cint]](addr shapeC[0]),
          cast[ptr UncheckedArray[clong]](addr mapC[0]),
          mapBase.clong, shape.len.cint, outT.numel.clong,
          injective.cint)
    else:
      for flat in 0 ..< outT.numel:
        let coords = unravel(flat, shape)
        var idx = mapBase
        for d in 0 ..< shape.len:
          idx += coords[d] * mapStrides[d]
        parent.grad[idx] += outT.grad[flat]

proc identityMap(n: int): seq[int] =
  result = newSeq[int](n)
  for i in 0 ..< n: result[i] = i

proc permute*[T](t: Tensor[T], dims: openArray[int]): Tensor[T] =
  doAssert dims.len == t.ndim
  var shape = newSeq[int](t.ndim)
  var strides = newSeq[int](t.ndim)
  var seen = initHashSet[int]()
  for i, d in dims:
    let nd = normalizeDim(d, t.ndim)
    doAssert nd notin seen, "dim repetida no permute"
    seen.incl nd
    shape[i] = t.shape[nd]
    strides[i] = t.strides[nd]
  let logical = contiguousStrides(t.shape)
  var mapStrides = newSeq[int](t.ndim)
  for i, d in dims:
    mapStrides[i] = logical[normalizeDim(d, t.ndim)]
  view(t, shape, strides, t.offset, mapStrides, 0, true)

proc transpose*[T](t: Tensor[T], dim0, dim1: int): Tensor[T] =
  var dims = identityMap(t.ndim)
  let a = normalizeDim(dim0, t.ndim)
  let b = normalizeDim(dim1, t.ndim)
  swap(dims[a], dims[b])
  permute(t, dims)

proc t*[T](t: Tensor[T]): Tensor[T] =
  ## Transposta 2D, como `tensor.t()` do PyTorch.
  doAssert t.ndim == 2
  transpose(t, 0, 1)

proc contiguous*[T](t: Tensor[T]): Tensor[T] =
  if t.isContiguous:
    return t
  if t.device == devCuda:
    if t.ndim > 4:
      # fora do kernel strided: materializa via CPU
      result = fromDevData[T](t.shape,
                           cudabackend.devUpload(t.data),
                           t.requiresGrad)
    else:
      let outDev = cudabackend.devAlloc[T](t.numel)
      cudabackend.tnCudaStridedCopy(t.storage.dev, outDev, t.numel,
                                    t.shape, t.strides, t.offset)
      result = fromDevData[T](t.shape, outDev, t.requiresGrad)
    attachGraph(result, [t]):
      if t.requiresGrad:
        cudabackend.tnCudaAxpy(T(1), ensureGradDev(outT),
                               ensureGradDev(t), t.numel.cint)
    return result
  result = fromData(t.shape, t.data, t.requiresGrad)
  attachGraph(result, [t]):
    for i in 0 ..< outT.grad.len:
      t.grad[i] += outT.grad[i]

proc reshape*[T](t: Tensor[T], shape: openArray[int]): Tensor[T] =
  ## Aceita um `-1` inferido, como no PyTorch. View se o tensor for
  ## contíguo; senão copia via `contiguous` primeiro (o grafo acompanha).
  var newShape = @shape
  var inferAt = -1
  var known = 1
  for i, d in newShape:
    if d == -1:
      doAssert inferAt == -1, "só um -1 no reshape"
      inferAt = i
    else:
      doAssert d > 0
      known *= d
  if inferAt >= 0:
    doAssert t.numel mod known == 0
    newShape[inferAt] = t.numel div known
  doAssert numel(newShape) == t.numel,
    &"reshape de {t.shape} para {newShape} muda o numel"
  let base = if t.isContiguous: t else: contiguous(t)
  view(base, newShape, contiguousStrides(newShape), base.offset,
       contiguousStrides(newShape), 0, true)

proc squeeze*[T](t: Tensor[T], dim = -999): Tensor[T] =
  var newShape: seq[int]
  if dim == -999:
    for d in t.shape:
      if d != 1: newShape.add d
  else:
    let nd = normalizeDim(dim, t.ndim)
    doAssert t.shape[nd] == 1
    for i, d in t.shape:
      if i != nd: newShape.add d
  reshape(t, newShape)

proc unsqueeze*[T](t: Tensor[T], dim: int): Tensor[T] =
  let nd = if dim < 0: dim + t.ndim + 1 else: dim
  doAssert nd >= 0 and nd <= t.ndim
  var newShape = t.shape
  newShape.insert(1, nd)
  reshape(t, newShape)

proc slice*[T](t: Tensor[T], dim, start, stop: int, step = 1): Tensor[T] =
  ## Fatia `[start, stop)` numa dim, com passo. View de verdade.
  let nd = normalizeDim(dim, t.ndim)
  doAssert step > 0 and start >= 0 and stop >= start and stop <= t.shape[nd]
  var shape = t.shape
  shape[nd] = (stop - start + step - 1) div step
  var strides = t.strides
  strides[nd] *= step
  var mapStrides = contiguousStrides(t.shape)
  let mapBase = start * mapStrides[nd]
  mapStrides[nd] *= step
  view(t, shape, strides, t.offset + start * t.strides[nd],
       mapStrides, mapBase, true)

proc select*[T](t: Tensor[T], dim, index: int): Tensor[T] =
  ## Pega um índice numa dim e remove a dim, como `t.select(dim, i)`.
  let nd = normalizeDim(dim, t.ndim)
  doAssert index >= 0 and index < t.shape[nd]
  var shape: seq[int]
  var strides: seq[int]
  for i in 0 ..< t.ndim:
    if i != nd:
      shape.add t.shape[i]
      strides.add t.strides[i]
  let logical = contiguousStrides(t.shape)
  var mapStrides: seq[int]
  for i in 0 ..< t.ndim:
    if i != nd:
      mapStrides.add logical[i]
  view(t, shape, strides, t.offset + index * t.strides[nd],
       mapStrides, index * logical[nd], true)

proc expand*[T](t: Tensor[T], shape: openArray[int]): Tensor[T] =
  ## Estica dims de tamanho 1 (ou ausentes) sem copiar, como `expand`.
  doAssert shape.len >= t.ndim
  let shift = shape.len - t.ndim
  var strides = newSeq[int](shape.len)
  for i in 0 ..< shape.len:
    if i < shift:
      strides[i] = 0
    else:
      let d = t.shape[i - shift]
      doAssert d == shape[i] or d == 1
      strides[i] = if d == 1: 0 else: t.strides[i - shift]
  let logical = contiguousStrides(t.shape)
  var mapStrides = newSeq[int](shape.len)
  for i in 0 ..< shape.len:
    if i >= shift and t.shape[i - shift] != 1:
      mapStrides[i] = logical[i - shift]
  view(t, @shape, strides, t.offset, mapStrides, 0, false)

# ------------------------------------------------------------- elementwise

# Kernels elementwise/redução em C emitido (mesmo motivo do matmul:
# restrict deixa o compilador vetorizar; closure por elemento não
# vetoriza). O `op` é despachado FORA do laço (switch -> laço
# especializado por op): com o op dentro, relu/abs/escalar não
# vetorizavam e o backward pagava `%`/`/` por elemento.
# binary op: 0 add, 1 sub, 2 mul, 3 div.
# binary mode: 0 ambos cheios, 1 b sufixo, 2 a sufixo,
#              3 b escalar por linha, 4 a escalar por linha.
# unary op: 0 relu, 1 gelu, 2 tanh, 3 sigmoid, 4 exp, 5 log,
#           6 sqrt, 7 abs, 8 neg, 9 +escalar, 10 *escalar,
#           11 pow (CUDA), 12 silu.
# Transcendentais: libmvec AVX2 (glibc) quando presente, com
# fallback escalar do libm; erro ~1 ulp (ver cabeçalho do módulo).
# sqrt vetoriza com instrução exata (sqrtps/sqrtpd), sem errno.
{.emit: """
#include <math.h>
#include <stdlib.h>
#include <string.h>
/* pool de threads do GEMM (definido no emit do matmul, abaixo) */
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
/* Backward unario com grad zerado conhecido: escreve sem acumular.
   O wrapper paralelo poe a flag na thread que executa a faixa. */
#if defined(_MSC_VER)
static __declspec(thread) int tn_unary_ow;
#else
static __thread int tn_unary_ow;
#endif
#if defined(__AVX2__) && !defined(_MSC_VER)
#include <immintrin.h>
#define TN_AVX2 1
#endif
#if defined(TN_AVX2) && defined(__linux__) && defined(__GLIBC__)
#define TN_VEC_MATH 1
/* libmvec (glibc >= 2.22 exp/log, >= 2.35 tanh) via dlopen: sem
   dependencia de link (-lmvec quebraria musl/glibc antiga) e com
   fallback escalar do libm onde ela nao existir. dlopen/dlsym
   fracos: antes da glibc 2.34 eles moram na libdl, que pode nao
   estar linkada -- ai o ponteiro vem NULL e fica o escalar. */
#include <dlfcn.h>
void* dlopen(const char*, int) __attribute__((weak));
void* dlsym(void*, const char*) __attribute__((weak));
typedef __m256 (*tn_vf32_fn)(__m256);
typedef __m256d (*tn_vf64_fn)(__m256d);
typedef __m512 (*tn_vf32_512_fn)(__m512);
typedef __m512d (*tn_vf64_512_fn)(__m512d);
static tn_vf32_fn tn_vtanhf, tn_vexpf, tn_vlogf;
static tn_vf64_fn tn_vtanh, tn_vexp, tn_vlog;
static tn_vf32_512_fn tn_vtanhf512, tn_vexpf512, tn_vlogf512;
static tn_vf64_512_fn tn_vtanh512, tn_vexp512, tn_vlog512;
static int tn_vec_math_ok(void) {
  static int cached = -1;
  if (cached < 0) {
    cached = 0;
    if (!getenv("TORCHNIM_NO_VEC_MATH") && dlopen && dlsym) {
      void* h = dlopen("libmvec.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (h) {
        tn_vtanhf = (tn_vf32_fn) dlsym(h, "_ZGVcN8v_tanhf");
        tn_vexpf = (tn_vf32_fn) dlsym(h, "_ZGVcN8v_expf");
        tn_vlogf = (tn_vf32_fn) dlsym(h, "_ZGVcN8v_logf");
        tn_vtanh = (tn_vf64_fn) dlsym(h, "_ZGVcN4v_tanh");
        tn_vexp = (tn_vf64_fn) dlsym(h, "_ZGVcN4v_exp");
        tn_vlog = (tn_vf64_fn) dlsym(h, "_ZGVcN4v_log");
        cached = (tn_vtanhf && tn_vexpf && tn_vlogf &&
                  tn_vtanh && tn_vexp && tn_vlog) ? 1 : 0;
        /* Variantes AVX-512 da libmvec (16 vias f32, 8 f64): no
           Xeon local exp/tanh/silu 8M f32 cairam 2,4-3,8x em
           cpu-time contra as AVX2, mesmo com o teto FMA AVX-512
           menor que o AVX2 nesta CPU (sonda do GEMM). So com
           CPUID avx512f+fma e os 6 simbolos; TORCHNIM_NO_VEC512=1
           desliga (A/B). Sem elas fica o caminho AVX2. */
        if (cached && !getenv("TORCHNIM_NO_VEC512") &&
            __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("fma")) {
          tn_vtanhf512 = (tn_vf32_512_fn) dlsym(h, "_ZGVeN16v_tanhf");
          tn_vexpf512 = (tn_vf32_512_fn) dlsym(h, "_ZGVeN16v_expf");
          tn_vlogf512 = (tn_vf32_512_fn) dlsym(h, "_ZGVeN16v_logf");
          tn_vtanh512 = (tn_vf64_512_fn) dlsym(h, "_ZGVeN8v_tanh");
          tn_vexp512 = (tn_vf64_512_fn) dlsym(h, "_ZGVeN8v_exp");
          tn_vlog512 = (tn_vf64_512_fn) dlsym(h, "_ZGVeN8v_log");
          if (!(tn_vtanhf512 && tn_vexpf512 && tn_vlogf512 &&
                tn_vtanh512 && tn_vexp512 && tn_vlog512)) {
            tn_vtanhf512 = tn_vexpf512 = tn_vlogf512 = 0;
            tn_vtanh512 = tn_vexp512 = tn_vlog512 = 0;
          }
        }
      }
    }
  }
  return cached;
}
static int tn_vec512_ok(void) {
  return tn_vec_math_ok() && tn_vexpf512 != 0;
}
#endif

#define TN_OP_ADD(X, Y) ((X) + (Y))
#define TN_OP_SUB(X, Y) ((X) - (Y))
#define TN_OP_MUL(X, Y) ((X) * (Y))
#define TN_OP_DIV(X, Y) ((X) / (Y))
#define TN_BIN_LOOP(T, OPNAME) \
  if (mode == 0) { \
    for (int i = 0; i < n; i++) o[i] = OPNAME(a[i], b[i]); \
  } else if (mode == 1) { \
    for (int s = 0; s < n; s += mod) \
      for (int j = 0; j < mod; j++) \
        o[s+j] = OPNAME(a[s+j], b[j]); \
  } else if (mode == 2) { \
    for (int s = 0; s < n; s += mod) \
      for (int j = 0; j < mod; j++) \
        o[s+j] = OPNAME(a[j], b[s+j]); \
  } else if (mode == 3) { \
    for (int r = 0; r < n / mod; r++) { \
      T bv = b[r]; \
      for (int j = 0; j < mod; j++) \
        o[r*mod+j] = OPNAME(a[r*mod+j], bv); \
    } \
  } else { \
    for (int r = 0; r < n / mod; r++) { \
      T av = a[r]; \
      for (int j = 0; j < mod; j++) \
        o[r*mod+j] = OPNAME(av, b[r*mod+j]); \
    } \
  }
/* NT store (streaming) p/ saida grande mode 0: evita o
   read-for-ownership da linha de cache da saida (3 fluxos viram
   4 sem ele). So >= 1M elementos por faixa (saida >= 4 MiB f32,
   fora do L2; o uso seguinte le da RAM/L3 de qualquer forma).
   Padrao: so com AVX-512 (medido ganhando na maquina local);
   na CPU AVX2 do Kaggle o NT ATRAPALHOU forte (add 8M 9,9 ms
   com NT contra 6,4 sem, PyTorch 3,3-3,8), entao AVX2 usa
   store normal. TORCHNIM_NT=1 forca, TORCHNIM_NO_NT=1 desliga. */
static int tn_no_nt(void) {
  /* sem cache: getenv por chamada de kernel (faixas, nao elementos)
     permite A/B no mesmo processo via putEnv no bench */
  if (getenv("TORCHNIM_NO_NT")) return 1;
  if (getenv("TORCHNIM_NT")) return 0;
#ifdef TN_VEC_MATH
  return tn_vec512_ok() ? 0 : 1;
#else
  return 1;
#endif
}
static void tn_bin_f32_nt(int op, int mode, const float* a,
                          const float* b, float* o, int n, int mod);
static void tn_bin_f64_nt(int op, int mode, const double* a,
                          const double* b, double* o, int n, int mod);
#ifdef TN_AVX2
/* Binaria mesmo-shape AVX2 explicita (unroll x4): nao depender
   do autovetorizador no laco escalar (add 8M no Kaggle AVX2:
   6,4 ms contra 3,3 do PyTorch mesmo com threads). */
#define TN_BIN_VEC_CASE(LOAD, STORE, STEP, OP) \
  for (; i + 4 * STEP <= n; i += 4 * STEP) { \
    STORE(o + i, OP(LOAD(a + i), LOAD(b + i))); \
    STORE(o + i + STEP, \
          OP(LOAD(a + i + STEP), LOAD(b + i + STEP))); \
    STORE(o + i + 2 * STEP, \
          OP(LOAD(a + i + 2 * STEP), LOAD(b + i + 2 * STEP))); \
    STORE(o + i + 3 * STEP, \
          OP(LOAD(a + i + 3 * STEP), LOAD(b + i + 3 * STEP))); \
  } \
  for (; i + STEP <= n; i += STEP) \
    STORE(o + i, OP(LOAD(a + i), LOAD(b + i)));
#define TN_BIN_VEC(T, NAME, LOAD, STORE, STEP, ADD, SUB, MUL, DIV) \
static void NAME(int op, const T* __restrict__ a, \
                 const T* __restrict__ b, T* __restrict__ o, \
                 int n) { \
  int i = 0; \
  switch (op) { \
    case 0: TN_BIN_VEC_CASE(LOAD, STORE, STEP, ADD); break; \
    case 1: TN_BIN_VEC_CASE(LOAD, STORE, STEP, SUB); break; \
    case 2: TN_BIN_VEC_CASE(LOAD, STORE, STEP, MUL); break; \
    default: TN_BIN_VEC_CASE(LOAD, STORE, STEP, DIV); break; \
  } \
  for (; i < n; i++) { \
    switch (op) { \
      case 0: o[i] = a[i] + b[i]; break; \
      case 1: o[i] = a[i] - b[i]; break; \
      case 2: o[i] = a[i] * b[i]; break; \
      default: o[i] = a[i] / b[i]; break; \
    } \
  } \
}
TN_BIN_VEC(float, tn_bin_f32_vec_base, _mm256_loadu_ps,
           _mm256_storeu_ps, 8, _mm256_add_ps, _mm256_sub_ps,
           _mm256_mul_ps, _mm256_div_ps)
/* Variantes diagnosticas do add 8M (Kaggle 0,38x, escala paralela
   so 1,37x): prefetch 2 KiB a frente e unroll x8, ligaveis por
   env p/ A/B no mesmo processo. Padrao segue o base. */
#define TN_BIN_VEC_CASE_PF(OP) \
  for (; i + 32 <= n; i += 32) { \
    if (i + 544 <= n) { \
      _mm_prefetch((const char*)(a + i + 512), _MM_HINT_T0); \
      _mm_prefetch((const char*)(b + i + 512), _MM_HINT_T0); \
      _mm_prefetch((const char*)(o + i + 512), _MM_HINT_T0); \
    } \
    _mm256_storeu_ps(o + i, OP(_mm256_loadu_ps(a + i), \
                               _mm256_loadu_ps(b + i))); \
    _mm256_storeu_ps(o + i + 8, OP(_mm256_loadu_ps(a + i + 8), \
                                   _mm256_loadu_ps(b + i + 8))); \
    _mm256_storeu_ps(o + i + 16, OP(_mm256_loadu_ps(a + i + 16), \
                                    _mm256_loadu_ps(b + i + 16))); \
    _mm256_storeu_ps(o + i + 24, OP(_mm256_loadu_ps(a + i + 24), \
                                    _mm256_loadu_ps(b + i + 24))); \
  }
static void tn_bin_f32_vec_pf(int op, const float* __restrict__ a,
                              const float* __restrict__ b,
                              float* __restrict__ o, int n) {
  int i = 0;
  switch (op) {
    case 0: TN_BIN_VEC_CASE_PF(_mm256_add_ps); break;
    case 1: TN_BIN_VEC_CASE_PF(_mm256_sub_ps); break;
    case 2: TN_BIN_VEC_CASE_PF(_mm256_mul_ps); break;
    default: TN_BIN_VEC_CASE_PF(_mm256_div_ps); break;
  }
  for (; i < n; i++) {
    switch (op) {
      case 0: o[i] = a[i] + b[i]; break;
      case 1: o[i] = a[i] - b[i]; break;
      case 2: o[i] = a[i] * b[i]; break;
      default: o[i] = a[i] / b[i]; break;
    }
  }
}
#define TN_BIN_VEC_CASE8(OP) \
  for (; i + 64 <= n; i += 64) { \
    _mm256_storeu_ps(o + i, OP(_mm256_loadu_ps(a + i), \
                               _mm256_loadu_ps(b + i))); \
    _mm256_storeu_ps(o + i + 8, OP(_mm256_loadu_ps(a + i + 8), \
                                   _mm256_loadu_ps(b + i + 8))); \
    _mm256_storeu_ps(o + i + 16, OP(_mm256_loadu_ps(a + i + 16), \
                                    _mm256_loadu_ps(b + i + 16))); \
    _mm256_storeu_ps(o + i + 24, OP(_mm256_loadu_ps(a + i + 24), \
                                    _mm256_loadu_ps(b + i + 24))); \
    _mm256_storeu_ps(o + i + 32, OP(_mm256_loadu_ps(a + i + 32), \
                                    _mm256_loadu_ps(b + i + 32))); \
    _mm256_storeu_ps(o + i + 40, OP(_mm256_loadu_ps(a + i + 40), \
                                    _mm256_loadu_ps(b + i + 40))); \
    _mm256_storeu_ps(o + i + 48, OP(_mm256_loadu_ps(a + i + 48), \
                                    _mm256_loadu_ps(b + i + 48))); \
    _mm256_storeu_ps(o + i + 56, OP(_mm256_loadu_ps(a + i + 56), \
                                    _mm256_loadu_ps(b + i + 56))); \
  }
static void tn_bin_f32_vec8(int op, const float* __restrict__ a,
                            const float* __restrict__ b,
                            float* __restrict__ o, int n) {
  int i = 0;
  switch (op) {
    case 0: TN_BIN_VEC_CASE8(_mm256_add_ps); break;
    case 1: TN_BIN_VEC_CASE8(_mm256_sub_ps); break;
    case 2: TN_BIN_VEC_CASE8(_mm256_mul_ps); break;
    default: TN_BIN_VEC_CASE8(_mm256_div_ps); break;
  }
  for (; i < n; i++) {
    switch (op) {
      case 0: o[i] = a[i] + b[i]; break;
      case 1: o[i] = a[i] - b[i]; break;
      case 2: o[i] = a[i] * b[i]; break;
      default: o[i] = a[i] / b[i]; break;
    }
  }
}
static void tn_bin_f32_vec(int op, const float* __restrict__ a,
                           const float* __restrict__ b,
                           float* __restrict__ o, int n) {
  if (getenv("TORCHNIM_BIN_PREFETCH"))
    tn_bin_f32_vec_pf(op, a, b, o, n);
  else if (getenv("TORCHNIM_BIN_UNROLL8"))
    tn_bin_f32_vec8(op, a, b, o, n);
  else
    tn_bin_f32_vec_base(op, a, b, o, n);
}
TN_BIN_VEC(double, tn_bin_f64_vec, _mm256_loadu_pd,
           _mm256_storeu_pd, 4, _mm256_add_pd, _mm256_sub_pd,
           _mm256_mul_pd, _mm256_div_pd)
/* Broadcast (bias/escalar por linha) vetorizado sem NT: o caminho
   comum era o laco escalar (add_bias 8M Kaggle 10,4 ms, igual ao
   add cheio; so o NT tinha vec e NT fica desligado no AVX2).
   Fase/linha incrementais, chunk que cruza o mod vai escalar. */
#define TN_BIN_VEC_BC(T, NAME, VEC, LOAD, STORE, SET1, STEP, \
                      ADD, SUB, MUL, DIV) \
static void NAME(int op, int mode, const T* __restrict__ a, \
                 const T* __restrict__ b, T* __restrict__ o, \
                 int n, int mod) { \
  int i = 0; \
  int phase = 0; \
  int row = 0; \
  for (; i + STEP <= n; i += STEP) { \
    if (phase + STEP > mod) { \
      for (int j = 0; j < STEP; j++) { \
        /* cruza a fronteira: fase/linha mudam no meio do chunk, \
           entao indice por elemento (como TN_NT_ELEM) */ \
        int ai = mode == 2 ? (i + j) % mod : \
                 mode == 4 ? (i + j) / mod : i + j; \
        int bi = mode == 1 ? (i + j) % mod : \
                 mode == 3 ? (i + j) / mod : i + j; \
        switch (op) { \
          case 0: o[i + j] = a[ai] + b[bi]; break; \
          case 1: o[i + j] = a[ai] - b[bi]; break; \
          case 2: o[i + j] = a[ai] * b[bi]; break; \
          default: o[i + j] = a[ai] / b[bi]; break; \
        } \
      } \
    } else { \
      VEC va = mode == 2 ? LOAD(a + phase) : \
               mode == 4 ? SET1(a[row]) : LOAD(a + i); \
      VEC vb = mode == 1 ? LOAD(b + phase) : \
               mode == 3 ? SET1(b[row]) : LOAD(b + i); \
      switch (op) { \
        case 0: STORE(o + i, ADD(va, vb)); break; \
        case 1: STORE(o + i, SUB(va, vb)); break; \
        case 2: STORE(o + i, MUL(va, vb)); break; \
        default: STORE(o + i, DIV(va, vb)); break; \
      } \
    } \
    phase += STEP; \
    if (phase >= mod) { phase -= mod; row++; } \
  } \
  for (; i < n; i++) { \
    int ai = mode == 2 ? i % mod : mode == 4 ? i / mod : i; \
    int bi = mode == 1 ? i % mod : mode == 3 ? i / mod : i; \
    switch (op) { \
      case 0: o[i] = a[ai] + b[bi]; break; \
      case 1: o[i] = a[ai] - b[bi]; break; \
      case 2: o[i] = a[ai] * b[bi]; break; \
      default: o[i] = a[ai] / b[bi]; break; \
    } \
  } \
}
TN_BIN_VEC_BC(float, tn_bin_f32_vec_bc, __m256, _mm256_loadu_ps,
              _mm256_storeu_ps, _mm256_set1_ps, 8,
              _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps,
              _mm256_div_ps)
TN_BIN_VEC_BC(double, tn_bin_f64_vec_bc, __m256d, _mm256_loadu_pd,
              _mm256_storeu_pd, _mm256_set1_pd, 4,
              _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd,
              _mm256_div_pd)
static int tn_bin_vec_ok(void) {
  return getenv("TORCHNIM_NO_BIN_VEC") ? 0 : 1;
}
#define TN_BIN_VEC_CALL(T) \
  if (tn_bin_vec_ok()) { \
    if (mode == 0) { \
      if (sizeof(T) == 4) \
        tn_bin_f32_vec(op, (const float*)a, (const float*)b, \
                       (float*)o, n); \
      else \
        tn_bin_f64_vec(op, (const double*)a, (const double*)b, \
                       (double*)o, n); \
      return; \
    } \
    if (mod >= (sizeof(T) == 4 ? 8 : 4)) { \
      if (sizeof(T) == 4) \
        tn_bin_f32_vec_bc(op, mode, (const float*)a, \
                          (const float*)b, (float*)o, n, mod); \
      else \
        tn_bin_f64_vec_bc(op, mode, (const double*)a, \
                          (const double*)b, (double*)o, n, mod); \
      return; \
    } \
  }
#else
#define TN_BIN_VEC_CALL(T)
#endif
#define TN_BIN(T, NAME) \
static void NAME(int op, int mode, const T* __restrict__ a, \
                 const T* __restrict__ b, T* __restrict__ o, \
                 int n, int mod) { \
  if (n >= 1048576 && !tn_no_nt() && \
      (mode == 0 || mod % (sizeof(T) == 4 ? 8 : 4) == 0)) { \
    if (sizeof(T) == 4) \
      tn_bin_f32_nt(op, mode, (const float*)a, (const float*)b, \
                    (float*)o, n, mod); \
    else \
      tn_bin_f64_nt(op, mode, (const double*)a, (const double*)b, \
                    (double*)o, n, mod); \
    return; \
  } \
  TN_BIN_VEC_CALL(T) \
  switch (op) { \
    case 0: TN_BIN_LOOP(T, TN_OP_ADD); break; \
    case 1: TN_BIN_LOOP(T, TN_OP_SUB); break; \
    case 2: TN_BIN_LOOP(T, TN_OP_MUL); break; \
    default: TN_BIN_LOOP(T, TN_OP_DIV); break; \
  } \
}
/* Backward binario: mesma ordem de acumulacao do laco plano antigo
   (bit-identico), sem %// por elemento e com doA/doB constantes. */
#define TN_DA_ADD(X, Y) (1)
#define TN_DB_ADD(X, Y) (1)
#define TN_DA_SUB(X, Y) (1)
#define TN_DB_SUB(X, Y) (-1)
#define TN_DA_MUL(X, Y) (Y)
#define TN_DB_MUL(X, Y) (X)
#define TN_DA_DIV(X, Y) (1 / (Y))
#define TN_DB_DIV(X, Y) (-(X) / ((Y) * (Y)))
#define TN_BB_STEP(T, DA, DB, DOA, DOB, AI, BI, I) \
  { T x = a[AI], y = b[BI], gv = g[I]; \
    if (DOA) { if (owA) ga[AI] = gv * DA(x, y); \
               else ga[AI] += gv * DA(x, y); } \
    if (DOB) { if (owB) gb[BI] = gv * DB(x, y); \
               else gb[BI] += gv * DB(x, y); } }
#define TN_BB_LOOP(T, DA, DB, DOA, DOB) \
  if (mode == 0) { \
    for (int i = 0; i < n; i++) TN_BB_STEP(T, DA, DB, DOA, DOB, i, i, i) \
  } else if (mode == 1) { \
    for (int s = 0; s < n; s += mod) \
      for (int j = 0; j < mod; j++) \
        TN_BB_STEP(T, DA, DB, DOA, DOB, s+j, j, s+j) \
  } else if (mode == 2) { \
    for (int s = 0; s < n; s += mod) \
      for (int j = 0; j < mod; j++) \
        TN_BB_STEP(T, DA, DB, DOA, DOB, j, s+j, s+j) \
  } else if (mode == 3) { \
    for (int r = 0; r < n / mod; r++) \
      for (int j = 0; j < mod; j++) \
        TN_BB_STEP(T, DA, DB, DOA, DOB, r*mod+j, r, r*mod+j) \
  } else { \
    for (int r = 0; r < n / mod; r++) \
      for (int j = 0; j < mod; j++) \
        TN_BB_STEP(T, DA, DB, DOA, DOB, r, r*mod+j, r*mod+j) \
  }
#define TN_BB_OP(T, DA, DB) \
  if (doA && doB) { TN_BB_LOOP(T, DA, DB, 1, 1) } \
  else if (doA) { TN_BB_LOOP(T, DA, DB, 1, 0) } \
  else if (doB) { TN_BB_LOOP(T, DA, DB, 0, 1) }
#define TN_BIN_BWD(T, NAME) \
static void NAME(int op, int mode, const T* __restrict__ a, \
                 const T* __restrict__ b, const T* __restrict__ g, \
                 T* __restrict__ ga, T* __restrict__ gb, \
                 int n, int mod, int doA, int doB, \
                 int owA, int owB) { \
  switch (op) { \
    case 0: TN_BB_OP(T, TN_DA_ADD, TN_DB_ADD); break; \
    case 1: TN_BB_OP(T, TN_DA_SUB, TN_DB_SUB); break; \
    case 2: TN_BB_OP(T, TN_DA_MUL, TN_DB_MUL); break; \
    default: TN_BB_OP(T, TN_DA_DIV, TN_DB_DIV); break; \
  } \
}
#define TN_UNARY_SCALAR(T, NAME, EXP, LOG, TANH, SQRT, FABS, POW) \
static void NAME##_scalar(int op, const T* __restrict__ a, \
                          T* __restrict__ o, int n, T s) { \
  switch (op) { \
    case 0: for (int i = 0; i < n; i++) { T x = a[i]; \
              o[i] = x > 0 ? x : (T)0; } break; \
    case 1: for (int i = 0; i < n; i++) { T x = a[i]; \
              o[i] = (T)0.5 * x * ((T)1 + TANH((T)0.7978845608028654 * \
                        (x + (T)0.044715 * x * x * x))); } break; \
    case 2: for (int i = 0; i < n; i++) o[i] = TANH(a[i]); break; \
    case 3: for (int i = 0; i < n; i++) \
              o[i] = (T)1 / ((T)1 + EXP(-a[i])); break; \
    case 4: for (int i = 0; i < n; i++) o[i] = EXP(a[i]); break; \
    case 5: for (int i = 0; i < n; i++) o[i] = LOG(a[i]); break; \
    case 6: for (int i = 0; i < n; i++) o[i] = SQRT(a[i]); break; \
    case 7: for (int i = 0; i < n; i++) o[i] = FABS(a[i]); break; \
    case 8: for (int i = 0; i < n; i++) o[i] = -a[i]; break; \
    case 9: for (int i = 0; i < n; i++) o[i] = a[i] + s; break; \
    case 11: for (int i = 0; i < n; i++) o[i] = POW(a[i], s); \
             break; \
    case 13: for (int i = 0; i < n; i++) { T x = a[i]; \
               o[i] = x < s ? s : x; } break; \
    case 14: for (int i = 0; i < n; i++) { T x = a[i]; \
               o[i] = x > s ? s : x; } break; \
    case 12: for (int i = 0; i < n; i++) { T x = a[i]; \
               o[i] = x / ((T)1 + EXP(-x)); } break; \
    default: for (int i = 0; i < n; i++) o[i] = a[i] * s; break; \
  } \
} \
static void NAME##_bwd_scalar(int op, const T* __restrict__ a, \
                              const T* __restrict__ g, \
                              T* __restrict__ ga, int n, T s) { \
  switch (op) { \
    case 0: for (int i = 0; i < n; i++) \
              ga[i] += g[i] * (a[i] > 0 ? (T)1 : (T)0); break; \
    case 1: for (int i = 0; i < n; i++) { T x = a[i]; \
              T u = (T)0.7978845608028654 * \
                    (x + (T)0.044715 * x * x * x); \
              T th = TANH(u); \
              T du = (T)0.7978845608028654 * \
                     ((T)1 + (T)3 * (T)0.044715 * x * x); \
              ga[i] += g[i] * ((T)0.5 * ((T)1 + th) + \
                       (T)0.5 * x * ((T)1 - th * th) * du); } break; \
    case 2: for (int i = 0; i < n; i++) { T t = TANH(a[i]); \
              ga[i] += g[i] * ((T)1 - t * t); } break; \
    case 3: for (int i = 0; i < n; i++) { \
              T v = (T)1 / ((T)1 + EXP(-a[i])); \
              ga[i] += g[i] * (v * ((T)1 - v)); } break; \
    case 4: for (int i = 0; i < n; i++) ga[i] += g[i] * EXP(a[i]); \
            break; \
    case 5: for (int i = 0; i < n; i++) ga[i] += g[i] * ((T)1 / a[i]); \
            break; \
    case 6: for (int i = 0; i < n; i++) \
              ga[i] += g[i] * ((T)0.5 / SQRT(a[i])); break; \
    case 7: for (int i = 0; i < n; i++) { T x = a[i]; \
              ga[i] += g[i] * (x > 0 ? (T)1 : x < 0 ? (T)-1 : (T)0); \
            } break; \
    case 8: for (int i = 0; i < n; i++) ga[i] += g[i] * (T)-1; break; \
    case 9: for (int i = 0; i < n; i++) ga[i] += g[i] * (T)1; break; \
    case 11: for (int i = 0; i < n; i++) \
              ga[i] += g[i] * (s * POW(a[i], s - (T)1)); break; \
    case 13: for (int i = 0; i < n; i++) \
              ga[i] += g[i] * (a[i] > s ? (T)1 : (T)0); break; \
    case 14: for (int i = 0; i < n; i++) \
              ga[i] += g[i] * (a[i] < s ? (T)1 : (T)0); break; \
    case 12: for (int i = 0; i < n; i++) { T x = a[i]; \
               T v = (T)1 / ((T)1 + EXP(-x)); \
               ga[i] += g[i] * (v * ((T)1 + x * ((T)1 - v))); \
             } break; \
    default: for (int i = 0; i < n; i++) ga[i] += g[i] * s; break; \
  } \
}
TN_BIN(float, tn_bin_f32)
TN_BIN(double, tn_bin_f64)
TN_BIN_BWD(float, tn_bin_bwd_f32)
TN_BIN_BWD(double, tn_bin_bwd_f64)
TN_UNARY_SCALAR(float, tn_unary_f32, expf, logf, tanhf, sqrtf, fabsf, powf)
TN_UNARY_SCALAR(double, tn_unary_f64, exp, log, tanh, sqrt, fabs, pow)

/* Definicoes NT (declaradas acima, antes do TN_BIN). Cabeca ate
   alinhar 32B e cauda vao no caminho comum; o miolo usa stream
   store desenrolado 4x. sfence no fim de cada faixa (thread). */
#define TN_NT_ELEM(I) { \
    int ai = mode == 2 ? (I) % mod : mode == 4 ? (I) / mod : (I); \
    int bi = mode == 1 ? (I) % mod : mode == 3 ? (I) / mod : (I); \
    switch (op) { \
      case 0: o[I] = a[ai] + b[bi]; break; \
      case 1: o[I] = a[ai] - b[bi]; break; \
      case 2: o[I] = a[ai] * b[bi]; break; \
      default: o[I] = a[ai] / b[bi]; break; \
    } \
  }
#define TN_NT_CASE(LOAD, STREAM, STEP, OP) \
  for (; i + 4 * STEP <= n; i += 4 * STEP) { \
    STREAM(o + i, OP(LOAD(a + i), LOAD(b + i))); \
    STREAM(o + i + STEP, \
           OP(LOAD(a + i + STEP), LOAD(b + i + STEP))); \
    STREAM(o + i + 2 * STEP, \
           OP(LOAD(a + i + 2 * STEP), LOAD(b + i + 2 * STEP))); \
    STREAM(o + i + 3 * STEP, \
           OP(LOAD(a + i + 3 * STEP), LOAD(b + i + 3 * STEP))); \
  } \
  for (; i + STEP <= n; i += STEP) \
    STREAM(o + i, OP(LOAD(a + i), LOAD(b + i)));
#define TN_NT_FN(T, NAME, VEC, LOAD, STREAM, SET1, STEP, \
                 ADD, SUB, MUL, DIV) \
static void NAME(int op, int mode, const T* __restrict__ a, \
                 const T* __restrict__ b, T* __restrict__ o, \
                 int n, int mod) { \
  int head = (int)(((32 - ((unsigned long)(void*)o & 31)) & 31) / \
                   sizeof(T)); \
  if (head > n) head = n; \
  int i = 0; \
  for (; i < head; i++) TN_NT_ELEM(i) \
  if (mode == 0) { \
    switch (op) { \
      case 0: TN_NT_CASE(LOAD, STREAM, STEP, ADD); break; \
      case 1: TN_NT_CASE(LOAD, STREAM, STEP, SUB); break; \
      case 2: TN_NT_CASE(LOAD, STREAM, STEP, MUL); break; \
      default: TN_NT_CASE(LOAD, STREAM, STEP, DIV); break; \
    } \
  } else { \
    /* broadcast (bias/escalar por linha): chunk que cruza a \
       fronteira do mod vai escalar; o resto stream. Fase/linha \
       incrementais: i%mod por chunk custava mais que o NT \
       ganhava (bias +9% medido). */ \
    int phase = i % mod; \
    int row = i / mod; \
    for (; i + STEP <= n; i += STEP) { \
      if (phase + STEP > mod) { \
        for (int j = 0; j < STEP; j++) TN_NT_ELEM(i + j) \
      } else { \
        VEC va = mode == 2 ? LOAD(a + phase) : \
                 mode == 4 ? SET1(a[row]) : LOAD(a + i); \
        VEC vb = mode == 1 ? LOAD(b + phase) : \
                 mode == 3 ? SET1(b[row]) : LOAD(b + i); \
        switch (op) { \
          case 0: STREAM(o + i, ADD(va, vb)); break; \
          case 1: STREAM(o + i, SUB(va, vb)); break; \
          case 2: STREAM(o + i, MUL(va, vb)); break; \
          default: STREAM(o + i, DIV(va, vb)); break; \
        } \
      } \
      phase += STEP; \
      if (phase >= mod) { phase -= mod; row++; } \
    } \
  } \
  for (; i < n; i++) TN_NT_ELEM(i) \
  _mm_sfence(); \
}
#ifdef TN_AVX2
TN_NT_FN(float, tn_bin_f32_nt, __m256, _mm256_loadu_ps,
         _mm256_stream_ps, _mm256_set1_ps, 8,
         _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_div_ps)
TN_NT_FN(double, tn_bin_f64_nt, __m256d, _mm256_loadu_pd,
         _mm256_stream_pd, _mm256_set1_pd, 4,
         _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_div_pd)
#else
#define TN_NT_SCALAR_FN(T, NAME) \
static void NAME(int op, int mode, const T* a, const T* b, \
                 T* o, int n, int mod) { \
  for (int i = 0; i < n; i++) TN_NT_ELEM(i) \
}
TN_NT_SCALAR_FN(float, tn_bin_f32_nt)
TN_NT_SCALAR_FN(double, tn_bin_f64_nt)
#endif

#ifdef TN_VEC_MATH
/* exp f32 AVX2 proprio (reducao Cody-Waite + polinomio grau 7
   em Estrin par/impar, estilo Sleef/Cephes): a libmvec AVX2 e
   ~2,6x mais lenta que isto em cpu-time (silu 8M Kaggle 10,7 ms
   contra 5,2 do PyTorch/Sleef; tanh libmvec empata e fica).
   Erro relativo maximo medido 1,65e-7 (~1,4 ulp) em [-80,80]
   contra exp double. Overflow -> inf (clamp 88,73 estoura o
   expoente), underflow -> 0, NaN preservado.
   TORCHNIM_NO_FAST_EXP=1 volta p/ libmvec (A/B). */
static __m256 tn_exp_f32_256(__m256 x) {
  static int use_fast = -1;
  if (use_fast < 0) use_fast = getenv("TORCHNIM_NO_FAST_EXP") ? 0 : 1;
  if (!use_fast) return tn_vexpf(x);
  __m256 orig = x;
  __m256 nanmask = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
  __m256 small = _mm256_cmp_ps(x, _mm256_set1_ps(-104.0f),
                               _CMP_LT_OQ);
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)),
                    _mm256_set1_ps(88.73f));
  __m256 fx = _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f));
  /* Truque do numero magico p/ k (sem cvt) foi medido em
     2026-12-31 e nao ganhou local (best 2,27-2,49 contra
     2,18-2,33 ms do cvt, AVX2 forcado): nao reintroduzir sem
     medir na CPU alvo. */
  __m256i emm = _mm256_cvtps_epi32(fx);
  __m256 k = _mm256_cvtepi32_ps(emm);
  __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), x);
  r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.4286068203e-6f), r);
  __m256 r2 = _mm256_mul_ps(r, r);
  __m256 A = _mm256_set1_ps(1.3888889e-3f);
  A = _mm256_fmadd_ps(A, r2, _mm256_set1_ps(4.1666667e-2f));
  A = _mm256_fmadd_ps(A, r2, _mm256_set1_ps(5.0e-1f));
  A = _mm256_fmadd_ps(A, r2, _mm256_set1_ps(1.0f));
  __m256 B = _mm256_set1_ps(1.9841270e-4f);
  B = _mm256_fmadd_ps(B, r2, _mm256_set1_ps(8.3333333e-3f));
  B = _mm256_fmadd_ps(B, r2, _mm256_set1_ps(1.6666667e-1f));
  B = _mm256_fmadd_ps(B, r2, _mm256_set1_ps(1.0f));
  __m256 y = _mm256_fmadd_ps(r, B, A);
  __m256i pow2 = _mm256_slli_epi32(
    _mm256_add_epi32(emm, _mm256_set1_epi32(127)), 23);
  y = _mm256_mul_ps(y, _mm256_castsi256_ps(pow2));
  y = _mm256_blendv_ps(y, _mm256_setzero_ps(), small);
  return _mm256_blendv_ps(y, orig, nanmask);
}
/* Transcendentais vetorizados f32 (8 vias) e f64 (4 vias). */
static __m256 tn_unary_f32_one(int op, __m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  switch (op) {
    case 1: { /* gelu */
      __m256 u = _mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f),
        _mm256_add_ps(x, _mm256_mul_ps(_mm256_set1_ps(0.044715f),
          _mm256_mul_ps(x, _mm256_mul_ps(x, x)))));
      return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x),
             _mm256_add_ps(one, tn_vtanhf(u))); }
    case 2: return tn_vtanhf(x);
    case 3: return _mm256_div_ps(one, _mm256_add_ps(one,
                   tn_exp_f32_256(_mm256_sub_ps(zero, x))));
    case 4: return tn_exp_f32_256(x);
    case 12: return _mm256_div_ps(x, _mm256_add_ps(one,
                   tn_exp_f32_256(_mm256_sub_ps(zero, x))));
    default: return tn_vlogf(x); /* 5 log */
  }
}
static void tn_unary_f32_vec(int op, const float* __restrict__ a,
                             float* __restrict__ o, int n) {
  int i = 0;
  /* x2: duas cadeias independentes (ILP no polinomio do exp;
     x4 medido 2027-01-01 no Kaggle nao ganhou: exp 6,2 ms na
     sessao em que o x2 fazia ~4,4-4,8, host ruidoso) */
  for (; i + 16 <= n; i += 16) {
    __m256 y0 = tn_unary_f32_one(op, _mm256_loadu_ps(a + i));
    __m256 y1 = tn_unary_f32_one(op, _mm256_loadu_ps(a + i + 8));
    _mm256_storeu_ps(o + i, y0);
    _mm256_storeu_ps(o + i + 8, y1);
  }
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(o + i,
                     tn_unary_f32_one(op, _mm256_loadu_ps(a + i)));
  if (i < n) tn_unary_f32_scalar(op, a + i, o + i, n - i, 0.0f);
}
static void tn_unary_f32_bwd_vec(int op, const float* __restrict__ a,
                                 const float* __restrict__ g,
                                 float* __restrict__ ga, int n) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 x = _mm256_loadu_ps(a + i);
    __m256 gv = _mm256_loadu_ps(g + i);
    __m256 d;
    switch (op) {
      case 1: { /* gelu */
        __m256 u = _mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f),
          _mm256_add_ps(x, _mm256_mul_ps(_mm256_set1_ps(0.044715f),
            _mm256_mul_ps(x, _mm256_mul_ps(x, x)))));
        __m256 th = tn_vtanhf(u);
        __m256 du = _mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f),
          _mm256_add_ps(one, _mm256_mul_ps(
            _mm256_set1_ps(3.0f * 0.044715f), _mm256_mul_ps(x, x))));
        d = _mm256_add_ps(
              _mm256_mul_ps(_mm256_set1_ps(0.5f),
                            _mm256_add_ps(one, th)),
              _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x),
                _mm256_mul_ps(_mm256_sub_ps(one,
                                _mm256_mul_ps(th, th)), du)));
        break; }
      case 2: { __m256 t = tn_vtanhf(x);
        d = _mm256_sub_ps(one, _mm256_mul_ps(t, t)); break; }
      case 3: { __m256 v = _mm256_div_ps(one, _mm256_add_ps(one,
                    tn_exp_f32_256(_mm256_sub_ps(zero, x))));
        d = _mm256_mul_ps(v, _mm256_sub_ps(one, v)); break; }
      case 12: { __m256 v = _mm256_div_ps(one, _mm256_add_ps(one,
                    tn_exp_f32_256(_mm256_sub_ps(zero, x))));
        d = _mm256_mul_ps(v, _mm256_add_ps(one,
              _mm256_mul_ps(x, _mm256_sub_ps(one, v)))); break; }
      default: d = tn_exp_f32_256(x); break; /* 4 exp */
    }
    tn_unary_ow ? _mm256_storeu_ps(ga + i, _mm256_mul_ps(gv, d)) : _mm256_storeu_ps(ga + i, _mm256_add_ps(_mm256_loadu_ps(ga + i), _mm256_mul_ps(gv, d)));
  }
  if (i < n) tn_unary_f32_bwd_scalar(op, a + i, g + i, ga + i, n - i, 0.0f);
}
static void tn_unary_f64_vec(int op, const double* __restrict__ a,
                             double* __restrict__ o, int n) {
  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d zero = _mm256_setzero_pd();
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d x = _mm256_loadu_pd(a + i);
    __m256d y;
    switch (op) {
      case 1: {
        __m256d u = _mm256_mul_pd(_mm256_set1_pd(0.7978845608028654),
          _mm256_add_pd(x, _mm256_mul_pd(_mm256_set1_pd(0.044715),
            _mm256_mul_pd(x, _mm256_mul_pd(x, x)))));
        y = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), x),
              _mm256_add_pd(one, tn_vtanh(u)));
        break; }
      case 2: y = tn_vtanh(x); break;
      case 3: y = _mm256_div_pd(one, _mm256_add_pd(one,
                    tn_vexp(_mm256_sub_pd(zero, x)))); break;
      case 4: y = tn_vexp(x); break;
      case 12: y = _mm256_div_pd(x, _mm256_add_pd(one,
                    tn_vexp(_mm256_sub_pd(zero, x)))); break;
      default: y = tn_vlog(x); break;
    }
    _mm256_storeu_pd(o + i, y);
  }
  if (i < n) tn_unary_f64_scalar(op, a + i, o + i, n - i, 0.0);
}
static void tn_unary_f64_bwd_vec(int op, const double* __restrict__ a,
                                 const double* __restrict__ g,
                                 double* __restrict__ ga, int n) {
  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d zero = _mm256_setzero_pd();
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d x = _mm256_loadu_pd(a + i);
    __m256d gv = _mm256_loadu_pd(g + i);
    __m256d d;
    switch (op) {
      case 1: {
        __m256d u = _mm256_mul_pd(_mm256_set1_pd(0.7978845608028654),
          _mm256_add_pd(x, _mm256_mul_pd(_mm256_set1_pd(0.044715),
            _mm256_mul_pd(x, _mm256_mul_pd(x, x)))));
        __m256d th = tn_vtanh(u);
        __m256d du = _mm256_mul_pd(_mm256_set1_pd(0.7978845608028654),
          _mm256_add_pd(one, _mm256_mul_pd(
            _mm256_set1_pd(3.0 * 0.044715), _mm256_mul_pd(x, x))));
        d = _mm256_add_pd(
              _mm256_mul_pd(_mm256_set1_pd(0.5),
                            _mm256_add_pd(one, th)),
              _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), x),
                _mm256_mul_pd(_mm256_sub_pd(one,
                                _mm256_mul_pd(th, th)), du)));
        break; }
      case 2: { __m256d t = tn_vtanh(x);
        d = _mm256_sub_pd(one, _mm256_mul_pd(t, t)); break; }
      case 3: { __m256d v = _mm256_div_pd(one, _mm256_add_pd(one,
                    tn_vexp(_mm256_sub_pd(zero, x))));
        d = _mm256_mul_pd(v, _mm256_sub_pd(one, v)); break; }
      case 12: { __m256d v = _mm256_div_pd(one, _mm256_add_pd(one,
                    tn_vexp(_mm256_sub_pd(zero, x))));
        d = _mm256_mul_pd(v, _mm256_add_pd(one,
              _mm256_mul_pd(x, _mm256_sub_pd(one, v)))); break; }
      default: d = tn_vexp(x); break;
    }
    tn_unary_ow ? _mm256_storeu_pd(ga + i, _mm256_mul_pd(gv, d)) : _mm256_storeu_pd(ga + i, _mm256_add_pd(_mm256_loadu_pd(ga + i), _mm256_mul_pd(gv, d)));
  }
  if (i < n) tn_unary_f64_bwd_scalar(op, a + i, g + i, ga + i, n - i, 0.0);
}
/* Transcendentais AVX-512: mesma formula do caminho AVX2, 16/8
   vias por chamada libmvec. Resto (<16/<8) cai no AVX2. */
#define TN_ATTR512_EW __attribute__((target("avx512f,fma")))
TN_ATTR512_EW
static void tn_unary_f32_vec512(int op, const float* __restrict__ a,
                                float* __restrict__ o, int n) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m512 x = _mm512_loadu_ps(a + i);
    __m512 y;
    switch (op) {
      case 1: { /* gelu */
        __m512 u = _mm512_mul_ps(_mm512_set1_ps(0.7978845608028654f),
          _mm512_add_ps(x, _mm512_mul_ps(_mm512_set1_ps(0.044715f),
            _mm512_mul_ps(x, _mm512_mul_ps(x, x)))));
        y = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x),
              _mm512_add_ps(one, tn_vtanhf512(u)));
        break; }
      case 2: y = tn_vtanhf512(x); break;
      case 3: y = _mm512_div_ps(one, _mm512_add_ps(one,
                    tn_vexpf512(_mm512_sub_ps(zero, x)))); break;
      case 4: y = tn_vexpf512(x); break;
      case 12: y = _mm512_div_ps(x, _mm512_add_ps(one,
                    tn_vexpf512(_mm512_sub_ps(zero, x)))); break;
      default: y = tn_vlogf512(x); break; /* 5 log */
    }
    _mm512_storeu_ps(o + i, y);
  }
  if (i < n) tn_unary_f32_vec(op, a + i, o + i, n - i);
}
TN_ATTR512_EW
static void tn_unary_f32_bwd_vec512(int op,
                                    const float* __restrict__ a,
                                    const float* __restrict__ g,
                                    float* __restrict__ ga, int n) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m512 x = _mm512_loadu_ps(a + i);
    __m512 gv = _mm512_loadu_ps(g + i);
    __m512 d;
    switch (op) {
      case 1: { /* gelu */
        __m512 u = _mm512_mul_ps(_mm512_set1_ps(0.7978845608028654f),
          _mm512_add_ps(x, _mm512_mul_ps(_mm512_set1_ps(0.044715f),
            _mm512_mul_ps(x, _mm512_mul_ps(x, x)))));
        __m512 th = tn_vtanhf512(u);
        __m512 du = _mm512_mul_ps(_mm512_set1_ps(0.7978845608028654f),
          _mm512_add_ps(one, _mm512_mul_ps(
            _mm512_set1_ps(3.0f * 0.044715f), _mm512_mul_ps(x, x))));
        d = _mm512_add_ps(
              _mm512_mul_ps(_mm512_set1_ps(0.5f),
                            _mm512_add_ps(one, th)),
              _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x),
                _mm512_mul_ps(_mm512_sub_ps(one,
                                _mm512_mul_ps(th, th)), du)));
        break; }
      case 2: { __m512 t = tn_vtanhf512(x);
        d = _mm512_sub_ps(one, _mm512_mul_ps(t, t)); break; }
      case 3: { __m512 v = _mm512_div_ps(one, _mm512_add_ps(one,
                    tn_vexpf512(_mm512_sub_ps(zero, x))));
        d = _mm512_mul_ps(v, _mm512_sub_ps(one, v)); break; }
      case 12: { __m512 v = _mm512_div_ps(one, _mm512_add_ps(one,
                    tn_vexpf512(_mm512_sub_ps(zero, x))));
        d = _mm512_mul_ps(v, _mm512_add_ps(one,
              _mm512_mul_ps(x, _mm512_sub_ps(one, v)))); break; }
      default: d = tn_vexpf512(x); break; /* 4 exp */
    }
    tn_unary_ow ? _mm512_storeu_ps(ga + i, _mm512_mul_ps(gv, d)) : _mm512_storeu_ps(ga + i, _mm512_add_ps(_mm512_loadu_ps(ga + i), _mm512_mul_ps(gv, d)));
  }
  if (i < n) tn_unary_f32_bwd_vec(op, a + i, g + i, ga + i, n - i);
}
TN_ATTR512_EW
static void tn_unary_f64_vec512(int op, const double* __restrict__ a,
                                double* __restrict__ o, int n) {
  const __m512d one = _mm512_set1_pd(1.0);
  const __m512d zero = _mm512_setzero_pd();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m512d x = _mm512_loadu_pd(a + i);
    __m512d y;
    switch (op) {
      case 1: {
        __m512d u = _mm512_mul_pd(_mm512_set1_pd(0.7978845608028654),
          _mm512_add_pd(x, _mm512_mul_pd(_mm512_set1_pd(0.044715),
            _mm512_mul_pd(x, _mm512_mul_pd(x, x)))));
        y = _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), x),
              _mm512_add_pd(one, tn_vtanh512(u)));
        break; }
      case 2: y = tn_vtanh512(x); break;
      case 3: y = _mm512_div_pd(one, _mm512_add_pd(one,
                    tn_vexp512(_mm512_sub_pd(zero, x)))); break;
      case 4: y = tn_vexp512(x); break;
      case 12: y = _mm512_div_pd(x, _mm512_add_pd(one,
                    tn_vexp512(_mm512_sub_pd(zero, x)))); break;
      default: y = tn_vlog512(x); break;
    }
    _mm512_storeu_pd(o + i, y);
  }
  if (i < n) tn_unary_f64_vec(op, a + i, o + i, n - i);
}
TN_ATTR512_EW
static void tn_unary_f64_bwd_vec512(int op,
                                    const double* __restrict__ a,
                                    const double* __restrict__ g,
                                    double* __restrict__ ga, int n) {
  const __m512d one = _mm512_set1_pd(1.0);
  const __m512d zero = _mm512_setzero_pd();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m512d x = _mm512_loadu_pd(a + i);
    __m512d gv = _mm512_loadu_pd(g + i);
    __m512d d;
    switch (op) {
      case 1: {
        __m512d u = _mm512_mul_pd(_mm512_set1_pd(0.7978845608028654),
          _mm512_add_pd(x, _mm512_mul_pd(_mm512_set1_pd(0.044715),
            _mm512_mul_pd(x, _mm512_mul_pd(x, x)))));
        __m512d th = tn_vtanh512(u);
        __m512d du = _mm512_mul_pd(_mm512_set1_pd(0.7978845608028654),
          _mm512_add_pd(one, _mm512_mul_pd(
            _mm512_set1_pd(3.0 * 0.044715), _mm512_mul_pd(x, x))));
        d = _mm512_add_pd(
              _mm512_mul_pd(_mm512_set1_pd(0.5),
                            _mm512_add_pd(one, th)),
              _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), x),
                _mm512_mul_pd(_mm512_sub_pd(one,
                                _mm512_mul_pd(th, th)), du)));
        break; }
      case 2: { __m512d t = tn_vtanh512(x);
        d = _mm512_sub_pd(one, _mm512_mul_pd(t, t)); break; }
      case 3: { __m512d v = _mm512_div_pd(one, _mm512_add_pd(one,
                    tn_vexp512(_mm512_sub_pd(zero, x))));
        d = _mm512_mul_pd(v, _mm512_sub_pd(one, v)); break; }
      case 12: { __m512d v = _mm512_div_pd(one, _mm512_add_pd(one,
                    tn_vexp512(_mm512_sub_pd(zero, x))));
        d = _mm512_mul_pd(v, _mm512_add_pd(one,
              _mm512_mul_pd(x, _mm512_sub_pd(one, v)))); break; }
      default: d = tn_vexp512(x); break;
    }
    tn_unary_ow ? _mm512_storeu_pd(ga + i, _mm512_mul_pd(gv, d)) : _mm512_storeu_pd(ga + i, _mm512_add_pd(_mm512_loadu_pd(ga + i), _mm512_mul_pd(gv, d)));
  }
  if (i < n) tn_unary_f64_bwd_vec(op, a + i, g + i, ga + i, n - i);
}
TN_ATTR512_EW
static void tn_softmax_exp_f32_512(const float* __restrict__ a,
                                   float* __restrict__ o, int n,
                                   float mx) {
  __m512 vmx = _mm512_set1_ps(mx);
  int i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(o + i, tn_vexpf512(
      _mm512_sub_ps(_mm512_loadu_ps(a + i), vmx)));
  for (; i < n; i++) o[i] = expf(a[i] - mx);
}
TN_ATTR512_EW
static void tn_softmax_exp_f64_512(const double* __restrict__ a,
                                   double* __restrict__ o, int n,
                                   double mx) {
  __m512d vmx = _mm512_set1_pd(mx);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm512_storeu_pd(o + i, tn_vexp512(
      _mm512_sub_pd(_mm512_loadu_pd(a + i), vmx)));
  for (; i < n; i++) o[i] = exp(a[i] - mx);
}
#endif /* TN_VEC_MATH */

/* Unaria grande com NT store: mesma conta dos caminhos vec/
   escalar, escrita streaming. Cabeca de alinhamento e cauda no
   escalar; pow (11) fica escalar inteiro. */
#ifdef TN_AVX2
#ifdef TN_VEC_MATH
static __m256 tn_trans_f32_256(int op, __m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 zero = _mm256_setzero_ps();
  switch (op) {
    case 1: {
      __m256 u = _mm256_mul_ps(_mm256_set1_ps(0.7978845608028654f),
        _mm256_add_ps(x, _mm256_mul_ps(_mm256_set1_ps(0.044715f),
          _mm256_mul_ps(x, _mm256_mul_ps(x, x)))));
      return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x),
             _mm256_add_ps(one, tn_vtanhf(u))); }
    case 2: return tn_vtanhf(x);
    case 3: return _mm256_div_ps(one, _mm256_add_ps(one,
                  tn_exp_f32_256(_mm256_sub_ps(zero, x))));
    case 4: return tn_exp_f32_256(x);
    case 12: return _mm256_div_ps(x, _mm256_add_ps(one,
                  tn_exp_f32_256(_mm256_sub_ps(zero, x))));
    default: return tn_vlogf(x);
  }
}
TN_ATTR512_EW
static __m512 tn_trans_f32_512(int op, __m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  switch (op) {
    case 1: {
      __m512 u = _mm512_mul_ps(_mm512_set1_ps(0.7978845608028654f),
        _mm512_add_ps(x, _mm512_mul_ps(_mm512_set1_ps(0.044715f),
          _mm512_mul_ps(x, _mm512_mul_ps(x, x)))));
      return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x),
             _mm512_add_ps(one, tn_vtanhf512(u))); }
    case 2: return tn_vtanhf512(x);
    case 3: return _mm512_div_ps(one, _mm512_add_ps(one,
                  tn_vexpf512(_mm512_sub_ps(zero, x))));
    case 4: return tn_vexpf512(x);
    case 12: return _mm512_div_ps(x, _mm512_add_ps(one,
                  tn_vexpf512(_mm512_sub_ps(zero, x))));
    default: return tn_vlogf512(x);
  }
}
static __m256d tn_trans_f64_256(int op, __m256d x) {
  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d zero = _mm256_setzero_pd();
  switch (op) {
    case 1: {
      __m256d u = _mm256_mul_pd(_mm256_set1_pd(0.7978845608028654),
        _mm256_add_pd(x, _mm256_mul_pd(_mm256_set1_pd(0.044715),
          _mm256_mul_pd(x, _mm256_mul_pd(x, x)))));
      return _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), x),
             _mm256_add_pd(one, tn_vtanh(u))); }
    case 2: return tn_vtanh(x);
    case 3: return _mm256_div_pd(one, _mm256_add_pd(one,
                  tn_vexp(_mm256_sub_pd(zero, x))));
    case 4: return tn_vexp(x);
    case 12: return _mm256_div_pd(x, _mm256_add_pd(one,
                  tn_vexp(_mm256_sub_pd(zero, x))));
    default: return tn_vlog(x);
  }
}
TN_ATTR512_EW
static __m512d tn_trans_f64_512(int op, __m512d x) {
  const __m512d one = _mm512_set1_pd(1.0);
  const __m512d zero = _mm512_setzero_pd();
  switch (op) {
    case 1: {
      __m512d u = _mm512_mul_pd(_mm512_set1_pd(0.7978845608028654),
        _mm512_add_pd(x, _mm512_mul_pd(_mm512_set1_pd(0.044715),
          _mm512_mul_pd(x, _mm512_mul_pd(x, x)))));
      return _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), x),
             _mm512_add_pd(one, tn_vtanh512(u))); }
    case 2: return tn_vtanh512(x);
    case 3: return _mm512_div_pd(one, _mm512_add_pd(one,
                  tn_vexp512(_mm512_sub_pd(zero, x))));
    case 4: return tn_vexp512(x);
    case 12: return _mm512_div_pd(x, _mm512_add_pd(one,
                  tn_vexp512(_mm512_sub_pd(zero, x))));
    default: return tn_vlog512(x);
  }
}
TN_ATTR512_EW
static int tn_unary_f32_nt512(int op, const float* __restrict__ a,
                              float* __restrict__ o, int i, int n) {
  for (; i + 16 <= n; i += 16)
    _mm512_stream_ps(o + i,
      tn_trans_f32_512(op, _mm512_loadu_ps(a + i)));
  return i;
}
TN_ATTR512_EW
static int tn_unary_f64_nt512(int op, const double* __restrict__ a,
                              double* __restrict__ o, int i, int n) {
  for (; i + 8 <= n; i += 8)
    _mm512_stream_pd(o + i,
      tn_trans_f64_512(op, _mm512_loadu_pd(a + i)));
  return i;
}
#endif /* TN_VEC_MATH */
static void tn_unary_f32_nt(int op, const float* __restrict__ a,
                            float* __restrict__ o, int n, float s) {
  if (op == 11) { tn_unary_f32_scalar(op, a, o, n, s); return; }
  int head = (int)(((32 - ((unsigned long)(void*)o & 31)) & 31) / 4);
  if (head > n) head = n;
  if (head > 0) tn_unary_f32_scalar(op, a, o, head, s);
  int i = head;
  int trans = (op >= 1 && op <= 5) || op == 12;
#ifdef TN_VEC_MATH
  if (trans && tn_vec512_ok()) {
    /* stream512 exige 64B: cabeca alinhou 32B; um chunk de 8
       (32B) alinha 64B quando falta. */
    if (((unsigned long)(void*)(o + i) & 63) != 0 && i + 8 <= n) {
      _mm256_stream_ps(o + i,
        tn_trans_f32_256(op, _mm256_loadu_ps(a + i)));
      i += 8;
    }
    i = tn_unary_f32_nt512(op, a, o, i, n);
  }
  if (trans && tn_vec_math_ok()) {
    for (; i + 8 <= n; i += 8)
      _mm256_stream_ps(o + i,
        tn_trans_f32_256(op, _mm256_loadu_ps(a + i)));
  } else
#endif
  if (!trans) {
    __m256 vs = _mm256_set1_ps(s);
    __m256 zero = _mm256_setzero_ps();
    __m256 sign = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
      __m256 x = _mm256_loadu_ps(a + i);
      __m256 y;
      switch (op) {
        case 0: y = _mm256_max_ps(x, zero); break;
        case 6: y = _mm256_sqrt_ps(x); break;
        case 7: y = _mm256_andnot_ps(sign, x); break;
        case 8: y = _mm256_sub_ps(zero, x); break;
        case 9: y = _mm256_add_ps(x, vs); break;
        case 13: y = _mm256_max_ps(x, vs); break;
        case 14: y = _mm256_min_ps(x, vs); break;
        default: y = _mm256_mul_ps(x, vs); break; /* 10 */
      }
      _mm256_stream_ps(o + i, y);
    }
  }
  if (i < n) tn_unary_f32_scalar(op, a + i, o + i, n - i, s);
  _mm_sfence();
}
static void tn_unary_f64_nt(int op, const double* __restrict__ a,
                            double* __restrict__ o, int n, double s) {
  if (op == 11) { tn_unary_f64_scalar(op, a, o, n, s); return; }
  int head = (int)(((32 - ((unsigned long)(void*)o & 31)) & 31) / 8);
  if (head > n) head = n;
  if (head > 0) tn_unary_f64_scalar(op, a, o, head, s);
  int i = head;
  int trans = (op >= 1 && op <= 5) || op == 12;
#ifdef TN_VEC_MATH
  if (trans && tn_vec512_ok()) {
    if (((unsigned long)(void*)(o + i) & 63) != 0 && i + 4 <= n) {
      _mm256_stream_pd(o + i,
        tn_trans_f64_256(op, _mm256_loadu_pd(a + i)));
      i += 4;
    }
    i = tn_unary_f64_nt512(op, a, o, i, n);
  }
  if (trans && tn_vec_math_ok()) {
    for (; i + 4 <= n; i += 4)
      _mm256_stream_pd(o + i,
        tn_trans_f64_256(op, _mm256_loadu_pd(a + i)));
  } else
#endif
  if (!trans) {
    __m256d vs = _mm256_set1_pd(s);
    __m256d zero = _mm256_setzero_pd();
    __m256d sign = _mm256_set1_pd(-0.0);
    for (; i + 4 <= n; i += 4) {
      __m256d x = _mm256_loadu_pd(a + i);
      __m256d y;
      switch (op) {
        case 0: y = _mm256_max_pd(x, zero); break;
        case 6: y = _mm256_sqrt_pd(x); break;
        case 7: y = _mm256_andnot_pd(sign, x); break;
        case 8: y = _mm256_sub_pd(zero, x); break;
        case 9: y = _mm256_add_pd(x, vs); break;
        case 13: y = _mm256_max_pd(x, vs); break;
        case 14: y = _mm256_min_pd(x, vs); break;
        default: y = _mm256_mul_pd(x, vs); break;
      }
      _mm256_stream_pd(o + i, y);
    }
  }
  if (i < n) tn_unary_f64_scalar(op, a + i, o + i, n - i, s);
  _mm_sfence();
}
#endif /* TN_AVX2 */

static void tn_unary_f32(int op, const float* __restrict__ a,
                         float* __restrict__ o, int n, float s) {
#ifdef TN_AVX2
  if (n >= 1048576 && !tn_no_nt()) {
    tn_unary_f32_nt(op, a, o, n, s);
    return;
  }
#endif
#ifdef TN_VEC_MATH
  if (((op >= 1 && op <= 5) || op == 12) && n >= 16 && tn_vec512_ok()) {
    tn_unary_f32_vec512(op, a, o, n);
    return;
  }
  if (((op >= 1 && op <= 5) || op == 12) && n >= 8 && tn_vec_math_ok()) {
    tn_unary_f32_vec(op, a, o, n);
    return;
  }
#endif
#ifdef TN_AVX2
  if (op == 6 && n >= 8) { /* sqrt exato, sem errno do libm */
    int i = 0;
    for (; i + 8 <= n; i += 8)
      _mm256_storeu_ps(o + i, _mm256_sqrt_ps(_mm256_loadu_ps(a + i)));
    for (; i < n; i++) o[i] = sqrtf(a[i]);
    return;
  }
#endif
  tn_unary_f32_scalar(op, a, o, n, s);
}
static void tn_unary_f64(int op, const double* __restrict__ a,
                         double* __restrict__ o, int n, double s) {
#ifdef TN_AVX2
  if (n >= 1048576 && !tn_no_nt()) {
    tn_unary_f64_nt(op, a, o, n, s);
    return;
  }
#endif
#ifdef TN_VEC_MATH
  if (((op >= 1 && op <= 5) || op == 12) && n >= 8 && tn_vec512_ok()) {
    tn_unary_f64_vec512(op, a, o, n);
    return;
  }
  if (((op >= 1 && op <= 5) || op == 12) && n >= 4 && tn_vec_math_ok()) {
    tn_unary_f64_vec(op, a, o, n);
    return;
  }
#endif
#ifdef TN_AVX2
  if (op == 6 && n >= 4) {
    int i = 0;
    for (; i + 4 <= n; i += 4)
      _mm256_storeu_pd(o + i, _mm256_sqrt_pd(_mm256_loadu_pd(a + i)));
    for (; i < n; i++) o[i] = sqrt(a[i]);
    return;
  }
#endif
  tn_unary_f64_scalar(op, a, o, n, s);
}
static void tn_unary_f32_bwd(int op, const float* __restrict__ a,
                             const float* __restrict__ g,
                             float* __restrict__ ga, int n, float s) {
#ifdef TN_VEC_MATH
  if (((op >= 1 && op <= 4) || op == 12) && n >= 16 && tn_vec512_ok()) {
    tn_unary_f32_bwd_vec512(op, a, g, ga, n);
    return;
  }
  if (((op >= 1 && op <= 4) || op == 12) && n >= 8 && tn_vec_math_ok()) {
    tn_unary_f32_bwd_vec(op, a, g, ga, n);
    return;
  }
#endif
  tn_unary_f32_bwd_scalar(op, a, g, ga, n, s);
}
static void tn_unary_f64_bwd(int op, const double* __restrict__ a,
                             const double* __restrict__ g,
                             double* __restrict__ ga, int n, double s) {
#ifdef TN_VEC_MATH
  if (((op >= 1 && op <= 4) || op == 12) && n >= 8 && tn_vec512_ok()) {
    tn_unary_f64_bwd_vec512(op, a, g, ga, n);
    return;
  }
  if (((op >= 1 && op <= 4) || op == 12) && n >= 4 && tn_vec_math_ok()) {
    tn_unary_f64_bwd_vec(op, a, g, ga, n);
    return;
  }
#endif
  tn_unary_f64_bwd_scalar(op, a, g, ga, n, s);
}

/* Softmax por linha: exp vetorizado quando da; max e soma na ordem
   sequencial antiga. */
static void tn_softmax_exp_f32(const float* __restrict__ a,
                               float* __restrict__ o, int n, float mx) {
#ifdef TN_VEC_MATH
  if (n >= 16 && tn_vec512_ok()) {
    tn_softmax_exp_f32_512(a, o, n, mx);
    return;
  }
  if (n >= 8 && tn_vec_math_ok()) {
    __m256 vmx = _mm256_set1_ps(mx);
    int i = 0;
    for (; i + 8 <= n; i += 8)
      _mm256_storeu_ps(o + i, tn_exp_f32_256(
        _mm256_sub_ps(_mm256_loadu_ps(a + i), vmx)));
    for (; i < n; i++) o[i] = expf(a[i] - mx);
    return;
  }
#endif
  for (int i = 0; i < n; i++) o[i] = expf(a[i] - mx);
}
static void tn_softmax_exp_f64(const double* __restrict__ a,
                               double* __restrict__ o, int n, double mx) {
#ifdef TN_VEC_MATH
  if (n >= 8 && tn_vec512_ok()) {
    tn_softmax_exp_f64_512(a, o, n, mx);
    return;
  }
  if (n >= 4 && tn_vec_math_ok()) {
    __m256d vmx = _mm256_set1_pd(mx);
    int i = 0;
    for (; i + 4 <= n; i += 4)
      _mm256_storeu_pd(o + i, tn_vexp(
        _mm256_sub_pd(_mm256_loadu_pd(a + i), vmx)));
    for (; i < n; i++) o[i] = exp(a[i] - mx);
    return;
  }
#endif
  for (int i = 0; i < n; i++) o[i] = exp(a[i] - mx);
}
#ifdef TN_AVX2
/* Linha softmax vetorizada: max exato, soma com 4 acumuladores
   (ordem muda, como a soma grande; a sequencial custava
   latencia de ~4 ciclos/elemento: softmax 8000x1000 Kaggle
   11,6 ms contra 5,8 do PyTorch), escala vetorizada. */
static void tn_softmax_row_f32(const float* __restrict__ a,
                               float* __restrict__ o, int n) {
  __m256 vmx = _mm256_set1_ps(a[0]);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(a + i));
  __m128 s = _mm_max_ps(_mm256_castps256_ps128(vmx),
                        _mm256_extractf128_ps(vmx, 1));
  s = _mm_max_ps(s, _mm_movehl_ps(s, s));
  s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
  float mx = _mm_cvtss_f32(s);
  for (; i < n; i++) if (a[i] > mx) mx = a[i];
  tn_softmax_exp_f32(a, o, n, mx);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
  i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(o + i));
    acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(o + i + 8));
    acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(o + i + 16));
    acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(o + i + 24));
  }
  for (; i + 8 <= n; i += 8)
    acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(o + i));
  __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1),
                             _mm256_add_ps(acc2, acc3));
  __m128 t = _mm_add_ps(_mm256_castps256_ps128(acc),
                        _mm256_extractf128_ps(acc, 1));
  t = _mm_add_ps(t, _mm_movehl_ps(t, t));
  t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
  float total = _mm_cvtss_f32(t);
  for (; i < n; i++) total += o[i];
  __m256 vinv = _mm256_set1_ps(1.0f / total);
  i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(o + i),
                                          vinv));
  float inv = 1.0f / total;
  for (; i < n; i++) o[i] *= inv;
}
static void tn_softmax_row_f64(const double* __restrict__ a,
                               double* __restrict__ o, int n) {
  __m256d vmx = _mm256_set1_pd(a[0]);
  int i = 0;
  for (; i + 4 <= n; i += 4)
    vmx = _mm256_max_pd(vmx, _mm256_loadu_pd(a + i));
  __m128d s = _mm_max_pd(_mm256_castpd256_pd128(vmx),
                         _mm256_extractf128_pd(vmx, 1));
  s = _mm_max_sd(s, _mm_shuffle_pd(s, s, 1));
  double mx = _mm_cvtsd_f64(s);
  for (; i < n; i++) if (a[i] > mx) mx = a[i];
  tn_softmax_exp_f64(a, o, n, mx);
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  __m256d acc2 = _mm256_setzero_pd(), acc3 = _mm256_setzero_pd();
  i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(o + i));
    acc1 = _mm256_add_pd(acc1, _mm256_loadu_pd(o + i + 4));
    acc2 = _mm256_add_pd(acc2, _mm256_loadu_pd(o + i + 8));
    acc3 = _mm256_add_pd(acc3, _mm256_loadu_pd(o + i + 12));
  }
  for (; i + 4 <= n; i += 4)
    acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(o + i));
  __m256d acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1),
                              _mm256_add_pd(acc2, acc3));
  __m128d t = _mm_add_pd(_mm256_castpd256_pd128(acc),
                         _mm256_extractf128_pd(acc, 1));
  t = _mm_add_sd(t, _mm_shuffle_pd(t, t, 1));
  double total = _mm_cvtsd_f64(t);
  for (; i < n; i++) total += o[i];
  __m256d vinv = _mm256_set1_pd(1.0 / total);
  i = 0;
  for (; i + 4 <= n; i += 4)
    _mm256_storeu_pd(o + i, _mm256_mul_pd(_mm256_loadu_pd(o + i),
                                          vinv));
  double inv = 1.0 / total;
  for (; i < n; i++) o[i] *= inv;
}
#define TN_SOFTMAX_ROW_CALL(T) \
  if (sizeof(T) == 4) { \
    for (int r = 0; r < rows; r++) \
      tn_softmax_row_f32((const float*)a + r * last, \
                         (float*)o + r * last, last); \
    return; \
  } else { \
    for (int r = 0; r < rows; r++) \
      tn_softmax_row_f64((const double*)a + r * last, \
                         (double*)o + r * last, last); \
    return; \
  }
#else
#define TN_SOFTMAX_ROW_CALL(T)
#endif
#define TN_SOFTMAX(T, NAME, EXPROW) \
static void NAME(const T* __restrict__ a, T* __restrict__ o, \
                 int rows, int last) { \
  TN_SOFTMAX_ROW_CALL(T) \
  for (int r = 0; r < rows; r++) { \
    const T* arow = a + r * last; \
    T* orow = o + r * last; \
    T mx = arow[0]; \
    for (int j = 1; j < last; j++) if (arow[j] > mx) mx = arow[j]; \
    EXPROW(arow, orow, last, mx); \
    T total = 0; \
    for (int j = 0; j < last; j++) total += orow[j]; \
    T inv = (T)1 / total; \
    for (int j = 0; j < last; j++) orow[j] *= inv; \
  } \
} \
static void NAME##_bwd(const T* __restrict__ o, \
                       const T* __restrict__ g, T* __restrict__ ga, \
                       int rows, int last) { \
  for (int r = 0; r < rows; r++) { \
    const T* orow = o + r * last; \
    const T* grow = g + r * last; \
    T* garow = ga + r * last; \
    T dot = 0; \
    for (int j = 0; j < last; j++) dot += grow[j] * orow[j]; \
    for (int j = 0; j < last; j++) \
      garow[j] += orow[j] * (grow[j] - dot); \
  } \
}
TN_SOFTMAX(float, tn_softmax_f32, tn_softmax_exp_f32)
TN_SOFTMAX(double, tn_softmax_f64, tn_softmax_exp_f64)

/* Reducoes. Soma grande: acumuladores vetoriais em registrador
   (ordem de soma muda; ver cabecalho). Max/argmax: empate fica com
   o primeiro, como no caminho generico antigo. */
#ifdef TN_AVX2
static float tn_hsum_ps(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                        _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}
static double tn_hsum_pd(__m256d v) {
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v),
                         _mm256_extractf128_pd(v, 1));
  s = _mm_add_sd(s, _mm_shuffle_pd(s, s, 1));
  return _mm_cvtsd_f64(s);
}
static float tn_sum_range_f32(const float* __restrict__ a, int n) {
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a + i));
    acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(a + i + 8));
    acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(a + i + 16));
    acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(a + i + 24));
  }
  for (; i + 8 <= n; i += 8)
    acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a + i));
  float total = tn_hsum_ps(_mm256_add_ps(
    _mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < n; i++) total += a[i];
  return total;
}
static double tn_sum_range_f64(const double* __restrict__ a, int n) {
  __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
  __m256d acc2 = _mm256_setzero_pd(), acc3 = _mm256_setzero_pd();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(a + i));
    acc1 = _mm256_add_pd(acc1, _mm256_loadu_pd(a + i + 4));
    acc2 = _mm256_add_pd(acc2, _mm256_loadu_pd(a + i + 8));
    acc3 = _mm256_add_pd(acc3, _mm256_loadu_pd(a + i + 12));
  }
  for (; i + 4 <= n; i += 4)
    acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(a + i));
  double total = tn_hsum_pd(_mm256_add_pd(
    _mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3)));
  for (; i < n; i++) total += a[i];
  return total;
}
#else
static float tn_sum_range_f32(const float* __restrict__ a, int n) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i]; s1 += a[i+1]; s2 += a[i+2]; s3 += a[i+3];
  }
  float total = (s0 + s1) + (s2 + s3);
  for (; i < n; i++) total += a[i];
  return total;
}
static double tn_sum_range_f64(const double* __restrict__ a, int n) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i]; s1 += a[i+1]; s2 += a[i+2]; s3 += a[i+3];
  }
  double total = (s0 + s1) + (s2 + s3);
  for (; i < n; i++) total += a[i];
  return total;
}
#endif
static int tn_ew_threads_ok(void);
#define TN_REDUCE(T, NAME, SUMRANGE) \
typedef struct { \
  const T* a; T* partials; int n, chunk; \
} NAME##_sum_ctx; \
static void NAME##_sum_task(void* vctx, int task) { \
  NAME##_sum_ctx* c = (NAME##_sum_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  c->partials[task] = begin < end \
    ? SUMRANGE(c->a + begin, end - begin) : (T)0; \
} \
static T NAME##_sum_all(const T* __restrict__ a, int n, T scale) { \
  int threads = tn_gemm_threads(); \
  if (n < 2097152 || threads <= 1 || !tn_ew_threads_ok()) \
    return SUMRANGE(a, n) * scale; \
  int want = threads * 2; \
  int chunk = (n + want - 1) / want; \
  int ntasks = (n + chunk - 1) / chunk; \
  T partials[128]; \
  NAME##_sum_ctx c; \
  c.a = a; c.partials = partials; c.n = n; c.chunk = chunk; \
  tn_parfor(NAME##_sum_task, &c, ntasks, n); \
  T total = 0; \
  for (int t = 0; t < ntasks; t++) total += partials[t]; \
  return total * scale; \
} \
typedef struct { \
  const T* g; const T* a; T* ga; T* o; \
  int rows, cols, chunk, mode; T scale; \
} NAME##_row_ctx; \
static void NAME##_row_task(void* vctx, int task) { \
  NAME##_row_ctx* c = (NAME##_row_ctx*)vctx; \
  int begin = task * c->chunk; \
  if (c->mode <= 1) { \
    int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                         : c->rows; \
    if (c->mode == 0) { \
      for (int i = begin; i < end; i++) c->ga[i] += c->scale; \
    } else { \
      for (int i = begin; i < end; i++) c->ga[i] = c->scale; \
    } \
    return; \
  } \
  if (c->mode == 5) { \
    int end = begin + c->chunk < c->cols ? begin + c->chunk \
                                         : c->cols; \
    for (int j = begin; j < end; j++) c->o[j] = 0; \
    if (c->scale == (T)1) { \
      for (int r = 0; r < c->rows; r++) { \
        const T* arow = c->a + (long)r * c->cols; \
        for (int j = begin; j < end; j++) c->o[j] += arow[j]; \
      } \
    } else { \
      for (int r = 0; r < c->rows; r++) { \
        const T* arow = c->a + (long)r * c->cols; \
        for (int j = begin; j < end; j++) \
          c->o[j] += arow[j] * c->scale; \
      } \
    } \
    return; \
  } \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  for (int r = begin; r < end; r++) { \
    if (c->mode == 2) { \
      T v = c->g[r] * c->scale; \
      T* garow = c->ga + (long)r * c->cols; \
      for (int j = 0; j < c->cols; j++) garow[j] += v; \
    } else if (c->mode == 3) { \
      T* garow = c->ga + (long)r * c->cols; \
      for (int j = 0; j < c->cols; j++) \
        garow[j] += c->g[j] * c->scale; \
    } else { \
      c->o[r] = SUMRANGE(c->a + (long)r * c->cols, c->cols) \
                * c->scale; \
    } \
  } \
} \
static void NAME##_row_run(NAME##_row_ctx* c, long total) { \
  int threads = tn_gemm_threads(); \
  int units = c->mode == 5 ? c->cols : c->rows; \
  if (total < 2097152 || threads <= 1 || units <= 1 || \
      !tn_ew_threads_ok()) { \
    c->chunk = units; \
    NAME##_row_task(c, 0); \
    return; \
  } \
  int want = threads * 4; \
  c->chunk = (units + want - 1) / want; \
  if (c->chunk < 1) c->chunk = 1; \
  tn_parfor(NAME##_row_task, c, \
            (units + c->chunk - 1) / c->chunk, total); \
} \
static void NAME##_sum_last(const T* __restrict__ a, \
                            T* __restrict__ o, int rows, int last, \
                            T scale) { \
  for (int r = 0; r < rows; r++) \
    o[r] = SUMRANGE(a + (long)r * last, last) * scale; \
} \
static void NAME##_sum_first(const T* __restrict__ a, \
                             T* __restrict__ o, int rows, int cols, \
                             T scale) { \
  for (int j = 0; j < cols; j++) o[j] = 0; \
  if (scale == (T)1) { \
    for (int r = 0; r < rows; r++) { \
      const T* arow = a + (long)r * cols; \
      for (int j = 0; j < cols; j++) o[j] += arow[j]; \
    } \
  } else { \
    for (int r = 0; r < rows; r++) { \
      const T* arow = a + (long)r * cols; \
      for (int j = 0; j < cols; j++) o[j] += arow[j] * scale; \
    } \
  } \
} \
static void NAME##_add_scalar(T* __restrict__ ga, int n, T v) { \
  NAME##_row_ctx c; \
  c.g = 0; c.a = 0; c.ga = ga; c.o = 0; \
  c.rows = n; c.cols = 1; c.mode = 0; c.scale = v; \
  NAME##_row_run(&c, n); \
} \
static void NAME##_fill_scalar(T* __restrict__ ga, int n, T v) { \
  NAME##_row_ctx c; \
  c.g = 0; c.a = 0; c.ga = ga; c.o = 0; \
  c.rows = n; c.cols = 1; c.mode = 1; c.scale = v; \
  NAME##_row_run(&c, n); \
} \
static void NAME##_bcast_last_bwd(const T* __restrict__ g, \
                                  T* __restrict__ ga, int rows, \
                                  int last, T scale) { \
  NAME##_row_ctx c; \
  c.g = g; c.a = 0; c.ga = ga; c.o = 0; \
  c.rows = rows; c.cols = last; c.mode = 2; c.scale = scale; \
  NAME##_row_run(&c, (long)rows * last); \
} \
static void NAME##_bcast_first_bwd(const T* __restrict__ g, \
                                   T* __restrict__ ga, int rows, \
                                   int cols, T scale) { \
  NAME##_row_ctx c; \
  c.g = g; c.a = 0; c.ga = ga; c.o = 0; \
  c.rows = rows; c.cols = cols; c.mode = 3; c.scale = scale; \
  NAME##_row_run(&c, (long)rows * cols); \
} \
static void NAME##_max_last(const T* __restrict__ a, \
                            T* __restrict__ o, int* __restrict__ arg, \
                            int rows, int last) { \
  for (int r = 0; r < rows; r++) { \
    const T* arow = a + r * last; \
    T mx = (T)-INFINITY; \
    int am = 0; \
    for (int j = 0; j < last; j++) \
      if (arow[j] > mx) { mx = arow[j]; am = j; } \
    o[r] = mx; \
    arg[r] = am; \
  } \
} \
static void NAME##_max_first(const T* __restrict__ a, \
                             T* __restrict__ o, int* __restrict__ arg, \
                             int rows, int cols) { \
  for (int j = 0; j < cols; j++) { o[j] = (T)-INFINITY; arg[j] = 0; } \
  for (int r = 0; r < rows; r++) { \
    const T* arow = a + r * cols; \
    for (int j = 0; j < cols; j++) \
      if (arow[j] > o[j]) { o[j] = arow[j]; arg[j] = r; } \
  } \
}
TN_REDUCE(float, tn_red_f32, tn_sum_range_f32)
TN_REDUCE(double, tn_red_f64, tn_sum_range_f64)
/* Max sem argmax (inferencia): vetoriza. NaN nao vence, como no
   caminho com argmax (maxps com o acumulador no 2o operando). */
#ifdef TN_AVX2
static void tn_red_f32_max_last_val(const float* __restrict__ a,
                                    float* __restrict__ o,
                                    int rows, int last) {
  for (int r = 0; r < rows; r++) {
    const float* arow = a + r * last;
    __m256 acc = _mm256_set1_ps(-INFINITY);
    int j = 0;
    for (; j + 8 <= last; j += 8)
      acc = _mm256_max_ps(_mm256_loadu_ps(arow + j), acc);
    __m128 s = _mm_max_ps(_mm256_castps256_ps128(acc),
                          _mm256_extractf128_ps(acc, 1));
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
    float mx = _mm_cvtss_f32(s);
    for (; j < last; j++) if (arow[j] > mx) mx = arow[j];
    o[r] = mx;
  }
}
static void tn_red_f64_max_last_val(const double* __restrict__ a,
                                    double* __restrict__ o,
                                    int rows, int last) {
  for (int r = 0; r < rows; r++) {
    const double* arow = a + r * last;
    __m256d acc = _mm256_set1_pd(-INFINITY);
    int j = 0;
    for (; j + 4 <= last; j += 4)
      acc = _mm256_max_pd(_mm256_loadu_pd(arow + j), acc);
    __m128d s = _mm_max_pd(_mm256_castpd256_pd128(acc),
                           _mm256_extractf128_pd(acc, 1));
    s = _mm_max_sd(s, _mm_shuffle_pd(s, s, 1));
    double mx = _mm_cvtsd_f64(s);
    for (; j < last; j++) if (arow[j] > mx) mx = arow[j];
    o[r] = mx;
  }
}
static void tn_red_f32_max_first_val(const float* __restrict__ a,
                                     float* __restrict__ o,
                                     int rows, int cols) {
  for (int j = 0; j < cols; j++) o[j] = -INFINITY;
  for (int r = 0; r < rows; r++) {
    const float* arow = a + r * cols;
    int j = 0;
    for (; j + 8 <= cols; j += 8)
      _mm256_storeu_ps(o + j, _mm256_max_ps(
        _mm256_loadu_ps(arow + j), _mm256_loadu_ps(o + j)));
    for (; j < cols; j++) if (arow[j] > o[j]) o[j] = arow[j];
  }
}
static void tn_red_f64_max_first_val(const double* __restrict__ a,
                                     double* __restrict__ o,
                                     int rows, int cols) {
  for (int j = 0; j < cols; j++) o[j] = -INFINITY;
  for (int r = 0; r < rows; r++) {
    const double* arow = a + r * cols;
    int j = 0;
    for (; j + 4 <= cols; j += 4)
      _mm256_storeu_pd(o + j, _mm256_max_pd(
        _mm256_loadu_pd(arow + j), _mm256_loadu_pd(o + j)));
    for (; j < cols; j++) if (arow[j] > o[j]) o[j] = arow[j];
  }
}
#else
#define TN_MAX_VAL(T, NAME) \
static void NAME##_max_last_val(const T* __restrict__ a, \
                                T* __restrict__ o, int rows, int last) { \
  for (int r = 0; r < rows; r++) { \
    const T* arow = a + r * last; \
    T mx = (T)-INFINITY; \
    for (int j = 0; j < last; j++) if (arow[j] > mx) mx = arow[j]; \
    o[r] = mx; \
  } \
} \
static void NAME##_max_first_val(const T* __restrict__ a, \
                                 T* __restrict__ o, int rows, int cols) { \
  for (int j = 0; j < cols; j++) o[j] = (T)-INFINITY; \
  for (int r = 0; r < rows; r++) { \
    const T* arow = a + r * cols; \
    for (int j = 0; j < cols; j++) if (arow[j] > o[j]) o[j] = arow[j]; \
  } \
}
TN_MAX_VAL(float, tn_red_f32)
TN_MAX_VAL(double, tn_red_f64)
#endif

/* Elementwise/reducao por linha com threads (pool do GEMM, definido
   mais abaixo neste arquivo). Medido no Kaggle (Xeon, 4 threads,
   mesma sessao que o PyTorch 2.11): add 8M f32 torchnim 23,3 ms
   contra 13,3 do PyTorch -- ele paraleliza elementwise, nos nao.
   Em host disputado thread extra queima cpu-time (medido antes:
   cpu +10-30%), entao so acima de 2M elementos e desligavel com
   TORCHNIM_EW_THREADS=0. Fatias disjuntas: resultado identico. */
typedef void (*tn_range_fn)(void* ctx, int begin, int end);
typedef struct {
  tn_range_fn fn;
  void* ctx;
  int n;
  int chunk;
} tn_range_ctx;
static void tn_range_task(void* vctx, int task) {
  tn_range_ctx* x = (tn_range_ctx*)vctx;
  int begin = task * x->chunk;
  int end = begin + x->chunk < x->n ? begin + x->chunk : x->n;
  if (begin < end) x->fn(x->ctx, begin, end);
}
static int tn_ew_threads_ok(void) {
  const char* e = getenv("TORCHNIM_EW_THREADS");
  return !(e && e[0] == '0');
}
static void tn_par_range(tn_range_fn fn, void* ctx, int n, int align) {
  int threads = tn_gemm_threads();
  /* sem cache: getenv por chamada (faixas, nao elementos)
     permite A/B de granularidade no mesmo processo */
  const char* emin = getenv("TORCHNIM_EW_MIN");
  int ew_min = emin ? atoi(emin) : 2097152;
  if (ew_min < 1) ew_min = 1;
  if (n < ew_min || threads <= 1 || !tn_ew_threads_ok()) {
    fn(ctx, 0, n);
    return;
  }
  const char* emult = getenv("TORCHNIM_EW_MULT");
  int mult = emult ? atoi(emult) : 2;
  if (mult < 1) mult = 1;
  int want = threads * mult;
  int chunk = (n + want - 1) / want;
  if (align > 1) chunk = ((chunk + align - 1) / align) * align;
  if (chunk < align) chunk = align;
  tn_range_ctx rc;
  rc.fn = fn; rc.ctx = ctx; rc.n = n; rc.chunk = chunk;
  tn_parfor(tn_range_task, &rc, (n + chunk - 1) / chunk, n);
}
/* NT por tamanho TOTAL (>= 4M): a faixa de thread de um add 8M
   tem 1M elementos e nao passava do limiar serial de 1M/faixa
   (Kaggle: add 10,3 ms contra 4,0 do PyTorch, NT desligado). */
#define TN_PAR_BIN(T, NAME, IMPL, NTIMPL) \
typedef struct { \
  int op, mode, mod, useNt; const T* a; const T* b; T* o; \
} NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  const T* a = x->a; const T* b = x->b; \
  if (x->mode == 0) { a += begin; b += begin; } \
  else if (x->mode == 1) { a += begin; } \
  else if (x->mode == 2) { b += begin; } \
  else if (x->mode == 3) { a += begin; b += begin / x->mod; } \
  else { a += begin / x->mod; b += begin; } \
  if (x->useNt) \
    NTIMPL(x->op, x->mode, a, b, x->o + begin, end - begin, x->mod); \
  else \
    IMPL(x->op, x->mode, a, b, x->o + begin, end - begin, x->mod); \
} \
static void NAME(int op, int mode, const T* a, const T* b, T* o, \
                 int n, int mod) { \
  NAME##_ctx ctx; \
  ctx.op = op; ctx.mode = mode; ctx.mod = mod; \
  ctx.useNt = n >= 4194304 && !tn_no_nt() && \
    (mode == 0 || mod % (sizeof(T) == 4 ? 8 : 4) == 0); \
  ctx.a = a; ctx.b = b; ctx.o = o; \
  tn_par_range(NAME##_range, &ctx, n, mode == 0 ? 8 : mod); \
}
TN_PAR_BIN(float, tn_bin_f32_par, tn_bin_f32, tn_bin_f32_nt)
TN_PAR_BIN(double, tn_bin_f64_par, tn_bin_f64, tn_bin_f64_nt)
/* Backward binario: so mode 0 paraleliza (nos modos broadcast o
   gradiente do lado curto acumula entre fatias: corrida). */
#define TN_PAR_BIN_BWD(T, NAME, IMPL) \
typedef struct { \
  int op, mode, mod, doA, doB, owA, owB; \
  const T* a; const T* b; const T* g; T* ga; T* gb; \
} NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  IMPL(x->op, 0, x->a + begin, x->b + begin, x->g + begin, \
       x->ga + begin, x->gb + begin, end - begin, x->mod, \
       x->doA, x->doB, x->owA, x->owB); \
} \
static void NAME(int op, int mode, const T* a, const T* b, \
                 const T* g, T* ga, T* gb, int n, int mod, \
                 int doA, int doB, int owA, int owB) { \
  if (mode != 0) { \
    IMPL(op, mode, a, b, g, ga, gb, n, mod, doA, doB, owA, owB); \
    return; \
  } \
  NAME##_ctx ctx; \
  ctx.op = op; ctx.mode = mode; ctx.mod = mod; \
  ctx.doA = doA; ctx.doB = doB; ctx.owA = owA; ctx.owB = owB; \
  ctx.a = a; ctx.b = b; ctx.g = g; ctx.ga = ga; ctx.gb = gb; \
  tn_par_range(NAME##_range, &ctx, n, 8); \
}
TN_PAR_BIN_BWD(float, tn_bin_bwd_f32_par, tn_bin_bwd_f32)
TN_PAR_BIN_BWD(double, tn_bin_bwd_f64_par, tn_bin_bwd_f64)
#define TN_PAR_UNARY(T, NAME, IMPL, NTIMPL) \
typedef struct { int op, useNt; const T* a; T* o; T s; } NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  if (x->useNt) \
    NTIMPL(x->op, x->a + begin, x->o + begin, end - begin, x->s); \
  else \
    IMPL(x->op, x->a + begin, x->o + begin, end - begin, x->s); \
} \
static void NAME(int op, const T* a, T* o, int n, T s) { \
  NAME##_ctx ctx; \
  ctx.op = op; ctx.a = a; ctx.o = o; ctx.s = s; \
  ctx.useNt = n >= 4194304 && !tn_no_nt(); \
  tn_par_range(NAME##_range, &ctx, n, 8); \
}
#ifdef TN_AVX2
TN_PAR_UNARY(float, tn_unary_f32_par, tn_unary_f32, tn_unary_f32_nt)
TN_PAR_UNARY(double, tn_unary_f64_par, tn_unary_f64, tn_unary_f64_nt)
#else
TN_PAR_UNARY(float, tn_unary_f32_par, tn_unary_f32, tn_unary_f32)
TN_PAR_UNARY(double, tn_unary_f64_par, tn_unary_f64, tn_unary_f64)
#endif
#define TN_PAR_UNARY_BWD(T, NAME, IMPL) \
typedef struct { \
  int op, ow; const T* a; const T* g; T* ga; T s; \
} NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  tn_unary_ow = x->ow; \
  IMPL(x->op, x->a + begin, x->g + begin, x->ga + begin, \
       end - begin, x->s); \
  tn_unary_ow = 0; \
} \
static void NAME(int op, const T* a, const T* g, T* ga, int n, \
                 T s, int ow) { \
  NAME##_ctx ctx; \
  ctx.op = op; ctx.ow = ow; ctx.a = a; ctx.g = g; ctx.ga = ga; \
  ctx.s = s; \
  tn_par_range(NAME##_range, &ctx, n, 8); \
}
TN_PAR_UNARY_BWD(float, tn_unary_f32_bwd_par, tn_unary_f32_bwd)
TN_PAR_UNARY_BWD(double, tn_unary_f64_bwd_par, tn_unary_f64_bwd)
/* Por linha: softmax fwd/bwd, sum/max ultima dim. O range e sobre
   linhas; o limiar de 2M vale p/ rows*cols (passado como n). */
#define TN_PAR_ROWS(T, NAME, IMPL) \
typedef struct { const T* a; T* o; int last; } NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  IMPL(x->a + (long)begin * x->last, x->o + (long)begin * x->last, \
       end - begin, x->last); \
} \
static void NAME(const T* a, T* o, int rows, int last) { \
  NAME##_ctx ctx; \
  ctx.a = a; ctx.o = o; ctx.last = last; \
  int threads = tn_gemm_threads(); \
  if ((long long)rows * last < 2097152 || threads <= 1 || \
      !tn_ew_threads_ok()) { \
    IMPL(a, o, rows, last); \
    return; \
  } \
  int want = threads * 2; \
  int chunk = (rows + want - 1) / want; \
  if (chunk < 1) chunk = 1; \
  tn_range_ctx rc; \
  rc.fn = NAME##_range; rc.ctx = &ctx; rc.n = rows; \
  rc.chunk = chunk; \
  tn_parfor(tn_range_task, &rc, (rows + chunk - 1) / chunk, \
            (long long)rows * last); \
}
TN_PAR_ROWS(float, tn_softmax_f32_par, tn_softmax_f32)
TN_PAR_ROWS(double, tn_softmax_f64_par, tn_softmax_f64)
#define TN_PAR_ROWS_BWD(T, NAME, IMPL) \
typedef struct { const T* o; const T* g; T* ga; int last; } \
  NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  IMPL(x->o + (long)begin * x->last, x->g + (long)begin * x->last, \
       x->ga + (long)begin * x->last, end - begin, x->last); \
} \
static void NAME(const T* o, const T* g, T* ga, int rows, \
                 int last) { \
  NAME##_ctx ctx; \
  ctx.o = o; ctx.g = g; ctx.ga = ga; ctx.last = last; \
  int threads = tn_gemm_threads(); \
  if ((long long)rows * last < 2097152 || threads <= 1 || \
      !tn_ew_threads_ok()) { \
    IMPL(o, g, ga, rows, last); \
    return; \
  } \
  int want = threads * 2; \
  int chunk = (rows + want - 1) / want; \
  if (chunk < 1) chunk = 1; \
  tn_range_ctx rc; \
  rc.fn = NAME##_range; rc.ctx = &ctx; rc.n = rows; \
  rc.chunk = chunk; \
  tn_parfor(tn_range_task, &rc, (rows + chunk - 1) / chunk, \
            (long long)rows * last); \
}
TN_PAR_ROWS_BWD(float, tn_softmax_f32_bwd_par, tn_softmax_f32_bwd)
TN_PAR_ROWS_BWD(double, tn_softmax_f64_bwd_par, tn_softmax_f64_bwd)
#define TN_PAR_SUM_LAST(T, NAME, IMPL) \
typedef struct { const T* a; T* o; int last; T scale; } \
  NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  IMPL(x->a + (long)begin * x->last, x->o + begin, end - begin, \
       x->last, x->scale); \
} \
static void NAME(const T* a, T* o, int rows, int last, T scale) { \
  NAME##_ctx ctx; \
  ctx.a = a; ctx.o = o; ctx.last = last; ctx.scale = scale; \
  int threads = tn_gemm_threads(); \
  if ((long long)rows * last < 2097152 || threads <= 1 || \
      !tn_ew_threads_ok()) { \
    IMPL(a, o, rows, last, scale); \
    return; \
  } \
  int want = threads * 2; \
  int chunk = (rows + want - 1) / want; \
  if (chunk < 1) chunk = 1; \
  tn_range_ctx rc; \
  rc.fn = NAME##_range; rc.ctx = &ctx; rc.n = rows; \
  rc.chunk = chunk; \
  tn_parfor(tn_range_task, &rc, (rows + chunk - 1) / chunk, \
            (long long)rows * last); \
}
TN_PAR_SUM_LAST(float, tn_red_f32_sum_last_par, tn_red_f32_sum_last)
TN_PAR_SUM_LAST(double, tn_red_f64_sum_last_par, tn_red_f64_sum_last)
/* max ultima dim: saida [rows], offset da faixa e begin (nao
   begin*last como no softmax; bug achado pelo bench 4096x1024
   inferencia: escrita fora do buffer). */
#define TN_PAR_MAX_LAST(T, NAME, IMPL) \
typedef struct { const T* a; T* o; int last; } NAME##_ctx; \
static void NAME##_range(void* vctx, int begin, int end) { \
  NAME##_ctx* x = (NAME##_ctx*)vctx; \
  IMPL(x->a + (long)begin * x->last, x->o + begin, end - begin, \
       x->last); \
} \
static void NAME(const T* a, T* o, int rows, int last) { \
  NAME##_ctx ctx; \
  ctx.a = a; ctx.o = o; ctx.last = last; \
  int threads = tn_gemm_threads(); \
  if ((long long)rows * last < 2097152 || threads <= 1 || \
      !tn_ew_threads_ok()) { \
    IMPL(a, o, rows, last); \
    return; \
  } \
  int want = threads * 2; \
  int chunk = (rows + want - 1) / want; \
  if (chunk < 1) chunk = 1; \
  tn_range_ctx rc; \
  rc.fn = NAME##_range; rc.ctx = &ctx; rc.n = rows; \
  rc.chunk = chunk; \
  tn_parfor(tn_range_task, &rc, (rows + chunk - 1) / chunk, \
            (long long)rows * last); \
}
TN_PAR_MAX_LAST(float, tn_red_f32_max_last_val_par,
                tn_red_f32_max_last_val)
TN_PAR_MAX_LAST(double, tn_red_f64_max_last_val_par,
                tn_red_f64_max_last_val)

/* Cross-entropy fundida CPU: por linha, softmax estavel + loss;
   guarda probs p/ o backward (grad = (probs - onehot) * g/N).
   A composicao logSoftmax+gather+mean custava ~42 cpu_ms num
   4096x1024 fwd+bwd. Threads por linha acima de 2M elementos.
   f32 AVX2: max/soma/escala vetorizados (CE 4096x1000 Kaggle
   8,5 ms contra 7,0 do PyTorch com max/soma escalares). */
#ifdef TN_AVX2
static float tn_ce_row_max_sum(const float* __restrict__ lr,
                               float* __restrict__ pr, int cols,
                               float* mx_out) {
  __m256 vmx = _mm256_set1_ps(lr[0]);
  int j = 0;
  for (; j + 8 <= cols; j += 8)
    vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(lr + j));
  __m128 s = _mm_max_ps(_mm256_castps256_ps128(vmx),
                        _mm256_extractf128_ps(vmx, 1));
  s = _mm_max_ps(s, _mm_movehl_ps(s, s));
  s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
  float mx = _mm_cvtss_f32(s);
  for (; j < cols; j++) if (lr[j] > mx) mx = lr[j];
  *mx_out = mx;
  tn_softmax_exp_f32(lr, pr, cols, mx);
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  j = 0;
  for (; j + 32 <= cols; j += 32) {
    a0 = _mm256_add_ps(a0, _mm256_loadu_ps(pr + j));
    a1 = _mm256_add_ps(a1, _mm256_loadu_ps(pr + j + 8));
    a2 = _mm256_add_ps(a2, _mm256_loadu_ps(pr + j + 16));
    a3 = _mm256_add_ps(a3, _mm256_loadu_ps(pr + j + 24));
  }
  for (; j + 8 <= cols; j += 8)
    a0 = _mm256_add_ps(a0, _mm256_loadu_ps(pr + j));
  float total = tn_hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                         _mm256_add_ps(a2, a3)));
  for (; j < cols; j++) total += pr[j];
  return total;
}
static void tn_ce_f32_fwd_rows_vec(const float* logits,
    const int* targets, float* probs, float* row_loss,
    int r0, int r1, int cols) {
  for (int r = r0; r < r1; r++) {
    const float* lr = logits + (long)r * cols;
    float* pr = probs + (long)r * cols;
    float mx;
    float total = tn_ce_row_max_sum(lr, pr, cols, &mx);
    __m256 vinv = _mm256_set1_ps(1.0f / total);
    int j = 0;
    for (; j + 8 <= cols; j += 8)
      _mm256_storeu_ps(pr + j, _mm256_mul_ps(
        _mm256_loadu_ps(pr + j), vinv));
    float inv = 1.0f / total;
    for (; j < cols; j++) pr[j] *= inv;
    row_loss[r] = (mx - lr[targets[r]]) + logf(total);
  }
}
static void tn_ce_f32_bwd_rows_vec(const float* probs,
    const int* targets, float* gx, float coef, int r0, int r1,
    int cols) {
  __m256 vcoef = _mm256_set1_ps(coef);
  for (int r = r0; r < r1; r++) {
    const float* pr = probs + (long)r * cols;
    float* gr = gx + (long)r * cols;
    int j = 0;
    for (; j + 8 <= cols; j += 8)
      _mm256_storeu_ps(gr + j, _mm256_fmadd_ps(
        _mm256_loadu_ps(pr + j), vcoef, _mm256_loadu_ps(gr + j)));
    for (; j < cols; j++) gr[j] += pr[j] * coef;
    gr[targets[r]] -= coef;
  }
}
static void tn_logsoftmax_f32_fwd_rows_vec(const float* x, float* y,
    float* probs, int r0, int r1, int cols) {
  for (int r = r0; r < r1; r++) {
    const float* xr = x + (long)r * cols;
    float* yr = y + (long)r * cols;
    float* pr = probs + (long)r * cols;
    float mx;
    float total = tn_ce_row_max_sum(xr, pr, cols, &mx);
    float logtotal = logf(total);
    __m256 vinv = _mm256_set1_ps(1.0f / total);
    __m256 vmx = _mm256_set1_ps(mx);
    __m256 vlogtotal = _mm256_set1_ps(logtotal);
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
      _mm256_storeu_ps(pr + j, _mm256_mul_ps(
        _mm256_loadu_ps(pr + j), vinv));
      _mm256_storeu_ps(yr + j, _mm256_sub_ps(
        _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmx), vlogtotal));
    }
    float inv = 1.0f / total;
    for (; j < cols; j++) {
      pr[j] *= inv;
      yr[j] = (xr[j] - mx) - logtotal;
    }
  }
}
static void tn_logsoftmax_f32_bwd_rows_vec(const float* probs,
    const float* g, float* gx, int r0, int r1, int cols) {
  for (int r = r0; r < r1; r++) {
    const float* pr = probs + (long)r * cols;
    const float* gr = g + (long)r * cols;
    float* gxr = gx + (long)r * cols;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 32 <= cols; j += 32) {
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(gr + j));
      a1 = _mm256_add_ps(a1, _mm256_loadu_ps(gr + j + 8));
      a2 = _mm256_add_ps(a2, _mm256_loadu_ps(gr + j + 16));
      a3 = _mm256_add_ps(a3, _mm256_loadu_ps(gr + j + 24));
    }
    for (; j + 8 <= cols; j += 8)
      a0 = _mm256_add_ps(a0, _mm256_loadu_ps(gr + j));
    float sg = tn_hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                        _mm256_add_ps(a2, a3)));
    for (; j < cols; j++) sg += gr[j];
    __m256 vsg = _mm256_set1_ps(sg);
    j = 0;
    for (; j + 8 <= cols; j += 8)
      _mm256_storeu_ps(gxr + j, _mm256_add_ps(
        _mm256_loadu_ps(gxr + j),
        _mm256_fnmadd_ps(_mm256_loadu_ps(pr + j), vsg,
                         _mm256_loadu_ps(gr + j))));
    for (; j < cols; j++) gxr[j] += gr[j] - pr[j] * sg;
  }
}
#define TN_CE_VEC_FWD(T) \
  if (sizeof(T) == 4) { \
    tn_ce_f32_fwd_rows_vec((const float*)logits, targets, \
      (float*)probs, (float*)row_loss, r0, r1, cols); \
    return; \
  }
#define TN_CE_VEC_BWD(T) \
  if (sizeof(T) == 4) { \
    tn_ce_f32_bwd_rows_vec((const float*)probs, targets, \
      (float*)gx, (float)coef, r0, r1, cols); \
    return; \
  }
#define TN_LS_VEC_FWD(T) \
  if (sizeof(T) == 4) { \
    tn_logsoftmax_f32_fwd_rows_vec((const float*)x, (float*)y, \
      (float*)probs, r0, r1, cols); \
    return; \
  }
#define TN_LS_VEC_BWD(T) \
  if (sizeof(T) == 4) { \
    tn_logsoftmax_f32_bwd_rows_vec((const float*)probs, \
      (const float*)g, (float*)gx, r0, r1, cols); \
    return; \
  }
#else
#define TN_CE_VEC_FWD(T)
#define TN_CE_VEC_BWD(T)
#define TN_LS_VEC_FWD(T)
#define TN_LS_VEC_BWD(T)
#endif
#define TN_CE(T, NAME, EXPROW, LOG) \
typedef struct { \
  const T* logits; const int* targets; T* probs; \
  T* row_loss; T* gx; T coef; \
  int rows, cols, chunk; \
} NAME##_ctx; \
static void NAME##_fwd_rows(const T* logits, const int* targets, \
                            T* probs, T* row_loss, int r0, \
                            int r1, int cols) { \
  TN_CE_VEC_FWD(T) \
  for (int r = r0; r < r1; r++) { \
    const T* lr = logits + (long)r * cols; \
    T* pr = probs + (long)r * cols; \
    T mx = lr[0]; \
    for (int j = 1; j < cols; j++) if (lr[j] > mx) mx = lr[j]; \
    EXPROW(lr, pr, cols, mx); \
    T total = 0; \
    for (int j = 0; j < cols; j++) total += pr[j]; \
    T inv = (T)1 / total; \
    for (int j = 0; j < cols; j++) pr[j] *= inv; \
    row_loss[r] = (mx - lr[targets[r]]) + LOG(total); \
  } \
} \
static void NAME##_bwd_rows(const T* probs, const int* targets, \
                            T* gx, T coef, int r0, int r1, \
                            int cols) { \
  TN_CE_VEC_BWD(T) \
  for (int r = r0; r < r1; r++) { \
    const T* pr = probs + (long)r * cols; \
    T* gr = gx + (long)r * cols; \
    int t = targets[r]; \
    for (int j = 0; j < cols; j++) \
      gr[j] += (pr[j] - (j == t ? (T)1 : (T)0)) * coef; \
  } \
} \
static void NAME##_fwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin < end) \
    NAME##_fwd_rows(c->logits, c->targets, c->probs, \
                    c->row_loss, begin, end, c->cols); \
} \
static void NAME##_bwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin < end) \
    NAME##_bwd_rows(c->probs, c->targets, c->gx, c->coef, \
                    begin, end, c->cols); \
} \
static void NAME##_fwd(const T* logits, const int* targets, \
                       T* probs, T* row_loss, int rows, \
                       int cols) { \
  long long elems = (long long)rows * cols; \
  if (elems < 2097152 || tn_gemm_threads() <= 1 || \
      !tn_ew_threads_ok()) { \
    NAME##_fwd_rows(logits, targets, probs, row_loss, 0, rows, \
                    cols); \
    return; \
  } \
  NAME##_ctx c; \
  c.logits = logits; c.targets = targets; c.probs = probs; \
  c.row_loss = row_loss; c.rows = rows; c.cols = cols; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (rows + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_fwd_task, &c, (rows + c.chunk - 1) / c.chunk, \
            elems); \
} \
static void NAME##_bwd(const T* probs, const int* targets, \
                       T* gx, T coef, int rows, int cols) { \
  long long elems = (long long)rows * cols; \
  if (elems < 2097152 || tn_gemm_threads() <= 1 || \
      !tn_ew_threads_ok()) { \
    NAME##_bwd_rows(probs, targets, gx, coef, 0, rows, cols); \
    return; \
  } \
  NAME##_ctx c; \
  c.probs = probs; c.targets = targets; c.gx = gx; \
  c.coef = coef; c.rows = rows; c.cols = cols; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (rows + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_bwd_task, &c, (rows + c.chunk - 1) / c.chunk, \
            elems); \
}
TN_CE(float, tn_ce_f32, tn_softmax_exp_f32, logf)
TN_CE(double, tn_ce_f64, tn_softmax_exp_f64, log)

/* logSoftmax fundido CPU: um passe por linha (max, exp vetorizado
   via tn_softmax_exp, logsumexp) e backward com probs
   recomputadas do y (exp(y)). A composicao de ops custava
   ~51 cpu_ms num 4096x1024 fwd+bwd. */
#define TN_LOGSOFTMAX(T, NAME, EXPROW, EXP, LOG) \
typedef struct { \
  const T* x; T* y; T* probs; const T* g; T* gx; \
  int rows, cols, chunk; \
} NAME##_ctx; \
static void NAME##_fwd_rows(const T* x, T* y, T* probs, int r0, int r1, \
                            int cols) { \
  TN_LS_VEC_FWD(T) \
  for (int r = r0; r < r1; r++) { \
    const T* xr = x + (long)r * cols; \
    T* yr = y + (long)r * cols; \
    T mx = xr[0]; \
    for (int j = 1; j < cols; j++) if (xr[j] > mx) mx = xr[j]; \
    T* pr = probs + (long)r * cols; \
    EXPROW(xr, pr, cols, mx); \
    T total = 0; \
    for (int j = 0; j < cols; j++) total += pr[j]; \
    T logtotal = LOG(total); \
    T inv = (T)1 / total; \
    for (int j = 0; j < cols; j++) { \
      pr[j] *= inv; \
      yr[j] = (xr[j] - mx) - logtotal; \
    } \
  } \
} \
static void NAME##_bwd_rows(const T* probs, const T* g, T* gx, \
                            int r0, int r1, int cols) { \
  TN_LS_VEC_BWD(T) \
  for (int r = r0; r < r1; r++) { \
    const T* pr = probs + (long)r * cols; \
    const T* gr = g + (long)r * cols; \
    T* gxr = gx + (long)r * cols; \
    T sg = 0; \
    for (int j = 0; j < cols; j++) sg += gr[j]; \
    for (int j = 0; j < cols; j++) \
      gxr[j] += gr[j] - pr[j] * sg; \
  } \
} \
static void NAME##_fwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin < end) \
    NAME##_fwd_rows(c->x, c->y, c->probs, begin, end, c->cols); \
} \
static void NAME##_bwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin < end) \
    NAME##_bwd_rows(c->probs, c->g, c->gx, begin, end, c->cols); \
} \
static void NAME##_fwd(const T* x, T* y, T* probs, int rows, int cols) { \
  long long elems = (long long)rows * cols; \
  if (elems < 2097152 || tn_gemm_threads() <= 1 || \
      !tn_ew_threads_ok()) { \
    NAME##_fwd_rows(x, y, probs, 0, rows, cols); \
    return; \
  } \
  NAME##_ctx c; \
  c.x = x; c.y = y; c.probs = probs; c.rows = rows; c.cols = cols; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (rows + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_fwd_task, &c, (rows + c.chunk - 1) / c.chunk, \
            elems); \
} \
static void NAME##_bwd(const T* probs, const T* g, T* gx, int rows, \
                       int cols) { \
  long long elems = (long long)rows * cols; \
  if (elems < 2097152 || tn_gemm_threads() <= 1 || \
      !tn_ew_threads_ok()) { \
    NAME##_bwd_rows(probs, g, gx, 0, rows, cols); \
    return; \
  } \
  NAME##_ctx c; \
  c.probs = probs; c.g = g; c.gx = gx; c.rows = rows; c.cols = cols; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (rows + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_bwd_task, &c, (rows + c.chunk - 1) / c.chunk, \
            elems); \
}
TN_LOGSOFTMAX(float, tn_logsoftmax_f32, tn_softmax_exp_f32, expf, logf)
TN_LOGSOFTMAX(double, tn_logsoftmax_f64, tn_softmax_exp_f64, exp, log)

#if defined(__AVX2__) && !defined(_MSC_VER)
#include <immintrin.h>
/* Transposta f32 8x8 com shuffles (dst = src^T, matrizes
   rows x cols / cols x rows contiguas). */
static void tn_transpose_f32_avx2(const float* src, float* dst,
                                  int rows, int cols,
                                  int r0, int r1, int c0, int c1) {
  for (int i = r0; i < r1; i += 8) {
    int imax = i + 8 < r1 ? i + 8 : r1;
    for (int j = c0; j < c1; j += 8) {
      int jmax = j + 8 < c1 ? j + 8 : c1;
      if (imax - i == 8 && jmax - j == 8) {
        __m256 r[8];
        for (int k = 0; k < 8; k++)
          r[k] = _mm256_loadu_ps(src + (long)(i + k) * cols + j);
        __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]);
        __m256 t1 = _mm256_unpackhi_ps(r[0], r[1]);
        __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]);
        __m256 t3 = _mm256_unpackhi_ps(r[2], r[3]);
        __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]);
        __m256 t5 = _mm256_unpackhi_ps(r[4], r[5]);
        __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]);
        __m256 t7 = _mm256_unpackhi_ps(r[6], r[7]);
        __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
        __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
        __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
        __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
        __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        _mm256_storeu_ps(dst + (long)j * rows + i,
          _mm256_permute2f128_ps(u0, u4, 0x20));
        _mm256_storeu_ps(dst + (long)(j + 1) * rows + i,
          _mm256_permute2f128_ps(u1, u5, 0x20));
        _mm256_storeu_ps(dst + (long)(j + 2) * rows + i,
          _mm256_permute2f128_ps(u2, u6, 0x20));
        _mm256_storeu_ps(dst + (long)(j + 3) * rows + i,
          _mm256_permute2f128_ps(u3, u7, 0x20));
        _mm256_storeu_ps(dst + (long)(j + 4) * rows + i,
          _mm256_permute2f128_ps(u0, u4, 0x31));
        _mm256_storeu_ps(dst + (long)(j + 5) * rows + i,
          _mm256_permute2f128_ps(u1, u5, 0x31));
        _mm256_storeu_ps(dst + (long)(j + 6) * rows + i,
          _mm256_permute2f128_ps(u2, u6, 0x31));
        _mm256_storeu_ps(dst + (long)(j + 7) * rows + i,
          _mm256_permute2f128_ps(u3, u7, 0x31));
      } else {
        for (int ii = i; ii < imax; ii++)
          for (int jj = j; jj < jmax; jj++)
            dst[(long)jj * rows + ii] =
              src[(long)ii * cols + jj];
      }
    }
  }
}
#endif
#if defined(__AVX2__) && !defined(_MSC_VER)
#define TN_TRANSPOSE_HOOK(T) \
  if (sizeof(T) == 4) { \
    tn_transpose_f32_avx2((const float*)src, (float*)dst, \
                          cols, rows, 0, cols, r0, r1); \
    return; \
  }
#else
#define TN_TRANSPOSE_HOOK(T)
#endif
#if defined(__AVX2__) && !defined(_MSC_VER)
#define TN_COPY3_HOOK(T) \
  if (ndim == 3 && strides[1] == 1 && \
      strides[2] == shape[1] && sizeof(T) == 4) { \
    long inner3 = (long)shape[1] * shape[2]; \
    for (int r = r0; r < r1; r++) \
      tn_transpose_f32_avx2( \
        (const float*)(src + (long)r * strides[0]), \
        (float*)(dst + (long)r * inner3), \
        shape[2], shape[1], 0, shape[2], 0, shape[1]); \
    return; \
  }
#define TN_COPY4_HOOK(T) \
  if (ndim == 4 && strides[1] == 1 && \
      strides[3] == shape[1] && \
      strides[2] == shape[1] * shape[3] && \
      strides[0] == shape[1] * shape[2] * shape[3] && \
      sizeof(T) == 4) { \
    /* NHWC -> NCHW: por imagem, transposta [H*W, C] -> [C, H*W] \
       (generico com div/mod por elemento custava 3,6 ms num \
       8x64x32x32 local) */ \
    long hw = (long)shape[2] * shape[3]; \
    for (int r = r0; r < r1; r++) \
      tn_transpose_f32_avx2( \
        (const float*)(src + (long)r * strides[0]), \
        (float*)(dst + (long)r * shape[1] * hw), \
        (int)hw, shape[1], 0, (int)hw, 0, shape[1]); \
    return; \
  }
#else
#define TN_COPY3_HOOK(T)
#define TN_COPY4_HOOK(T)
#endif
/* Copia strided (contiguous/data): transposta 2D em blocos 32x32
   (o caminho Nim recursivo custava ~4,8 cpu_ms numa transposta
   1024x1024) e generico ate 4 dims com memcpy na ultima dim
   contigua. Threads por faixa de linhas acima de 2M elementos. */
#define TN_COPY(T, NAME) \
typedef struct { \
  const T* src; T* dst; int shape[4]; int strides[4]; \
  int ndim, chunk; \
} NAME##_ctx; \
static void NAME##_rows(const T* src, T* dst, const int* shape, \
                        const int* strides, int ndim, \
                        int r0, int r1) { \
  if (ndim == 2 && strides[0] == 1 && strides[1] == shape[0]) { \
    /* transposta pura: dst[i*cols+j] = src[j*rows+i] */ \
    int rows = shape[0], cols = shape[1]; \
    TN_TRANSPOSE_HOOK(T) \
    for (int i0 = r0; i0 < r1; i0 += 32) { \
      int imax = i0 + 32 < r1 ? i0 + 32 : r1; \
      for (int j0 = 0; j0 < cols; j0 += 32) { \
        int jmax = j0 + 32 < cols ? j0 + 32 : cols; \
        for (int i = i0; i < imax; i++) \
          for (int j = j0; j < jmax; j++) \
            dst[(long)i * cols + j] = src[(long)j * rows + i]; \
      } \
    } \
    return; \
  } \
  TN_COPY3_HOOK(T) \
  TN_COPY4_HOOK(T) \
  /* generico: achata dims externas, ultima dim com stride */ \
  long inner = 1; \
  for (int d = 1; d < ndim; d++) inner *= shape[d]; \
  int last = shape[ndim - 1]; \
  int lastStride = strides[ndim - 1]; \
  for (int r = r0; r < r1; r++) { \
    long srcOff = (long)r * strides[0]; \
    T* drow = dst + (long)r * inner; \
    if (ndim == 2) { \
      if (lastStride == 1) \
        memcpy(drow, src + srcOff, sizeof(T) * last); \
      else \
        for (int j = 0; j < last; j++) \
          drow[j] = src[srcOff + (long)j * lastStride]; \
    } else { \
      /* 3/4 dims: indices da faixa interna */ \
      for (long idx = 0; idx < inner; idx++) { \
        long tmp = idx; \
        long off = srcOff; \
        for (int d = ndim - 1; d >= 1; d--) { \
          int coord = (int)(tmp % shape[d]); \
          tmp /= shape[d]; \
          off += (long)coord * strides[d]; \
        } \
        drow[idx] = src[off]; \
      } \
    } \
  } \
} \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->shape[0] ? begin + c->chunk \
                                           : c->shape[0]; \
  if (begin < end) \
    NAME##_rows(c->src, c->dst, c->shape, c->strides, c->ndim, \
                begin, end); \
} \
static void NAME(const T* src, T* dst, const int* shape, \
                 const int* strides, int ndim, long long numel) { \
  if (ndim < 1) { dst[0] = src[0]; return; } \
  if (numel < 262144 || tn_gemm_threads() <= 1 || \
      !tn_ew_threads_ok()) { \
    NAME##_rows(src, dst, shape, strides, ndim, 0, shape[0]); \
    return; \
  } \
  NAME##_ctx c; \
  c.src = src; c.dst = dst; c.ndim = ndim; \
  for (int d = 0; d < 4; d++) { \
    c.shape[d] = d < ndim ? shape[d] : 1; \
    c.strides[d] = d < ndim ? strides[d] : 0; \
  } \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (shape[0] + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_task, &c, (shape[0] + c.chunk - 1) / c.chunk, \
            numel); \
}
TN_COPY(float, tn_copy_strided_f32)
TN_COPY(double, tn_copy_strided_f64)
""".}

proc tnBinF32(op, mode: cint, a, b, o: ptr UncheckedArray[float32],
              n, modv: cint) {.importc: "tn_bin_f32_par", nodecl.}
proc tnBinF64(op, mode: cint, a, b, o: ptr UncheckedArray[float64],
              n, modv: cint) {.importc: "tn_bin_f64_par", nodecl.}
proc tnBinBwdF32(op, mode: cint, a, b, g, ga, gb: ptr UncheckedArray[float32],
                 n, modv, doA, doB, owA, owB: cint)
  {.importc: "tn_bin_bwd_f32_par", nodecl.}
proc tnBinBwdF64(op, mode: cint, a, b, g, ga, gb: ptr UncheckedArray[float64],
                 n, modv, doA, doB, owA, owB: cint)
  {.importc: "tn_bin_bwd_f64_par", nodecl.}
proc tnUnaryF32(op: cint, a, o: ptr UncheckedArray[float32], n: cint,
                s: float32) {.importc: "tn_unary_f32_par", nodecl.}
proc tnUnaryF64(op: cint, a, o: ptr UncheckedArray[float64], n: cint,
                s: float64) {.importc: "tn_unary_f64_par", nodecl.}
proc tnUnaryBwdF32(op: cint, a, g, ga: ptr UncheckedArray[float32],
                   n: cint, s: float32, ow: cint)
  {.importc: "tn_unary_f32_bwd_par", nodecl.}
proc tnUnaryBwdF64(op: cint, a, g, ga: ptr UncheckedArray[float64],
                   n: cint, s: float64, ow: cint)
  {.importc: "tn_unary_f64_bwd_par", nodecl.}
proc tnSoftmaxF32(a, o: ptr UncheckedArray[float32], rows, last: cint)
  {.importc: "tn_softmax_f32_par", nodecl.}
proc tnSoftmaxF64(a, o: ptr UncheckedArray[float64], rows, last: cint)
  {.importc: "tn_softmax_f64_par", nodecl.}
proc tnSoftmaxBwdF32(o, g, ga: ptr UncheckedArray[float32],
                     rows, last: cint)
  {.importc: "tn_softmax_f32_bwd_par", nodecl.}
proc tnSoftmaxBwdF64(o, g, ga: ptr UncheckedArray[float64],
                     rows, last: cint)
  {.importc: "tn_softmax_f64_bwd_par", nodecl.}

proc binKernel[T](op, mode: int, a, b, o: ptr UncheckedArray[T],
                  n, modv: int) =
  when T is float32:
    tnBinF32(op.cint, mode.cint, a, b, o, n.cint, modv.cint)
  else:
    tnBinF64(op.cint, mode.cint, a, b, o, n.cint, modv.cint)

proc binBwdKernel[T](op, mode: int, a, b, g, ga, gb: ptr UncheckedArray[T],
                     n, modv: int, doA, doB: bool,
                     owA = false, owB = false) =
  when T is float32:
    tnBinBwdF32(op.cint, mode.cint, a, b, g, ga, gb, n.cint, modv.cint,
                doA.cint, doB.cint, owA.cint, owB.cint)
  else:
    tnBinBwdF64(op.cint, mode.cint, a, b, g, ga, gb, n.cint, modv.cint,
                doA.cint, doB.cint, owA.cint, owB.cint)

proc unaryKernel[T](op: int, a, o: ptr UncheckedArray[T], n: int,
                    s: T) =
  when T is float32:
    tnUnaryF32(op.cint, a, o, n.cint, s)
  else:
    tnUnaryF64(op.cint, a, o, n.cint, s)

proc unaryBwdKernel[T](op: int, a, g, ga: ptr UncheckedArray[T],
                       n: int, s: T, ow = false) =
  when T is float32:
    tnUnaryBwdF32(op.cint, a, g, ga, n.cint, s, ow.cint)
  else:
    tnUnaryBwdF64(op.cint, a, g, ga, n.cint, s, ow.cint)

proc softmaxKernel[T](a, o: ptr UncheckedArray[T], rows, last: int) =
  when T is float32:
    tnSoftmaxF32(a, o, rows.cint, last.cint)
  else:
    tnSoftmaxF64(a, o, rows.cint, last.cint)

proc softmaxBwdKernel[T](o, g, ga: ptr UncheckedArray[T],
                         rows, last: int) =
  when T is float32:
    tnSoftmaxBwdF32(o, g, ga, rows.cint, last.cint)
  else:
    tnSoftmaxBwdF64(o, g, ga, rows.cint, last.cint)

# kernels de redução (tn_red_f32/f64_* no emit acima)
proc tnSumAllF32(a: ptr UncheckedArray[float32], n: cint,
                 scale: float32): float32
  {.importc: "tn_red_f32_sum_all", nodecl.}
proc tnSumAllF64(a: ptr UncheckedArray[float64], n: cint,
                 scale: float64): float64
  {.importc: "tn_red_f64_sum_all", nodecl.}
proc tnSumLastF32(a, o: ptr UncheckedArray[float32], rows, last: cint,
                  scale: float32)
  {.importc: "tn_red_f32_sum_last_par", nodecl.}
proc tnSumLastF64(a, o: ptr UncheckedArray[float64], rows, last: cint,
                  scale: float64)
  {.importc: "tn_red_f64_sum_last_par", nodecl.}
proc tnSumFirstF32(a, o: ptr UncheckedArray[float32], rows, cols: cint,
                   scale: float32)
  {.importc: "tn_red_f32_sum_first", nodecl.}
proc tnSumFirstF64(a, o: ptr UncheckedArray[float64], rows, cols: cint,
                   scale: float64)
  {.importc: "tn_red_f64_sum_first", nodecl.}
proc tnAddScalarF32(ga: ptr UncheckedArray[float32], n: cint, v: float32)
  {.importc: "tn_red_f32_add_scalar", nodecl.}
proc tnAddScalarF64(ga: ptr UncheckedArray[float64], n: cint, v: float64)
  {.importc: "tn_red_f64_add_scalar", nodecl.}
proc tnFillScalarF32(ga: ptr UncheckedArray[float32], n: cint, v: float32)
  {.importc: "tn_red_f32_fill_scalar", nodecl.}
proc tnFillScalarF64(ga: ptr UncheckedArray[float64], n: cint, v: float64)
  {.importc: "tn_red_f64_fill_scalar", nodecl.}
proc tnBcastLastBwdF32(g, ga: ptr UncheckedArray[float32],
                       rows, last: cint, scale: float32)
  {.importc: "tn_red_f32_bcast_last_bwd", nodecl.}
proc tnBcastLastBwdF64(g, ga: ptr UncheckedArray[float64],
                       rows, last: cint, scale: float64)
  {.importc: "tn_red_f64_bcast_last_bwd", nodecl.}
proc tnBcastFirstBwdF32(g, ga: ptr UncheckedArray[float32],
                        rows, cols: cint, scale: float32)
  {.importc: "tn_red_f32_bcast_first_bwd", nodecl.}
proc tnBcastFirstBwdF64(g, ga: ptr UncheckedArray[float64],
                        rows, cols: cint, scale: float64)
  {.importc: "tn_red_f64_bcast_first_bwd", nodecl.}
proc tnMaxLastF32(a, o: ptr UncheckedArray[float32],
                  arg: ptr UncheckedArray[cint], rows, last: cint)
  {.importc: "tn_red_f32_max_last", nodecl.}
proc tnMaxLastF64(a, o: ptr UncheckedArray[float64],
                  arg: ptr UncheckedArray[cint], rows, last: cint)
  {.importc: "tn_red_f64_max_last", nodecl.}
proc tnMaxFirstF32(a, o: ptr UncheckedArray[float32],
                   arg: ptr UncheckedArray[cint], rows, cols: cint)
  {.importc: "tn_red_f32_max_first", nodecl.}
proc tnMaxFirstF64(a, o: ptr UncheckedArray[float64],
                   arg: ptr UncheckedArray[cint], rows, cols: cint)
  {.importc: "tn_red_f64_max_first", nodecl.}

proc sumAllKernel[T](a: ptr UncheckedArray[T], n: int, scale: T): T =
  when T is float32: tnSumAllF32(a, n.cint, scale)
  else: tnSumAllF64(a, n.cint, scale)

proc sumLastKernel[T](a, o: ptr UncheckedArray[T], rows, last: int,
                      scale: T) =
  when T is float32:
    tnSumLastF32(a, o, rows.cint, last.cint, scale)
  else:
    tnSumLastF64(a, o, rows.cint, last.cint, scale)

proc sumFirstKernel[T](a, o: ptr UncheckedArray[T], rows, cols: int,
                       scale: T) =
  when T is float32:
    tnSumFirstF32(a, o, rows.cint, cols.cint, scale)
  else:
    tnSumFirstF64(a, o, rows.cint, cols.cint, scale)

proc addScalarKernel[T](ga: ptr UncheckedArray[T], n: int, v: T,
                        overwrite = false) =
  ## overwrite = grad sabidamente zerado: escreve sem ler.
  if overwrite:
    when T is float32: tnFillScalarF32(ga, n.cint, v)
    else: tnFillScalarF64(ga, n.cint, v)
  else:
    when T is float32: tnAddScalarF32(ga, n.cint, v)
    else: tnAddScalarF64(ga, n.cint, v)

proc bcastLastBwdKernel[T](g, ga: ptr UncheckedArray[T], rows, last: int,
                           scale: T) =
  when T is float32:
    tnBcastLastBwdF32(g, ga, rows.cint, last.cint, scale)
  else:
    tnBcastLastBwdF64(g, ga, rows.cint, last.cint, scale)

proc bcastFirstBwdKernel[T](g, ga: ptr UncheckedArray[T], rows, cols: int,
                            scale: T) =
  when T is float32:
    tnBcastFirstBwdF32(g, ga, rows.cint, cols.cint, scale)
  else:
    tnBcastFirstBwdF64(g, ga, rows.cint, cols.cint, scale)

proc maxLastKernel[T](a, o: ptr UncheckedArray[T],
                      arg: ptr UncheckedArray[cint], rows, last: int) =
  when T is float32:
    tnMaxLastF32(a, o, arg, rows.cint, last.cint)
  else:
    tnMaxLastF64(a, o, arg, rows.cint, last.cint)

proc maxFirstKernel[T](a, o: ptr UncheckedArray[T],
                       arg: ptr UncheckedArray[cint], rows, cols: int) =
  when T is float32:
    tnMaxFirstF32(a, o, arg, rows.cint, cols.cint)
  else:
    tnMaxFirstF64(a, o, arg, rows.cint, cols.cint)

proc tnMaxLastValF32(a, o: ptr UncheckedArray[float32], rows, last: cint)
  {.importc: "tn_red_f32_max_last_val_par", nodecl.}
proc tnMaxLastValF64(a, o: ptr UncheckedArray[float64], rows, last: cint)
  {.importc: "tn_red_f64_max_last_val_par", nodecl.}
proc tnMaxFirstValF32(a, o: ptr UncheckedArray[float32], rows, cols: cint)
  {.importc: "tn_red_f32_max_first_val", nodecl.}
proc tnMaxFirstValF64(a, o: ptr UncheckedArray[float64], rows, cols: cint)
  {.importc: "tn_red_f64_max_first_val", nodecl.}

proc maxLastValKernel[T](a, o: ptr UncheckedArray[T], rows, last: int) =
  when T is float32: tnMaxLastValF32(a, o, rows.cint, last.cint)
  else: tnMaxLastValF64(a, o, rows.cint, last.cint)

proc maxFirstValKernel[T](a, o: ptr UncheckedArray[T], rows, cols: int) =
  when T is float32: tnMaxFirstValF32(a, o, rows.cint, cols.cint)
  else: tnMaxFirstValF64(a, o, rows.cint, cols.cint)

proc unary[T](a: Tensor[T], f, df: proc (x: T): T): Tensor[T] =
  doAssert a.device == devCpu,
    "clamp ainda não tem kernel CUDA"
  var data = newSeqUninit[T](a.numel)
  for i in 0 ..< data.len:
    data[i] = f(a.getFlat(i))
  result = fromData(a.shape, data, a.requiresGrad)
  attachGraph(result, [a]):
    for i in 0 ..< outT.grad.len:
      a.grad[i] += outT.grad[i] * df(a.getFlat(i))


proc unaryOp[T](a: Tensor[T], op: int, scalar = 0.0): Tensor[T] =
  let src = if a.isContiguous: a else: contiguous(a)
  if src.device == devCuda:
    let outDev = cudabackend.devAlloc[T](src.numel)
    cudabackend.tnCudaUnary(op.cint, devPtr(src), outDev,
                            src.numel.cint, T(scalar))
    result = fromDevData[T](src.shape, outDev, src.requiresGrad)
    attachGraph(result, [src]):
      if src.requiresGrad and src.numel > 0:
        cudabackend.tnCudaUnaryBwd(op.cint, devPtr(src),
                                   ensureGradDev(outT),
                                   ensureGradDev(src),
                                   src.numel.cint, T(scalar))
    return result
  var data = newSeqUninit[T](src.numel)
  if src.numel > 0:
    unaryKernel(op, src.dataPtr,
                cast[ptr UncheckedArray[T]](addr data[0]),
                src.numel, T(scalar))
  result = fromData(src.shape, data, src.requiresGrad)
  attachGraph(result, [src]):
    if src.requiresGrad and src.numel > 0:
      unaryBwdKernel(op, src.dataPtr,
                     gradAddr(outT),
                     gradAddr(src),
                     src.numel, T(scalar), src.gradIsZero)

proc relu*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 0)

proc gelu*[T](a: Tensor[T]): Tensor[T] =
  ## Aproximação tanh do GELU, como `F.gelu(..., approximate='tanh')`.
  unaryOp(a, 1)

proc tanh*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 2)

proc sigmoid*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 3)

proc silu*[T](a: Tensor[T]): Tensor[T] =
  ## x * sigmoid(x) num kernel só (bloco LLM/SwiGLU), como F.silu.
  unaryOp(a, 12)

proc exp*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 4)

proc log*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 5)

proc sqrt*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 6)

proc abs*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 7)

proc neg*[T](a: Tensor[T]): Tensor[T] = unaryOp(a, 8)

proc `-`*[T](a: Tensor[T]): Tensor[T] = neg(a)

proc pow*[T](a: Tensor[T], exponent: float64): Tensor[T] =
  ## Kernel unário 11 (powf/pow com threads), CPU e CUDA.
  ## Expoentes comuns viram ops baratas (powf é caro).
  if exponent == 2.0: return a * a
  if exponent == 3.0: return a * a * a
  if exponent == 1.0: return a
  if exponent == 0.5: return sqrt(a)
  unaryOp(a, 11, exponent)

proc clamp*[T](a: Tensor[T], lo, hi: float64): Tensor[T] =
  if a.device == devCuda:
    return unary(a, proc (x: T): T = min(max(x, T(lo)), T(hi)),
                 proc (x: T): T =
                   (if x > T(lo) and x < T(hi): T(1) else: T(0)))
  unaryOp(unaryOp(a, 13, lo), 14, hi)

# Fusão elementwise gerada em tempo de compilação (caminho próprio
# do Nim): o template recebe a expressão e gera UM laço especializado
# na forma/dtype da chamada — sem grafo, sem dispatch em runtime,
# sem tensor intermediário nem alocação extra, que é o que o eager
# (nosso e o do PyTorch) paga por op. A expressão usa x (e y, z)
# como o elemento de cada entrada:
#   let y = fused3(a, b, c, x * y + z)      # a*b+c num passe só
#   let r = fused2(a, b, max(x + y, T(0)))  # relu(a+b)
# Limites declarados: CPU, mesmo shape, contíguo, SEM gradiente
# (inferência; com gradiente use as ops normais). A expressão é
# código Nim comum: pode chamar math.tanh etc. (escalar; para
# transcendentais grandes o libmvec das ops unárias pode vencer —
# medido no bench).
template fused1*[T](a: Tensor[T], expr: untyped): Tensor[T] =
  block:
    doAssert a.device == devCpu and a.isContiguous and
             not a.requiresGrad,
      "fused1: CPU contíguo sem gradiente"
    let outT = empty[T](a.shape)
    let pa = a.dataPtr
    let po = outT.dataPtr
    for i in 0 ..< a.numel:
      let x {.inject.} = pa[i]
      po[i] = T(expr)
    outT

template fused2*[T](a, b: Tensor[T], expr: untyped): Tensor[T] =
  block:
    doAssert a.device == devCpu and a.isContiguous and
             b.isContiguous and a.shape == b.shape and
             not a.requiresGrad and not b.requiresGrad,
      "fused2: CPU contíguo, mesmo shape, sem gradiente"
    let outT = empty[T](a.shape)
    let pa = a.dataPtr
    let pb = b.dataPtr
    let po = outT.dataPtr
    for i in 0 ..< a.numel:
      let x {.inject.} = pa[i]
      let y {.inject.} = pb[i]
      po[i] = T(expr)
    outT

template fused3*[T](a, b, c: Tensor[T], expr: untyped): Tensor[T] =
  block:
    doAssert a.device == devCpu and a.isContiguous and
             b.isContiguous and c.isContiguous and
             a.shape == b.shape and a.shape == c.shape and
             not a.requiresGrad and not b.requiresGrad and
             not c.requiresGrad,
      "fused3: CPU contíguo, mesmo shape, sem gradiente"
    let outT = empty[T](a.shape)
    let pa = a.dataPtr
    let pb = b.dataPtr
    let pc = c.dataPtr
    let po = outT.dataPtr
    for i in 0 ..< a.numel:
      let x {.inject.} = pa[i]
      let y {.inject.} = pb[i]
      let z {.inject.} = pc[i]
      po[i] = T(expr)
    outT

proc binary[T](a, b: Tensor[T], f, da, db: proc (x, y: T): T,
               op = -1): Tensor[T] =
  if a.device == devCpu and b.device == devCpu and
     (not a.isContiguous or not b.isContiguous):
    # view não-contígua caía no caminho genérico escalar
    # (transpose 1024x1024 y*y: ~195 cpu_ms); materializa via
    # contiguous (kernel AVX2) e o grafo acompanha.
    return binary(contiguous(a), contiguous(b), f, da, db, op)
  let outShape = broadcastShape(a.shape, b.shape)
  var data = newSeqUninit[T](numel(outShape))
  let sameShape = a.shape == b.shape
  # caminho rápido: um lado é sufixo do shape de saída (bias [n],
  # máscara [T,T] sobre [B,nh,T,T]...) ou linha [1,n]
  let lastDim = if outShape.len > 0: outShape[^1] else: 1
  proc suffixMod(t: Tensor[T], otherShape: seq[int]): int =
    if otherShape != outShape: return 0
    if t.ndim <= outShape.len and
       outShape[outShape.len - t.ndim .. ^1] == t.shape:
      return t.numel
    if t.numel == lastDim and (t.ndim == 1 or t.shape == @[1, lastDim]):
      return lastDim
    0
  let aMod = suffixMod(a, b.shape)
  let bMod = suffixMod(b, a.shape)
  if op >= 0 and data.len > 0 and
     (a.device == devCuda or b.device == devCuda or
      (a.isContiguous and b.isContiguous)):
    var mode = -1
    var modv = 1
    if sameShape:
      mode = 0
    elif bMod > 0 and a.shape == outShape:
      mode = 1; modv = bMod
    elif aMod > 0 and b.shape == outShape:
      mode = 2; modv = aMod
    elif a.shape == outShape and b.ndim == outShape.len and
         b.shape[^1] == 1 and b.shape[0 ..< b.ndim - 1] ==
           outShape[0 ..< outShape.len - 1]:
      mode = 3; modv = lastDim
    elif b.shape == outShape and a.ndim == outShape.len and
         a.shape[^1] == 1 and a.shape[0 ..< a.ndim - 1] ==
           outShape[0 ..< outShape.len - 1]:
      mode = 4; modv = lastDim
    if mode >= 0 and (a.device == devCuda or b.device == devCuda):
      doAssert a.device == devCuda and b.device == devCuda,
        "binary entre CPU e CUDA: mova os dois para o mesmo device"
      let ac = contiguous(a)
      let bc = contiguous(b)
      let outDev = cudabackend.devAlloc[T](data.len)
      cudabackend.tnCudaBinary(op.cint, mode.cint, devPtr(ac),
                               devPtr(bc), outDev, data.len.cint,
                               modv.cint)
      result = fromDevData[T](outShape, outDev,
                           a.requiresGrad or b.requiresGrad)
      attachGraph(result, [ac, bc]):
        cudabackend.tnCudaBinaryBwd(
          op.cint, mode.cint, devPtr(ac), devPtr(bc),
          ensureGradDev(outT),
          if ac.requiresGrad: ensureGradDev(ac) else: nil,
          if bc.requiresGrad: ensureGradDev(bc) else: nil,
          data.len.cint, modv.cint, ac.requiresGrad.cint,
          bc.requiresGrad.cint)
      return result
    if mode >= 0:
      binKernel(op, mode, a.dataPtr, b.dataPtr,
                cast[ptr UncheckedArray[T]](addr data[0]),
                data.len, modv)
      result = fromData(outShape, data,
                        a.requiresGrad or b.requiresGrad)
      attachGraph(result, [a, b]):
        # a == b (ex.: x*x): ga e gb são o mesmo buffer; o kernel
        # assume restrict, então acumula em duas passadas.
        let gp = gradAddr(outT)
        let gap = gradAddr(a)
        let gbp = gradAddr(b)
        # grad zerado conhecido: escreve sem ler/acumular. Só no
        # lado de tamanho cheio (broadcast acumula dentro do kernel).
        let owA = a.gradIsZero and mode in {0, 1, 3}
        let owB = b.gradIsZero and mode in {0, 2, 4}
        if cast[pointer](a) == cast[pointer](b):
          binBwdKernel(op, mode, a.dataPtr, b.dataPtr, gp, gap, gbp,
                       data.len, modv, a.requiresGrad, false,
                       owA, false)
          binBwdKernel(op, mode, a.dataPtr, b.dataPtr, gp, gap, gbp,
                       data.len, modv, false, b.requiresGrad)
        else:
          binBwdKernel(op, mode, a.dataPtr, b.dataPtr, gp, gap, gbp,
                       data.len, modv, a.requiresGrad, b.requiresGrad,
                       owA, owB)
      return result
  doAssert a.device == devCpu and b.device == devCpu,
    "broadcast CUDA: só mesmo shape, bias (sufixo) ou escalar por linha"
  proc aIndex(flat: int): int =
    if sameShape or bMod > 0: flat
    elif aMod > 0: flat mod aMod
    else: broadcastFlat(flat, outShape, a.shape)
  proc bIndex(flat: int): int =
    if sameShape or aMod > 0: flat
    elif bMod > 0: flat mod bMod
    else: broadcastFlat(flat, outShape, b.shape)
  for flat in 0 ..< data.len:
    data[flat] = f(a.getFlat(aIndex(flat)), b.getFlat(bIndex(flat)))
  result = fromData(outShape, data, a.requiresGrad or b.requiresGrad)
  attachGraph(result, [a, b]):
    for flat in 0 ..< outT.grad.len:
      let g = outT.grad[flat]
      if g == T(0): continue
      let ai = aIndex(flat)
      let bi = bIndex(flat)
      if a.requiresGrad:
        a.grad[ai] += g * da(a.getFlat(ai), b.getFlat(bi))
      if b.requiresGrad:
        b.grad[bi] += g * db(a.getFlat(ai), b.getFlat(bi))

proc `+`*[T](a, b: Tensor[T]): Tensor[T] =
  binary(a, b, proc (x, y: T): T = x + y,
               proc (x, y: T): T = T(1),
               proc (x, y: T): T = T(1), op = 0)

proc `-`*[T](a, b: Tensor[T]): Tensor[T] =
  binary(a, b, proc (x, y: T): T = x - y,
               proc (x, y: T): T = T(1),
               proc (x, y: T): T = T(-1), op = 1)

proc `*`*[T](a, b: Tensor[T]): Tensor[T] =
  ## Elementwise, como no PyTorch (matmul é `matmul`).
  binary(a, b, proc (x, y: T): T = x * y,
               proc (x, y: T): T = y,
               proc (x, y: T): T = x, op = 2)

proc `/`*[T](a, b: Tensor[T]): Tensor[T] =
  binary(a, b, proc (x, y: T): T = x / y,
               proc (x, y: T): T = T(1) / y,
               proc (x, y: T): T = -x / (y * y), op = 3)

# ops com escalar
proc `+`*[T](a: Tensor[T], s: float64): Tensor[T] = unaryOp(a, 9, s)
proc `+`*[T](s: float64, a: Tensor[T]): Tensor[T] = a + s
proc `-`*[T](a: Tensor[T], s: float64): Tensor[T] = a + (-s)
proc `*`*[T](a: Tensor[T], s: float64): Tensor[T] = unaryOp(a, 10, s)
proc `*`*[T](s: float64, a: Tensor[T]): Tensor[T] = a * s
proc `/`*[T](a: Tensor[T], s: float64): Tensor[T] = a * (1.0 / s)

# --------------------------------------------------------------- reduções

proc reduce[T](a: Tensor[T], dim: int, keepdim: bool,
               scale: float64): Tensor[T] =
  ## Soma (scale=1) ou média (scale=1/n) em `dim`; dim=-999 reduz tudo.
  if a.device == devCpu and not a.isContiguous:
    return reduce(contiguous(a), dim, keepdim, scale)
  if a.device == devCuda:
    let src = contiguous(a)
    if dim == -999:
      var outShape: seq[int]
      if keepdim:
        for _ in src.shape: outShape.add 1
      let outDev = cudabackend.devAlloc[T](1)
      cudabackend.tnCudaReduceAll(devPtr(src), outDev, src.numel.cint,
                                  T(scale))
      result = fromDevData[T](outShape, outDev, src.requiresGrad)
      attachGraph(result, [src]):
        if src.requiresGrad:
          cudabackend.tnCudaBroadcastGradAll(ensureGradDev(outT),
                                             ensureGradDev(src),
                                             src.numel.cint,
                                             T(scale))
      return result
    doAssert normalizeDim(dim, src.ndim) == src.ndim - 1,
      "reduce CUDA v1: só última dim ou total"
    let last = src.shape[^1]
    let rows = src.numel div last
    var outShape = src.shape[0 ..< src.ndim - 1]
    if keepdim: outShape.add 1
    let outDev = cudabackend.devAlloc[T](rows)
    cudabackend.tnCudaReduceLast(devPtr(src), outDev, rows.cint,
                                 last.cint, T(scale))
    result = fromDevData[T](outShape, outDev, src.requiresGrad)
    attachGraph(result, [src]):
      if src.requiresGrad:
        cudabackend.tnCudaBroadcastGradLast(ensureGradDev(outT),
                                            ensureGradDev(src),
                                            rows.cint, last.cint,
                                            T(scale))
    return result
  if dim == -999 and a.isContiguous:
    # caminho rápido redução total: loop direto, sem mapa de índices
    var outShape: seq[int]
    if keepdim:
      for _ in a.shape: outShape.add 1
    let ap = a.dataPtr
    var total: T
    if a.numel >= 8192:
      # acumuladores vetoriais: ordem de soma muda (declarado)
      total = sumAllKernel(ap, a.numel, T(scale))
    else:
      var s0, s1, s2, s3 = T(0)
      var i = 0
      while i + 3 < a.numel:
        s0 += ap[i]; s1 += ap[i + 1]; s2 += ap[i + 2]; s3 += ap[i + 3]
        i += 4
      while i < a.numel:
        s0 += ap[i]; i += 1
      total = ((s0 + s1) + (s2 + s3)) * T(scale)
    result = fromData(outShape, @[total], a.requiresGrad)
    attachGraph(result, [a]):
      if a.requiresGrad and a.numel > 0:
        addScalarKernel(
          gradAddr(a), a.numel,
          outT.grad[0] * T(scale), a.gradIsZero)
    return result
  if dim != -999 and a.ndim > 0 and
     normalizeDim(dim, a.ndim) == a.ndim - 1 and a.isContiguous:
    # caminho rápido última dim (LayerNorm, softmax adjacente...)
    let last = a.shape[^1]
    let rows = a.numel div last
    var outShape = a.shape[0 ..< a.ndim - 1]
    if keepdim: outShape.add 1
    var data = newSeqUninit[T](rows)
    let ap = a.dataPtr
    if last >= 32:
      sumLastKernel(ap, cast[ptr UncheckedArray[T]](addr data[0]),
                    rows, last, T(scale))
    else:
      # linha curta: soma sequencial, mesma ordem de antes
      for r in 0 ..< rows:
        var s = T(0)
        for j in 0 ..< last:
          s += ap[r * last + j]
        data[r] = s * T(scale)
    result = fromData(outShape, data, a.requiresGrad)
    attachGraph(result, [a]):
      if a.requiresGrad and a.numel > 0:
        bcastLastBwdKernel(
          gradAddr(outT),
          gradAddr(a),
          rows, last, T(scale))
    return result
  if dim != -999 and a.ndim > 1 and
     normalizeDim(dim, a.ndim) == 0 and a.isContiguous:
    # caminho rápido primeira dim: soma linhas inteiras (vetoriza;
    # por saída a ordem é a das linhas, como no caminho genérico)
    let rows = a.shape[0]
    let cols = a.numel div rows
    var outShape = a.shape[1 .. ^1]
    if keepdim: outShape.insert(1, 0)
    var data = newSeqUninit[T](cols)
    sumFirstKernel(a.dataPtr,
                   cast[ptr UncheckedArray[T]](addr data[0]),
                   rows, cols, T(scale))
    result = fromData(outShape, data, a.requiresGrad)
    attachGraph(result, [a]):
      if a.requiresGrad and a.numel > 0:
        bcastFirstBwdKernel(
          gradAddr(outT),
          gradAddr(a),
          rows, cols, T(scale))
    return result
  var outShape: seq[int]
  var n = 1
  if dim == -999:
    n = a.numel
    if keepdim:
      for _ in a.shape: outShape.add 1
  else:
    let nd = normalizeDim(dim, a.ndim)
    n = a.shape[nd]
    for i, d in a.shape:
      if i == nd:
        if keepdim: outShape.add 1
      else:
        outShape.add d
  var data = newSeq[T](numel(outShape))
  # mapa entrada -> saída, reusado no forward e no backward
  var indexMap = newSeq[int](a.numel)
  for flat in 0 ..< a.numel:
    if dim == -999:
      indexMap[flat] = 0
    else:
      let nd = normalizeDim(dim, a.ndim)
      var idx = unravel(flat, a.shape)
      if keepdim:
        idx[nd] = 0
        indexMap[flat] = ravel(idx, outShape)
      else:
        idx.delete(nd)
        indexMap[flat] = ravel(idx, outShape)
    data[indexMap[flat]] += a.getFlat(flat) * T(scale)
  result = fromData(outShape, data, a.requiresGrad)
  attachGraph(result, [a]):
    for flat in 0 ..< a.numel:
      a.grad[flat] += outT.grad[indexMap[flat]] * T(scale)

proc sum*[T](a: Tensor[T], dim = -999, keepdim = false): Tensor[T] =
  reduce(a, dim, keepdim, 1.0)

proc mean*[T](a: Tensor[T], dim = -999, keepdim = false): Tensor[T] =
  let n = if dim == -999: a.numel
          else: a.shape[normalizeDim(dim, a.ndim)]
  reduce(a, dim, keepdim, 1.0 / n.float64)

proc max*[T](a: Tensor[T], dim: int, keepdim = false): Tensor[T] =
  doAssert a.device == devCpu, "max é CPU na v1"
  let nd = normalizeDim(dim, a.ndim)
  var outShape: seq[int]
  for i, d in a.shape:
    if i == nd:
      if keepdim: outShape.add 1
    else:
      outShape.add d
  var data = newSeqUninit[T](numel(outShape))
  var argmaxFlat = if a.requiresGrad: newSeq[int](numel(outShape))
                   else: newSeq[int]()
  if a.isContiguous and a.numel > 0 and nd == a.ndim - 1:
    # última dim: linhas contíguas, sem unravel por elemento
    let last = a.shape[^1]
    let rows = a.numel div last
    if a.requiresGrad:
      var arg = newSeqUninit[cint](rows)
      maxLastKernel(a.dataPtr,
                    cast[ptr UncheckedArray[T]](addr data[0]),
                    cast[ptr UncheckedArray[cint]](addr arg[0]),
                    rows, last)
      for r in 0 ..< rows:
        argmaxFlat[r] = r * last + int(arg[r])
    else:
      maxLastValKernel(a.dataPtr,
                       cast[ptr UncheckedArray[T]](addr data[0]),
                       rows, last)
  elif a.isContiguous and a.numel > 0 and nd == 0 and a.ndim > 1:
    let rows = a.shape[0]
    let cols = a.numel div rows
    if a.requiresGrad:
      var arg = newSeqUninit[cint](cols)
      maxFirstKernel(a.dataPtr,
                     cast[ptr UncheckedArray[T]](addr data[0]),
                     cast[ptr UncheckedArray[cint]](addr arg[0]),
                     rows, cols)
      for j in 0 ..< cols:
        argmaxFlat[j] = int(arg[j]) * cols + j
    else:
      maxFirstValKernel(a.dataPtr,
                        cast[ptr UncheckedArray[T]](addr data[0]),
                        rows, cols)
  else:
    for i in 0 ..< data.len: data[i] = T(-Inf)
    for flat in 0 ..< a.numel:
      var idx = unravel(flat, a.shape)
      let outFlat = if keepdim:
                      idx[nd] = 0; ravel(idx, outShape)
                    else:
                      idx.delete(nd); ravel(idx, outShape)
      let v = a.getFlat(flat)
      if v > data[outFlat]:
        data[outFlat] = v
        if a.requiresGrad:
          argmaxFlat[outFlat] = flat
  result = fromData(outShape, data, a.requiresGrad)
  attachGraph(result, [a]):
    for i in 0 ..< outT.grad.len:
      a.grad[argmaxFlat[i]] += outT.grad[i]

proc argmax*[T](a: Tensor[T], dim: int): seq[int] =
  ## Sem gradiente, como no PyTorch.
  let nd = normalizeDim(dim, a.ndim)
  var outShape: seq[int]
  for i, d in a.shape:
    if i != nd: outShape.add d
  result = newSeq[int](numel(outShape))
  if a.device == devCpu and a.isContiguous and a.numel > 0 and
     nd == a.ndim - 1:
    let last = a.shape[^1]
    let rows = a.numel div last
    var vals = newSeqUninit[T](rows)
    var arg = newSeqUninit[cint](rows)
    maxLastKernel(a.dataPtr,
                  cast[ptr UncheckedArray[T]](addr vals[0]),
                  cast[ptr UncheckedArray[cint]](addr arg[0]),
                  rows, last)
    for r in 0 ..< rows: result[r] = int(arg[r])
    return result
  if a.device == devCpu and a.isContiguous and a.numel > 0 and
     nd == 0 and a.ndim > 1:
    let rows = a.shape[0]
    let cols = a.numel div rows
    var vals = newSeqUninit[T](cols)
    var arg = newSeqUninit[cint](cols)
    maxFirstKernel(a.dataPtr,
                   cast[ptr UncheckedArray[T]](addr vals[0]),
                   cast[ptr UncheckedArray[cint]](addr arg[0]),
                   rows, cols)
    for j in 0 ..< cols: result[j] = int(arg[j])
    return result
  var best = newSeqUninit[T](numel(outShape))
  for i in 0 ..< best.len: best[i] = T(-Inf)
  for flat in 0 ..< a.numel:
    var idx = unravel(flat, a.shape)
    let along = idx[nd]
    idx.delete(nd)
    let outFlat = ravel(idx, outShape)
    let v = a.getFlat(flat)
    if v > best[outFlat]:
      best[outFlat] = v
      result[outFlat] = along

proc softmax*[T](a: Tensor[T], dim = -1): Tensor[T] =
  let nd = normalizeDim(dim, a.ndim)
  if a.device == devCuda:
    doAssert nd == a.ndim - 1, "softmax CUDA v1: só última dim"
    let src = contiguous(a)
    let last = src.shape[^1]
    let rows = src.numel div last
    let outDev = cudabackend.devAlloc[T](src.numel)
    cudabackend.tnCudaSoftmax(devPtr(src), outDev, rows.cint, last.cint)
    result = fromDevData[T](src.shape, outDev, src.requiresGrad)
    attachGraph(result, [src]):
      if src.requiresGrad and src.numel > 0:
        cudabackend.tnCudaSoftmaxBwd(devPtr(outT), ensureGradDev(outT),
                                     ensureGradDev(src), rows.cint,
                                     last.cint)
    return result
  if nd == a.ndim - 1 and a.isContiguous:
    # caminho rápido última dim: linhas contíguas (atenção, CE)
    let last = a.shape[^1]
    let rows = a.numel div last
    var data = newSeqUninit[T](a.numel)
    if a.numel > 0:
      softmaxKernel(a.dataPtr,
                    cast[ptr UncheckedArray[T]](addr data[0]),
                    rows, last)
    result = fromData(a.shape, data, a.requiresGrad)
    attachGraph(result, [a]):
      if a.requiresGrad and a.numel > 0:
        softmaxBwdKernel(
          cast[ptr UncheckedArray[T]](addr outT.storage.data[outT.offset]),
          gradAddr(outT),
          gradAddr(a), rows, last)
    return result
  var data = newSeqUninit[T](a.numel)
  # para cada "linha" ao longo de nd: max, soma dos exp, normaliza
  for flat in 0 ..< a.numel:
    var idx = unravel(flat, a.shape)
    if idx[nd] != 0: continue
    var mx = T(-Inf)
    for k in 0 ..< a.shape[nd]:
      idx[nd] = k
      mx = max(mx, a.getFlat(ravel(idx, a.shape)))
    var total = 0.0
    for k in 0 ..< a.shape[nd]:
      idx[nd] = k
      let e = math.exp(float64(a.getFlat(ravel(idx, a.shape)) - mx))
      data[ravel(idx, a.shape)] = T(e)
      total += e
    for k in 0 ..< a.shape[nd]:
      idx[nd] = k
      let f = ravel(idx, a.shape)
      data[f] = T(float64(data[f]) / total)
  result = fromData(a.shape, data, a.requiresGrad)
  attachGraph(result, [a]):
    # dx_i = y_i * (g_i - sum_j g_j * y_j)
    for flat in 0 ..< a.numel:
      var idx = unravel(flat, a.shape)
      if idx[nd] != 0: continue
      var dot = T(0)
      for k in 0 ..< a.shape[nd]:
        idx[nd] = k
        let f = ravel(idx, a.shape)
        dot += outT.grad[f] * outT.getFlat(f)
      for k in 0 ..< a.shape[nd]:
        idx[nd] = k
        let f = ravel(idx, a.shape)
        a.grad[f] += outT.getFlat(f) * (outT.grad[f] - dot)

{.emit: """
/* cat CPU: copia de blocos contiguos e backward axpy, paralelos
   por faixa (antes serial: cat 2x4096x512 Kaggle 10,5-11,8 ms
   contra 2,6-2,7 do PyTorch). */
#include <string.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
#define TN_AXPY(T, NAME) \
typedef struct { T* dst; const T* src; long n, chunk; } \
  NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * c->chunk; \
  long end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  for (long i = begin; i < end; i++) c->dst[i] += c->src[i]; \
} \
static void NAME(T* __restrict__ dst, const T* __restrict__ src, \
                 long n) { \
  NAME##_ctx c; \
  c.dst = dst; c.src = src; c.n = n; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (n + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_task, &c, (int)((n + c.chunk - 1) / c.chunk), \
            n * 4); \
} \
typedef struct { \
  const T* src; T* dst; int outer, total, offset, block_len; \
  int inner, chunk; \
} NAME##_cat_ctx; \
static void NAME##_cat_task(void* vctx, int task) { \
  NAME##_cat_ctx* c = (NAME##_cat_ctx*)vctx; \
  if (c->outer == 1) { \
    long begin = (long)task * c->chunk; \
    long end = begin + c->chunk < c->block_len \
      ? begin + c->chunk : c->block_len; \
    if (begin < end) \
      memcpy(c->dst + (long)c->offset * c->inner + begin, \
             c->src + begin, sizeof(T) * (end - begin)); \
    return; \
  } \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->outer ? begin + c->chunk \
                                        : c->outer; \
  for (int o = begin; o < end; o++) \
    memcpy(c->dst + ((long)o * c->total + c->offset) * c->inner, \
           c->src + (long)o * c->block_len, \
           sizeof(T) * c->block_len); \
} \
static void NAME##_cat_copy(const T* src, T* dst, int outer, \
                            int total, int offset, int block_len, \
                            int inner) { \
  NAME##_cat_ctx c; \
  c.src = src; c.dst = dst; c.outer = outer; c.total = total; \
  c.offset = offset; c.block_len = block_len; c.inner = inner; \
  int want = tn_gemm_threads() * 2; \
  int units = outer == 1 ? block_len : outer; \
  c.chunk = (units + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_cat_task, &c, \
            (units + c.chunk - 1) / c.chunk, \
            (long long)outer * block_len * 4); \
}
TN_AXPY(float, tn_axpy_f32)
TN_AXPY(double, tn_axpy_f64)
#define TN_CAT_AXPY(T, NAME) \
typedef struct { \
  T* dst; const T* src; int outer, total, offset, block_len; \
  int inner, chunk, acc; \
} NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  if (c->outer == 1) { \
    long begin = (long)task * c->chunk; \
    long end = begin + c->chunk < c->block_len \
      ? begin + c->chunk : c->block_len; \
    const T* src = c->src + (long)c->offset * c->inner; \
    if (c->acc) { for (long i = begin; i < end; i++) c->dst[i] += src[i]; } \
    else memcpy(c->dst + begin, src + begin, sizeof(T) * (end - begin)); \
    return; \
  } \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->outer ? begin + c->chunk \
                                        : c->outer; \
  for (int o = begin; o < end; o++) { \
    T* dst = c->dst + (long)o * c->block_len; \
    const T* src = c->src + \
      ((long)o * c->total + c->offset) * c->inner; \
    if (c->acc) { for (int i = 0; i < c->block_len; i++) dst[i] += src[i]; } \
    else memcpy(dst, src, sizeof(T) * c->block_len); \
  } \
} \
static void NAME(T* dst, const T* src, int outer, int total, \
                 int offset, int block_len, int inner, int acc) { \
  NAME##_ctx c; \
  c.dst = dst; c.src = src; c.outer = outer; c.total = total; \
  c.offset = offset; c.block_len = block_len; c.inner = inner; \
  c.acc = acc; \
  int want = tn_gemm_threads() * 2; \
  int units = outer == 1 ? block_len : outer; \
  c.chunk = (units + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_task, &c, (units + c.chunk - 1) / c.chunk, \
            (long long)outer * block_len * 4); \
}
TN_CAT_AXPY(float, tn_cat_axpy_f32)
TN_CAT_AXPY(double, tn_cat_axpy_f64)
/* cat multi: TODOS os tensores num despacho so (fwd e bwd).
   Antes: um parfor por tensor (2 fwd + 2 bwd no bench 2x4096x512),
   cada um com barreira do pool. mode 0 fwd: srcs[i] -> dsts[0];
   mode 1 bwd: srcs[0] -> dsts[i], accs[i] 0 sobrescreve
   (gradZero), 1 acumula, -1 pula (sem grad). */
#define TN_CAT_MULTI(T, NAME) \
typedef struct { \
  T* const* srcs; T** dsts; const int* offsets; \
  const int* block_lens; const int* accs; \
  int nt, outer, total, inner, chunk, mode; \
} NAME##_ctx; \
static void NAME##_seg(T* dst, const T* src, long n, int acc) { \
  if (acc == 1) { for (long i = 0; i < n; i++) dst[i] += src[i]; } \
  else memcpy(dst, src, sizeof(T) * n); \
} \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  if (c->outer > 1) { \
    int begin = task * c->chunk; \
    int end = begin + c->chunk < c->outer ? begin + c->chunk \
                                          : c->outer; \
    for (int o = begin; o < end; o++) \
      for (int i = 0; i < c->nt; i++) { \
        if (c->mode == 1 && c->accs[i] < 0) continue; \
        T* dst = c->mode == 0 \
          ? c->dsts[0] + ((long)o * c->total + c->offsets[i]) \
              * c->inner \
          : c->dsts[i] + (long)o * c->block_lens[i]; \
        const T* src = c->mode == 0 \
          ? c->srcs[i] + (long)o * c->block_lens[i] \
          : c->srcs[0] + ((long)o * c->total + c->offsets[i]) \
              * c->inner; \
        NAME##_seg(dst, src, c->block_lens[i], \
                   c->mode == 1 ? c->accs[i] : 0); \
      } \
    return; \
  } \
  long flat = (long)c->total * c->inner; \
  long pos = (long)task * c->chunk; \
  long end = pos + c->chunk < flat ? pos + c->chunk : flat; \
  while (pos < end) { \
    int i = 0; \
    while (i + 1 < c->nt && \
           pos >= (long)(c->offsets[i] + \
             c->block_lens[i] / c->inner) * c->inner) i++; \
    long seg_end = (long)(c->offsets[i] + \
      c->block_lens[i] / c->inner) * c->inner; \
    long take = (seg_end < end ? seg_end : end) - pos; \
    long within = pos - (long)c->offsets[i] * c->inner; \
    if (!(c->mode == 1 && c->accs[i] < 0)) { \
      T* dst = c->mode == 0 ? c->dsts[0] + pos \
                            : c->dsts[i] + within; \
      const T* src = c->mode == 0 ? c->srcs[i] + within \
                                  : c->srcs[0] + pos; \
      NAME##_seg(dst, src, take, \
                 c->mode == 1 ? c->accs[i] : 0); \
    } \
    pos += take; \
  } \
} \
static void NAME(T* const* srcs, T** dsts, const int* offsets, \
                 const int* block_lens, const int* accs, \
                 int nt, int outer, int total, int inner, \
                 int mode) { \
  NAME##_ctx c; \
  c.srcs = srcs; c.dsts = dsts; c.offsets = offsets; \
  c.block_lens = block_lens; c.accs = accs; c.nt = nt; \
  c.outer = outer; c.total = total; c.inner = inner; \
  c.mode = mode; \
  long units = outer > 1 ? outer : (long)total * inner; \
  int want = tn_gemm_threads() * 4; \
  c.chunk = (int)((units + want - 1) / want); \
  if (c.chunk < 1) c.chunk = 1; \
  long work = 0; \
  for (int i = 0; i < nt; i++) work += block_lens[i]; \
  tn_parfor(NAME##_task, &c, \
            (int)((units + c.chunk - 1) / c.chunk), \
            (long long)outer * work * 4); \
}
TN_CAT_MULTI(float, tn_cat_multi_f32)
TN_CAT_MULTI(double, tn_cat_multi_f64)
""".}

proc tnCatAxpyF32(dst, src: ptr UncheckedArray[float32],
                  outer, total, offset, blockLen, inner, acc: cint)
  {.importc: "tn_cat_axpy_f32", nodecl.}
proc tnCatAxpyF64(dst, src: ptr UncheckedArray[float64],
                  outer, total, offset, blockLen, inner, acc: cint)
  {.importc: "tn_cat_axpy_f64", nodecl.}

proc tnAxpyF32(dst, src: ptr UncheckedArray[float32], n: clong)
  {.importc: "tn_axpy_f32", nodecl.}
proc tnAxpyF64(dst, src: ptr UncheckedArray[float64], n: clong)
  {.importc: "tn_axpy_f64", nodecl.}
proc tnCatCopyF32(src, dst: ptr UncheckedArray[float32],
                  outer, total, offset, blockLen, inner: cint)
  {.importc: "tn_axpy_f32_cat_copy", nodecl.}
proc tnCatCopyF64(src, dst: ptr UncheckedArray[float64],
                  outer, total, offset, blockLen, inner: cint)
  {.importc: "tn_axpy_f64_cat_copy", nodecl.}
proc tnCatMultiF32(srcs: ptr ptr UncheckedArray[float32],
                   dsts: ptr ptr UncheckedArray[float32],
                   offsets, blockLens, accs: ptr cint,
                   nt, outer, total, inner, mode: cint)
  {.importc: "tn_cat_multi_f32", nodecl.}
proc tnCatMultiF64(srcs: ptr ptr UncheckedArray[float64],
                   dsts: ptr ptr UncheckedArray[float64],
                   offsets, blockLens, accs: ptr cint,
                   nt, outer, total, inner, mode: cint)
  {.importc: "tn_cat_multi_f64", nodecl.}

proc cat*[T](tensors: openArray[Tensor[T]], dim = 0): Tensor[T] =
  doAssert tensors[0].device == devCpu, "cat é CPU na v1"
  doAssert tensors.len > 0
  let nd = normalizeDim(dim, tensors[0].ndim)
  var outShape = tensors[0].shape
  var total = 0
  for t in tensors:
    doAssert t.ndim == tensors[0].ndim
    for i in 0 ..< t.ndim:
      if i != nd: doAssert t.shape[i] == outShape[i]
    total += t.shape[nd]
  outShape[nd] = total
  var data = newSeqUninit[T](numel(outShape))
  var outer = 1
  for i in 0 ..< nd: outer *= outShape[i]
  var inner = 1
  for i in nd + 1 ..< outShape.len: inner *= outShape[i]
  let parents = block:
    var ps: seq[Tensor[T]]
    for t in tensors:
      ps.add(if t.isContiguous: t else: contiguous(t))
    ps
  var offsets = newSeq[cint](parents.len)
  var blockLens = newSeq[cint](parents.len)
  var srcPtrs = newSeq[ptr UncheckedArray[T]](parents.len)
  var offsetAlong = 0
  for i, t in parents:
    offsets[i] = offsetAlong.cint
    blockLens[i] = (t.shape[nd] * inner).cint
    srcPtrs[i] = cast[ptr UncheckedArray[T]](
      addr t.storage.data[t.offset])
    offsetAlong += t.shape[nd]
  var dstPtrs = @[cast[ptr UncheckedArray[T]](addr data[0])]
  var accs0 = newSeq[cint](parents.len)
  when T is float32:
    tnCatMultiF32(addr srcPtrs[0], addr dstPtrs[0],
                  addr offsets[0], addr blockLens[0],
                  addr accs0[0], parents.len.cint, outer.cint,
                  total.cint, inner.cint, 0)
  else:
    tnCatMultiF64(addr srcPtrs[0], addr dstPtrs[0],
                  addr offsets[0], addr blockLens[0],
                  addr accs0[0], parents.len.cint, outer.cint,
                  total.cint, inner.cint, 0)
  var anyGrad = false
  for t in parents:
    if t.requiresGrad: anyGrad = true
  result = fromData(outShape, data, anyGrad)
  attachGraph(result, parents):
    var gradPtrs = newSeq[ptr UncheckedArray[T]](parents.len)
    var accs = newSeq[cint](parents.len)
    for i, t in parents:
      if t.requiresGrad:
        gradPtrs[i] = cast[ptr UncheckedArray[T]](addr t.grad[0])
        accs[i] = (if t.gradIsZero: 0 else: 1).cint
      else:
        accs[i] = -1
    var outGrad = @[cast[ptr UncheckedArray[T]](
      addr outT.grad[0])]
    when T is float32:
      tnCatMultiF32(addr outGrad[0], addr gradPtrs[0],
                    addr offsets[0], addr blockLens[0],
                    addr accs[0], parents.len.cint, outer.cint,
                    total.cint, inner.cint, 1)
    else:
      tnCatMultiF64(addr outGrad[0], addr gradPtrs[0],
                    addr offsets[0], addr blockLens[0],
                    addr accs[0], parents.len.cint, outer.cint,
                    total.cint, inner.cint, 1)

proc stack*[T](tensors: openArray[Tensor[T]], dim = 0): Tensor[T] =
  var expanded: seq[Tensor[T]]
  for t in tensors:
    expanded.add unsqueeze(t, dim)
  cat(expanded, dim)

# ----------------------------------------------------------------- matmul

proc batchOffset[T](t: Tensor[T], batchIdx: seq[int],
                    batchShape: seq[int]): int =
  ## Offset no storage do lote de `t` correspondente ao lote broadcast.
  let tBatchDims = t.ndim - 2
  let shift = batchShape.len - tBatchDims
  result = t.offset
  for i in 0 ..< tBatchDims:
    let idx = if t.shape[i] == 1: 0 else: batchIdx[shift + i]
    result += idx * t.strides[i]

proc batchGradBase[T](t: Tensor[T], batchIdx: seq[int],
                      batchShape: seq[int]): int =
  ## Posição plana lógica do início do lote de `t` (para o grad).
  let tBatchDims = t.ndim - 2
  let shift = batchShape.len - tBatchDims
  var fullIdx = newSeq[int](t.ndim)
  for i in 0 ..< tBatchDims:
    fullIdx[i] = if t.shape[i] == 1: 0 else: batchIdx[shift + i]
  ravel(fullIdx, t.shape)

# Kernels de matmul em C emitido pelo próprio Nim (zero dependência:
# é código gerado no backend C). GEMM estilo GotoBLAS: packing de A/B
# em painéis + microkernel MRxNR com acumuladores em registrador
# (AVX2/FMA via intrinsics quando disponíveis, genérico fora disso).
# Um kernel só pros três sentidos: forward C+=A@B, dA=G@B^T e
# dB=A^T@G são o mesmo GEMM com transposição no packing. Dois
# caminhos: bloqueado (tarefa por bloco de colunas, sem barreiras)
# e packing único compartilhado com tarefas jc×ic (serial, trabalho
# pequeno ou blocos de coluna insuficientes para as threads).
# Threads quando o trabalho passa de ~2M de multiplicações.
# Acumula em `o` com += (backward soma gradiente).
{.emit: """
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define TN_HAS_AVX2_FMA 1
#endif
#include <stdlib.h>
#include <string.h>
/* Paralelismo do GEMM. No Linux, pool proprio de pthreads com espera
   passiva (condvar): o OpenMP/libgomp gira (spin) nas barreiras e,
   em maquina compartilhada/disputada, as threads girando queimam
   cpu-time e roubam nucleo de quem trabalha -- medido nesta maquina:
   4 threads, cpu_ms por GEMM 512 caiu de ~28-34 para ~11 so com
   GOMP_SPINCOUNT=1000, e 1024x1024x64 de ~41-49 para ~5-7. Como o
   libgomp le o ambiente na carga da biblioteca (putEnv no programa
   chega tarde, medido), a correcao e nao usar OpenMP no Linux.
   Fora do Linux segue OpenMP quando compilado com -fopenmp
   (Windows/MSVC), senao serial. -d:torchnimNoThreads desliga tudo
   (sem -fopenmp nao ha pool nem OpenMP). Numero de threads:
   OMP_NUM_THREADS se definido, senao nucleos online (teto 64). */
#if defined(__linux__) && defined(_OPENMP)
#define TN_USE_POOL 1
#include <pthread.h>
#include <unistd.h>
#include <time.h>
#include <sched.h>
#include <stdio.h>
#elif defined(_OPENMP)
#include <omp.h>
#endif
#if defined(_MSC_VER)
#define TN_TLS __declspec(thread)
#define TN_RESTRICT __restrict
#else
#define TN_TLS __thread
#define TN_RESTRICT __restrict__
#endif

int tn_gemm_threads(void) {
  static int cached = -1;
  if (cached < 0) {
    cached = 1;
#ifdef TN_USE_POOL
    const char* e = getenv("OMP_NUM_THREADS");
    if (e) { int v = atoi(e); if (v > 0) cached = v; }
    else {
      /* CPUs utilizaveis, nao as do host: afinidade do processo
         e cota cgroup v2 (cpu.max). Em container (Kaggle/Docker)
         sysconf devolve as CPUs do host e o pool superinscrevia
         a cota (dezenas de workers p/ 4 vCPU). */
      long n = sysconf(_SC_NPROCESSORS_ONLN);
      cpu_set_t set;
      if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int a = CPU_COUNT(&set);
        if (a > 0 && a < n) n = a;
      }
      FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r");
      if (f) {
        char buf[64];
        if (fgets(buf, sizeof(buf), f)) {
          long quota = 0, period = 0;
          if (sscanf(buf, "%ld %ld", &quota, &period) == 2 &&
              quota > 0 && period > 0) {
            long q = (quota + period - 1) / period;
            if (q >= 1 && q < n) n = q;
          }
        }
        fclose(f);
      }
      if (n > 0) cached = (int)n;
    }
    if (cached > 64) cached = 64;
#elif defined(_OPENMP)
    cached = omp_get_max_threads();
#endif
  }
  return cached;
}

#ifdef TN_USE_POOL
/* Pool preguiçoso: criado no primeiro GEMM grande. Um job por vez
   (job_mu serializa GEMMs concorrentes de threads do usuario; cada
   job usa todas as threads). Quem chama tambem trabalha. Chamada
   de dentro de um worker (aninhada) roda serial no proprio worker.
   Workers esperam em condvar: zero spin. */
static TN_TLS int tn_in_pool_worker = 0;
typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t cv_work;
  pthread_cond_t cv_done;
  pthread_mutex_t job_mu;
  tn_task_fn fn;
  void* ctx;
  int ntasks;
  int next;
  int done;
  unsigned gen;
  int started;
} tn_pool_t;
static tn_pool_t tn_pool = {
  PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
  PTHREAD_COND_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
  0, 0, 0, 0, 0, 0, 0
};
static void* tn_pool_worker(void* arg) {
  (void)arg;
  tn_in_pool_worker = 1;
  unsigned seen = 0;
  pthread_mutex_lock(&tn_pool.mu);
  for (;;) {
    while (tn_pool.gen == seen)
      pthread_cond_wait(&tn_pool.cv_work, &tn_pool.mu);
    seen = tn_pool.gen;
    tn_task_fn fn = tn_pool.fn;
    void* ctx = tn_pool.ctx;
    int nt = tn_pool.ntasks;
    for (;;) {
      if (tn_pool.gen != seen || tn_pool.next >= nt) break;
      int t = tn_pool.next++;
      pthread_mutex_unlock(&tn_pool.mu);
      fn(ctx, t);
      pthread_mutex_lock(&tn_pool.mu);
      if (++tn_pool.done == nt)
        pthread_cond_signal(&tn_pool.cv_done);
    }
  }
  return 0;
}
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks,
                      long long work) {
  if (ntasks <= 1 || work < 2097152 || tn_gemm_threads() <= 1 ||
      tn_in_pool_worker) {
    for (int t = 0; t < ntasks; t++) fn(ctx, t);
    return;
  }
  pthread_mutex_lock(&tn_pool.job_mu);
  if (!tn_pool.started) {
    tn_pool.started = 1;
    int want = tn_gemm_threads() - 1;
    for (int i = 0; i < want; i++) {
      pthread_t th;
      if (pthread_create(&th, 0, tn_pool_worker, 0) == 0)
        pthread_detach(th);
    }
  }
  pthread_mutex_lock(&tn_pool.mu);
  tn_pool.fn = fn;
  tn_pool.ctx = ctx;
  tn_pool.ntasks = ntasks;
  tn_pool.next = 0;
  tn_pool.done = 0;
  tn_pool.gen++;
  pthread_cond_broadcast(&tn_pool.cv_work);
  for (;;) {
    if (tn_pool.next >= ntasks) break;
    int t = tn_pool.next++;
    pthread_mutex_unlock(&tn_pool.mu);
    fn(ctx, t);
    pthread_mutex_lock(&tn_pool.mu);
    if (++tn_pool.done == ntasks)
      pthread_cond_signal(&tn_pool.cv_done);
  }
  while (tn_pool.done < ntasks)
    pthread_cond_wait(&tn_pool.cv_done, &tn_pool.mu);
  pthread_mutex_unlock(&tn_pool.mu);
  pthread_mutex_unlock(&tn_pool.job_mu);
}
#else
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks,
                      long long work) {
  if (ntasks <= 1 || work < 2097152 || tn_gemm_threads() <= 1) {
    for (int t = 0; t < ntasks; t++) fn(ctx, t);
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int t = 0; t < ntasks; t++) fn(ctx, t);
}
#endif

#define TN_GEMM(T, PFX, MR, NR, MC, KC, NC, ATTR, VEC, LOAD, STORE, BCAST, FMADD) \
static ATTR void PFX##_pack_b(const T* TN_RESTRICT b, int ldb, int tb, \
                              int k, int n, T* TN_RESTRICT pb) { \
  for (int j = 0; j < n; j += NR) { \
    int cols = n - j < NR ? n - j : NR; \
    T* panel = pb + (j / NR) * k * NR; \
    if (cols == NR && !tb) { \
      for (int kk = 0; kk < k; kk++) \
        memcpy(panel + kk * NR, b + kk * ldb + j, sizeof(T) * NR); \
    } else if (cols == NR && tb) { \
      for (int kk = 0; kk < k; kk++) { \
        T* dst = panel + kk * NR; \
        for (int jj = 0; jj < NR; jj++) dst[jj] = b[(j + jj) * ldb + kk]; \
      } \
    } else { \
      for (int kk = 0; kk < k; kk++) { \
        T* dst = panel + kk * NR; \
        for (int jj = 0; jj < NR; jj++) \
          dst[jj] = jj < cols ? (tb ? b[(j + jj) * ldb + kk] \
                                    : b[kk * ldb + j + jj]) : 0; \
      } \
    } \
  } \
} \
static ATTR void PFX##_pack_a(const T* TN_RESTRICT a, int lda, int ta, \
                              int m, int k, T* TN_RESTRICT pa) { \
  for (int i = 0; i < m; i += MR) { \
    int rows = m - i < MR ? m - i : MR; \
    T* panel = pa + (i / MR) * k * MR; \
    if (rows == MR && ta) { \
      for (int kk = 0; kk < k; kk++) \
        memcpy(panel + kk * MR, a + kk * lda + i, sizeof(T) * MR); \
    } else if (rows == MR && !ta) { \
      for (int kk = 0; kk < k; kk++) { \
        T* dst = panel + kk * MR; \
        for (int r = 0; r < MR; r++) dst[r] = a[(i + r) * lda + kk]; \
      } \
    } else { \
      for (int kk = 0; kk < k; kk++) { \
        T* dst = panel + kk * MR; \
        for (int r = 0; r < MR; r++) \
          dst[r] = r < rows ? (ta ? a[kk * lda + i + r] \
                                  : a[(i + r) * lda + kk]) : 0; \
      } \
    } \
  } \
} \
static ATTR void PFX##_micro(const T* TN_RESTRICT pa, \
                        const T* TN_RESTRICT pb, T* TN_RESTRICT c, int ldc, \
                        int rows, int cols, int k) { \
  if (rows == MR && cols == NR) { \
    VEC acc[MR][NR / (int)(sizeof(VEC) / sizeof(T))]; \
    for (int r = 0; r < MR; r++) \
      for (int j = 0; j < NR / (int)(sizeof(VEC) / sizeof(T)); j++) \
        acc[r][j] = LOAD(c + r * ldc + j * (int)(sizeof(VEC) / sizeof(T))); \
    for (int kk = 0; kk < k; kk++) { \
      VEC bv[NR / (int)(sizeof(VEC) / sizeof(T))]; \
      for (int j = 0; j < NR / (int)(sizeof(VEC) / sizeof(T)); j++) \
        bv[j] = LOAD(pb + kk * NR + j * (int)(sizeof(VEC) / sizeof(T))); \
      for (int r = 0; r < MR; r++) { \
        VEC av = BCAST(pa[kk * MR + r]); \
        for (int j = 0; j < NR / (int)(sizeof(VEC) / sizeof(T)); j++) \
          acc[r][j] = FMADD(av, bv[j], acc[r][j]); \
      } \
    } \
    for (int r = 0; r < MR; r++) \
      for (int j = 0; j < NR / (int)(sizeof(VEC) / sizeof(T)); j++) \
        STORE(c + r * ldc + j * (int)(sizeof(VEC) / sizeof(T)), acc[r][j]); \
  } else { \
    /* Borda (rows<MR ou cols<NR): o packing preenche pa/pb com \
       zeros, entao calcula o tile cheio MRxNR no caminho vetorial \
       e so grava rows x cols. Antes era escalar elemento a \
       elemento, o que derrubava tamanhos nao multiplos de MR/NR. */ \
    enum { vw_ = (int)(sizeof(VEC) / sizeof(T)), nv_ = NR / vw_ }; \
    VEC acc[MR][nv_]; \
    T tmp[NR]; \
    for (int r = 0; r < MR; r++) \
      for (int j = 0; j < nv_; j++) { \
        if (r < rows && (j + 1) * vw_ <= cols) \
          acc[r][j] = LOAD(c + r * ldc + j * vw_); \
        else if (r < rows && j * vw_ < cols) { \
          memset(tmp, 0, sizeof(tmp)); \
          memcpy(tmp, c + r * ldc + j * vw_, \
                 sizeof(T) * (cols - j * vw_)); \
          acc[r][j] = LOAD(tmp); \
        } else acc[r][j] = BCAST(0); \
      } \
    for (int kk = 0; kk < k; kk++) { \
      VEC bv[nv_]; \
      for (int j = 0; j < nv_; j++) bv[j] = LOAD(pb + kk * NR + j * vw_); \
      for (int r = 0; r < MR; r++) { \
        VEC av = BCAST(pa[kk * MR + r]); \
        for (int j = 0; j < nv_; j++) \
          acc[r][j] = FMADD(av, bv[j], acc[r][j]); \
      } \
    } \
    for (int r = 0; r < rows; r++) \
      for (int j = 0; j < nv_; j++) { \
        if ((j + 1) * vw_ <= cols) STORE(c + r * ldc + j * vw_, acc[r][j]); \
        else if (j * vw_ < cols) { \
          STORE(tmp, acc[r][j]); \
          memcpy(c + r * ldc + j * vw_, tmp, \
                 sizeof(T) * (cols - j * vw_)); \
        } \
      } \
  } \
} \
typedef struct { \
  const T* a; int lda; int ta; const T* b; int ldb; int tb; \
  T* c; int m; int k; int n; \
} PFX##_blocked_ctx; \
static ATTR void PFX##_blocked_task(void* vctx, int task) { \
  PFX##_blocked_ctx* x = (PFX##_blocked_ctx*)vctx; \
  const T* a = x->a; const T* b = x->b; T* c = x->c; \
  int lda = x->lda, ta = x->ta, ldb = x->ldb, tb = x->tb; \
  int m = x->m, k = x->k, n = x->n; \
  int jc = task * NC; \
  int nc = n - jc < NC ? n - jc : NC; \
  /* buffers de packing reaproveitados por thread: malloc de \
     KC*NC*sizeof(T) por chamada cai em mmap/munmap no glibc e \
     paga falta de pagina a cada GEMM. Reentrada na mesma thread \
     cai no malloc. */ \
  static TN_TLS T* tn_tls_pb = 0; \
  static TN_TLS T* tn_tls_pa = 0; \
  static TN_TLS int tn_tls_busy = 0; \
  int tn_own = !tn_tls_busy; \
  T* pb; T* pa; \
  if (tn_own) { \
    tn_tls_busy = 1; \
    if (!tn_tls_pb) tn_tls_pb = (T*)malloc(sizeof(T) * KC * NC); \
    if (!tn_tls_pa) tn_tls_pa = (T*)malloc(sizeof(T) * MC * KC); \
    pb = tn_tls_pb; pa = tn_tls_pa; \
  } else { \
    pb = (T*)malloc(sizeof(T) * KC * NC); \
    pa = (T*)malloc(sizeof(T) * MC * KC); \
  } \
  for (int pc = 0; pc < k; pc += KC) { \
    int kc = k - pc < KC ? k - pc : KC; \
    PFX##_pack_b(tb ? b + jc * ldb + pc : b + pc * ldb + jc, \
                 ldb, tb, kc, nc, pb); \
    for (int ic = 0; ic < m; ic += MC) { \
      int mc = m - ic < MC ? m - ic : MC; \
      PFX##_pack_a(ta ? a + pc * lda + ic : a + ic * lda + pc, \
                   lda, ta, mc, kc, pa); \
      for (int j = 0; j < nc; j += NR) { \
        int cols = nc - j < NR ? nc - j : NR; \
        for (int i = 0; i < mc; i += MR) { \
          int rows = mc - i < MR ? mc - i : MR; \
          PFX##_micro(pa + (i / MR) * kc * MR, pb + (j / NR) * kc * NR, \
                      c + (ic + i) * n + jc + j, n, rows, cols, kc); \
        } \
      } \
    } \
  } \
  if (tn_own) tn_tls_busy = 0; \
  else { free(pb); free(pa); } \
} \
static ATTR void PFX##_gemm_blocked(const T* a, int lda, int ta, \
                       const T* b, int ldb, int tb, T* c, \
                       int m, int k, int n) { \
  if (m <= 0 || k <= 0 || n <= 0) return; \
  PFX##_blocked_ctx ctx; \
  ctx.a = a; ctx.lda = lda; ctx.ta = ta; \
  ctx.b = b; ctx.ldb = ldb; ctx.tb = tb; \
  ctx.c = c; ctx.m = m; ctx.k = k; ctx.n = n; \
  tn_parfor((tn_task_fn)PFX##_blocked_task, &ctx, \
            (n + NC - 1) / NC, (long long)m * k * n); \
} \
/* Caminho com packing unico compartilhado: por bloco de k, A e B \
   sao packados uma vez so (em paralelo) e o trabalho e dividido \
   em tarefas jc x ic. No caminho bloqueado o paralelismo era so \
   sobre jc (n/NC blocos: 512x512 = 4, n pequeno = serial mesmo \
   com trabalho enorme) e cada thread repackava A inteiro. \
   Buffers reaproveitados por thread chamadora (crescem sob \
   demanda); reentrada cai no malloc. */ \
typedef struct { \
  const T* a; int lda; int ta; const T* b; int ldb; int tb; \
  T* c; int m; int k; int n; \
  T* pa_all; T* pb_all; int nic; int njc; int pc; int kc; \
} PFX##_packed_ctx; \
static ATTR void PFX##_packed_pack_task(void* vctx, int t) { \
  PFX##_packed_ctx* x = (PFX##_packed_ctx*)vctx; \
  enum { mc_pad = ((MC + MR - 1) / MR) * MR, \
         nc_pad = ((NC + NR - 1) / NR) * NR }; \
  if (t < x->nic) { \
    int ic = t * MC; \
    int mc = x->m - ic < MC ? x->m - ic : MC; \
    PFX##_pack_a(x->ta ? x->a + x->pc * x->lda + ic \
                       : x->a + ic * x->lda + x->pc, \
                 x->lda, x->ta, mc, x->kc, \
                 x->pa_all + (long long)t * mc_pad * x->kc); \
  } else { \
    int jc = (t - x->nic) * NC; \
    int nc = x->n - jc < NC ? x->n - jc : NC; \
    PFX##_pack_b(x->tb ? x->b + jc * x->ldb + x->pc \
                       : x->b + x->pc * x->ldb + jc, \
                 x->ldb, x->tb, x->kc, nc, \
                 x->pb_all + (long long)(t - x->nic) * nc_pad * x->kc); \
  } \
} \
static ATTR void PFX##_packed_compute_task(void* vctx, int t) { \
  PFX##_packed_ctx* x = (PFX##_packed_ctx*)vctx; \
  enum { mc_pad = ((MC + MR - 1) / MR) * MR, \
         nc_pad = ((NC + NR - 1) / NR) * NR }; \
  int jc = (t / x->nic) * NC; \
  int ic = (t % x->nic) * MC; \
  int nc = x->n - jc < NC ? x->n - jc : NC; \
  int mc = x->m - ic < MC ? x->m - ic : MC; \
  const T* pa = x->pa_all + (long long)(ic / MC) * mc_pad * x->kc; \
  const T* pb = x->pb_all + (long long)(jc / NC) * nc_pad * x->kc; \
  for (int j = 0; j < nc; j += NR) { \
    int cols = nc - j < NR ? nc - j : NR; \
    for (int i = 0; i < mc; i += MR) { \
      int rows = mc - i < MR ? mc - i : MR; \
      PFX##_micro(pa + (i / MR) * x->kc * MR, \
                  pb + (j / NR) * x->kc * NR, \
                  x->c + (ic + i) * x->n + jc + j, x->n, \
                  rows, cols, x->kc); \
    } \
  } \
} \
static ATTR void PFX##_gemm_packed(const T* a, int lda, int ta, \
                       const T* b, int ldb, int tb, T* c, \
                       int m, int k, int n) { \
  static TN_TLS T* tn_tls_pa_all = 0; \
  static TN_TLS long long tn_tls_cap = 0; \
  static TN_TLS int tn_tls_busy_all = 0; \
  /* stride de painel com padding ate o multiplo de MR/NR: o \
     packing da borda escreve o tile cheio com zeros */ \
  enum { mc_pad = ((MC + MR - 1) / MR) * MR, \
         nc_pad = ((NC + NR - 1) / NR) * NR }; \
  int njc = (n + NC - 1) / NC; \
  int nic = (m + MC - 1) / MC; \
  long long need = (long long)KC * (nic * mc_pad + njc * nc_pad); \
  int tn_own = !tn_tls_busy_all; \
  T* buf; \
  if (tn_own) { \
    tn_tls_busy_all = 1; \
    if (need > tn_tls_cap) { \
      free(tn_tls_pa_all); \
      tn_tls_pa_all = (T*)malloc(sizeof(T) * need); \
      tn_tls_cap = need; \
    } \
    buf = tn_tls_pa_all; \
  } else buf = (T*)malloc(sizeof(T) * need); \
  PFX##_packed_ctx ctx; \
  ctx.a = a; ctx.lda = lda; ctx.ta = ta; \
  ctx.b = b; ctx.ldb = ldb; ctx.tb = tb; \
  ctx.c = c; ctx.m = m; ctx.k = k; ctx.n = n; \
  ctx.pa_all = buf; \
  ctx.pb_all = buf + (long long)KC * nic * mc_pad; \
  ctx.nic = nic; ctx.njc = njc; \
  long long work = (long long)m * k * n; \
  for (int pc = 0; pc < k; pc += KC) { \
    ctx.pc = pc; \
    ctx.kc = k - pc < KC ? k - pc : KC; \
    tn_parfor((tn_task_fn)PFX##_packed_pack_task, &ctx, \
              nic + njc, work); \
    tn_parfor((tn_task_fn)PFX##_packed_compute_task, &ctx, \
              njc * nic, work); \
  } \
  if (tn_own) tn_tls_busy_all = 0; \
  else free(buf); \
} \
static ATTR void PFX##_gemm(const T* a, int lda, int ta, const T* b, int ldb, \
                       int tb, T* c, int m, int k, int n) { \
  if (m <= 0 || k <= 0 || n <= 0) return; \
  /* Caminho compartilhado quando o painel packado cabe em ~8 MiB E \
     (serial, trabalho pequeno, ou blocos de coluna insuficientes \
     para as threads: ai ele e o unico que paraleliza). Com \
     threads de sobra para os blocos jc, o bloqueado vence: sem \
     barreiras entre packing e compute, cada thread e independente \
     (medido com OpenMP: packed perdia ~2x em wall com 4 threads \
     nesta maquina compartilhada; com o pool passivo a barreira \
     barateou, mas o bloqueado continua sem repack de B por ic). \
     Acima de 8 MiB de painel, bloqueado sempre. */ \
  int tn_threads = tn_gemm_threads(); \
  if ((long long)(m + n) * KC * (int)sizeof(T) <= 8 * 1024 * 1024 && \
      (tn_threads == 1 || (long long)m * k * n < 2097152 || \
       (n + NC - 1) / NC < tn_threads)) \
    PFX##_gemm_packed(a, lda, ta, b, ldb, tb, c, m, k, n); \
  else \
    PFX##_gemm_blocked(a, lda, ta, b, ldb, tb, c, m, k, n); \
} \
static ATTR void PFX##_mm_impl(const T* a, const T* b, T* o, int m, int k, int n) { \
  PFX##_gemm(a, k, 0, b, n, 0, o, m, k, n); \
} \
static ATTR void PFX##_mmtb_impl(const T* g, const T* b, T* o, int m, int k, int n) { \
  PFX##_gemm(g, n, 0, b, n, 1, o, m, n, k); \
} \
static ATTR void PFX##_mmta_impl(const T* a, const T* g, T* o, int m, int k, int n) { \
  PFX##_gemm(a, k, 1, g, n, 0, o, k, m, n); \
}

#ifdef TN_HAS_AVX2_FMA
#define TN_ATTR512 __attribute__((target("avx512f,fma")))
TN_GEMM(float, tn_f32, 6, 16, 72, 256, 128, , __m256,
        _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps, _mm256_fmadd_ps)
TN_GEMM(double, tn_f64, 6, 8, 72, 256, 128, , __m256d,
        _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd, _mm256_fmadd_pd)
/* KC=512 no AVX-512 (L2 maior nas CPUs com AVX-512): medido ganho
   em 512/1024 f32 e 512 f64; AVX2/escalar ficam com KC=256
   (KC=512 no AVX2 foi medido e piorou retangular/f64). */
TN_GEMM(float, tn512_f32, 6, 32, 72, 512, 128, TN_ATTR512, __m512,
        _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps, _mm512_fmadd_ps)
TN_GEMM(double, tn512_f64, 6, 16, 72, 512, 128, TN_ATTR512, __m512d,
        _mm512_loadu_pd, _mm512_storeu_pd, _mm512_set1_pd, _mm512_fmadd_pd)
/* AVX-512 nem sempre vence: CPU com 1 unidade FMA de 512 bits
   (varias Xeon) + downclock de licenca AVX-512 pode ficar atras
   do AVX2 -- medido nesta maquina (Xeon Platinum 8321HC, host
   disputado): teto FMA puro em cpu-time ~38-41 GFLOPS AVX-512
   contra ~53 AVX2, e o GEMM AVX2 ganhou do AVX-512 em quase
   todas as formas f32 1-thread. Nao da para saber o numero de
   unidades FMA pelo CPUID, entao o dispatch mede: no primeiro
   GEMM grande, sonda curta de throughput FMA (intercalada,
   cpu-time, mesmo numero de flops nos dois lados) e so escolhe
   AVX-512 se ele for >~9% mais rapido. Custo unico ~poucos ms
   de cpu no primeiro GEMM grande; GEMM pequeno usa AVX2 sem
   sondar (evita downclock a toa). TORCHNIM_GEMM=avx2|avx512
   forca o caminho (reprodutibilidade de bench). Fora do Linux
   mantem o comportamento anterior: AVX-512 se a CPU tiver. */
#if defined(__linux__)
#include <time.h>
#include <stdio.h>
/* Recorrencia multiplicativa a=a*b+c e escrita em volatile de
   proposito: sem efeito colateral o GCC moveu a sonda AVX-512
   para fora da janela cronometrada (medido: 0,001 ms e escolha
   sempre AVX-512). 8 acumuladores independentes escondem a
   latencia do FMA e medem throughput. */
static volatile float tn_probe_sink;
static double tn_cpu_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static float tn_probe256(int iters) {
  __m256 a0 = _mm256_set1_ps(1.0001f), a1 = _mm256_set1_ps(0.9999f);
  __m256 a2 = _mm256_set1_ps(1.0002f), a3 = _mm256_set1_ps(0.9998f);
  __m256 a4 = _mm256_set1_ps(1.0003f), a5 = _mm256_set1_ps(0.9997f);
  __m256 a6 = _mm256_set1_ps(1.0004f), a7 = _mm256_set1_ps(0.9996f);
  __m256 b = _mm256_set1_ps(1.00001f), c = _mm256_set1_ps(0.5f);
  for (int i = 0; i < iters; i++) {
    a0 = _mm256_fmadd_ps(a0, b, c); a1 = _mm256_fmadd_ps(a1, b, c);
    a2 = _mm256_fmadd_ps(a2, b, c); a3 = _mm256_fmadd_ps(a3, b, c);
    a4 = _mm256_fmadd_ps(a4, b, c); a5 = _mm256_fmadd_ps(a5, b, c);
    a6 = _mm256_fmadd_ps(a6, b, c); a7 = _mm256_fmadd_ps(a7, b, c);
  }
  float out[8];
  _mm256_storeu_ps(out, _mm256_add_ps(
      _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
      _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7))));
  tn_probe_sink = out[0];
  return out[0];
}
__attribute__((target("avx512f,fma")))
static float tn_probe512(int iters) {
  __m512 a0 = _mm512_set1_ps(1.0001f), a1 = _mm512_set1_ps(0.9999f);
  __m512 a2 = _mm512_set1_ps(1.0002f), a3 = _mm512_set1_ps(0.9998f);
  __m512 a4 = _mm512_set1_ps(1.0003f), a5 = _mm512_set1_ps(0.9997f);
  __m512 a6 = _mm512_set1_ps(1.0004f), a7 = _mm512_set1_ps(0.9996f);
  __m512 b = _mm512_set1_ps(1.00001f), c = _mm512_set1_ps(0.5f);
  for (int i = 0; i < iters; i++) {
    a0 = _mm512_fmadd_ps(a0, b, c); a1 = _mm512_fmadd_ps(a1, b, c);
    a2 = _mm512_fmadd_ps(a2, b, c); a3 = _mm512_fmadd_ps(a3, b, c);
    a4 = _mm512_fmadd_ps(a4, b, c); a5 = _mm512_fmadd_ps(a5, b, c);
    a6 = _mm512_fmadd_ps(a6, b, c); a7 = _mm512_fmadd_ps(a7, b, c);
  }
  float out[16];
  _mm512_storeu_ps(out, _mm512_add_ps(
      _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)),
      _mm512_add_ps(_mm512_add_ps(a4, a5), _mm512_add_ps(a6, a7))));
  tn_probe_sink = out[0];
  return out[0];
}
#endif
static int tn_use_avx512(long long work) {
  static int cached = -1;
  if (cached >= 0) return cached;
  if (!(__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("fma"))) {
    cached = 0;
    return 0;
  }
  const char* e = getenv("TORCHNIM_GEMM");
  if (e && !strcmp(e, "avx512")) { cached = 1; return 1; }
  if (e && !strcmp(e, "avx2")) { cached = 0; return 0; }
#if defined(__linux__)
  if (work < 2097152) return 0;
  float sink = tn_probe256(20000) + tn_probe512(10000);
  double best256 = 1e30, best512 = 1e30;
  for (int r = 0; r < 2; r++) {
    double t0, dt;
    if (r == 0) {
      t0 = tn_cpu_now(); sink += tn_probe256(200000);
      dt = tn_cpu_now() - t0; if (dt < best256) best256 = dt;
      t0 = tn_cpu_now(); sink += tn_probe512(100000);
      dt = tn_cpu_now() - t0; if (dt < best512) best512 = dt;
    } else {
      t0 = tn_cpu_now(); sink += tn_probe512(100000);
      dt = tn_cpu_now() - t0; if (dt < best512) best512 = dt;
      t0 = tn_cpu_now(); sink += tn_probe256(200000);
      dt = tn_cpu_now() - t0; if (dt < best256) best256 = dt;
    }
  }
  if (sink == 12345.678f) cached = 0;
  else cached = (best512 < best256 * 0.92) ? 1 : 0;
  if (getenv("TORCHNIM_GEMM_DEBUG"))
    fprintf(stderr, "torchnim gemm probe: avx2 %.3f ms avx512 %.3f ms"
            " -> %s\n", best256 * 1e3, best512 * 1e3,
            cached ? "avx512" : "avx2");
#else
  (void)work;
  cached = 1;
#endif
  return cached;
}
#define TN_DISPATCH(T, PFX, P512) \
static void PFX##_mm(const T* a, const T* b, T* o, int m, int k, int n) { \
  if (tn_use_avx512((long long)m * k * n)) P512##_mm_impl(a, b, o, m, k, n); \
  else PFX##_mm_impl(a, b, o, m, k, n); \
} \
static void PFX##_mmtb(const T* g, const T* b, T* o, int m, int k, int n) { \
  if (tn_use_avx512((long long)m * k * n)) P512##_mmtb_impl(g, b, o, m, k, n); \
  else PFX##_mmtb_impl(g, b, o, m, k, n); \
} \
static void PFX##_mmta(const T* a, const T* g, T* o, int m, int k, int n) { \
  if (tn_use_avx512((long long)m * k * n)) P512##_mmta_impl(a, g, o, m, k, n); \
  else PFX##_mmta_impl(a, g, o, m, k, n); \
}
TN_DISPATCH(float, tn_f32, tn512_f32)
TN_DISPATCH(double, tn_f64, tn512_f64)
#else
/* sem AVX2/FMA: mesmo desenho, microkernel escalar p/ o compilador */
#define TN_LOAD(p) (*(p))
#define TN_STORE(p, v) (*(p) = (v))
#define TN_BCAST(x) (x)
#define TN_FMADD(a, b, c) ((a) * (b) + (c))
TN_GEMM(float, tn_f32, 4, 4, 64, 256, 128, , float,
        TN_LOAD, TN_STORE, TN_BCAST, TN_FMADD)
TN_GEMM(double, tn_f64, 4, 4, 64, 256, 128, , double,
        TN_LOAD, TN_STORE, TN_BCAST, TN_FMADD)
#define TN_PLAIN(T, PFX) \
static void PFX##_mm(const T* a, const T* b, T* o, int m, int k, int n) { \
  PFX##_mm_impl(a, b, o, m, k, n); } \
static void PFX##_mmtb(const T* g, const T* b, T* o, int m, int k, int n) { \
  PFX##_mmtb_impl(g, b, o, m, k, n); } \
static void PFX##_mmta(const T* a, const T* g, T* o, int m, int k, int n) { \
  PFX##_mmta_impl(a, g, o, m, k, n); }
TN_PLAIN(float, tn_f32)
TN_PLAIN(double, tn_f64)
#endif
""".}

proc tnMmF32(a, b, o: ptr UncheckedArray[float32], m, k, n: cint)
  {.importc: "tn_f32_mm", nodecl.}
proc tnMmF64(a, b, o: ptr UncheckedArray[float64], m, k, n: cint)
  {.importc: "tn_f64_mm", nodecl.}
proc tnMmTbF32(g, b, o: ptr UncheckedArray[float32], m, k, n: cint)
  {.importc: "tn_f32_mmtb", nodecl.}
proc tnMmTbF64(g, b, o: ptr UncheckedArray[float64], m, k, n: cint)
  {.importc: "tn_f64_mmtb", nodecl.}
proc tnMmTaF32(a, g, o: ptr UncheckedArray[float32], m, k, n: cint)
  {.importc: "tn_f32_mmta", nodecl.}
proc tnMmTaF64(a, g, o: ptr UncheckedArray[float64], m, k, n: cint)
  {.importc: "tn_f64_mmta", nodecl.}

proc mmKernel*[T](a, b, o: ptr UncheckedArray[T], m, k, n: int) =
  ## o += a @ b (a [m,k], b [k,n] contíguos). Exportado para nós
  ## fundidos acumularem direto no grad, sem tensor intermediário.
  when T is float32: tnMmF32(a, b, o, m.cint, k.cint, n.cint)
  else: tnMmF64(a, b, o, m.cint, k.cint, n.cint)

proc mmTbKernel*[T](g, b, o: ptr UncheckedArray[T], m, k, n: int) =
  ## dA = dOut @ B^T acumulando em `o` (B é [k, n] contíguo).
  ## Exportado para nós fundidos (BitLinear) não materializarem
  ## a transposta do peso só para o backward.
  when T is float32: tnMmTbF32(g, b, o, m.cint, k.cint, n.cint)
  else: tnMmTbF64(g, b, o, m.cint, k.cint, n.cint)

proc mmTaKernel*[T](a, g, o: ptr UncheckedArray[T], m, k, n: int) =
  ## o += a^T @ g (a [m,k], g [m,n] contíguos). Exportado idem.
  when T is float32: tnMmTaF32(a, g, o, m.cint, k.cint, n.cint)
  else: tnMmTaF64(a, g, o, m.cint, k.cint, n.cint)

proc offsetPtr[T](p: ptr UncheckedArray[T],
                  i: int): ptr UncheckedArray[T] =
  cast[ptr UncheckedArray[T]](cast[uint](p) + uint(i * sizeof(T)))

proc matmul*[T](a, b: Tensor[T]): Tensor[T] =
  ## [..., m, k] @ [..., k, n] -> [..., m, n], com broadcast do lote.
  doAssert a.ndim >= 2 and b.ndim >= 2
  if a.device == devCuda or b.device == devCuda:
    doAssert a.device == devCuda and b.device == devCuda,
      "matmul entre CPU e CUDA: mova os dois para o mesmo device"
    let ac = contiguous(a)
    let bc = contiguous(b)
    let m = ac.shape[^2]
    let k = ac.shape[^1]
    doAssert bc.shape[^2] == k,
      &"matmul: {a.shape} @ {b.shape} não fecha"
    let n = bc.shape[^1]
    let aBatch = ac.shape[0 ..< ac.ndim - 2]
    let bBatch = bc.shape[0 ..< bc.ndim - 2]
    let batchShape = broadcastShape(aBatch, bBatch)
    let batch = numel(batchShape)
    # lote igual dos dois lados, ou um lado sem lote / lote 1 (stride 0);
    # broadcast parcial de lote (ex. [2,1] x [1,3]) não entra na v2
    let aStride = if numel(aBatch) == batch: m * k
                  elif numel(aBatch) == 1: 0
                  else: -1
    let bStride = if numel(bBatch) == batch: k * n
                  elif numel(bBatch) == 1: 0
                  else: -1
    doAssert aStride >= 0 and bStride >= 0,
      "matmul CUDA: broadcast de lote parcial não suportado"
    let outShape = batchShape & @[m, n]
    let outDev = cudabackend.devAlloc[T](batch * m * n)
    if batch == 1:
      cudabackend.tnCudaMatmul(devPtr(ac), devPtr(bc), outDev, m.cint,
                               k.cint, n.cint)
    else:
      cudabackend.tnCudaMatmulBatch(devPtr(ac), devPtr(bc), outDev,
                                    batch.cint, m.cint, k.cint, n.cint,
                                    aStride.cint, bStride.cint)
    result = fromDevData[T](outShape, outDev,
                         ac.requiresGrad or bc.requiresGrad)
    attachGraph(result, [ac, bc]):
      # lote compartilhado (stride 0) acumula no mesmo grad: lança por
      # lote p/ serializar na stream e não correr atomic no kernel
      if ac.requiresGrad:
        if batch == 1:
          cudabackend.tnCudaMatmulTb(ensureGradDev(outT), devPtr(bc),
                                     ensureGradDev(ac), m.cint, k.cint,
                                     n.cint)
        elif aStride == 0:
          for bt in 0 ..< batch:
            cudabackend.tnCudaMatmulTb(
              cudabackend.devOffset(ensureGradDev(outT), bt * m * n),
              cudabackend.devOffset(devPtr(bc), bt * bStride),
              ensureGradDev(ac), m.cint, k.cint, n.cint)
        else:
          cudabackend.tnCudaMatmulBatchTb(ensureGradDev(outT),
                                          devPtr(bc),
                                          ensureGradDev(ac),
                                          batch.cint, m.cint, k.cint,
                                          n.cint, bStride.cint,
                                          (m * k).cint)
      if bc.requiresGrad:
        if batch == 1:
          cudabackend.tnCudaMatmulTa(devPtr(ac), ensureGradDev(outT),
                                     ensureGradDev(bc), m.cint, k.cint,
                                     n.cint)
        elif bStride == 0:
          for bt in 0 ..< batch:
            cudabackend.tnCudaMatmulTa(
              cudabackend.devOffset(devPtr(ac), bt * aStride),
              cudabackend.devOffset(ensureGradDev(outT), bt * m * n),
              ensureGradDev(bc), m.cint, k.cint, n.cint)
        else:
          cudabackend.tnCudaMatmulBatchTa(devPtr(ac),
                                          ensureGradDev(outT),
                                          ensureGradDev(bc),
                                          batch.cint, m.cint, k.cint,
                                          n.cint, aStride.cint,
                                          (k * n).cint)
    return result
  when defined(torchnimMiniIa):
    let observationStart = startMatmulObservation()
  if a.ndim == 2 and b.ndim == 2 and a.isContiguous and b.isContiguous:
    # caminho rápido 2D contíguo: ponteiros crus, loop i,k,j
    let m = a.shape[0]
    let k = a.shape[1]
    doAssert b.shape[0] == k
    let n = b.shape[1]
    var data = newSeq[T](m * n)  # kernel acumula em alguns caminhos
    let ap = cast[ptr UncheckedArray[T]](addr a.storage.data[a.offset])
    let bp = cast[ptr UncheckedArray[T]](addr b.storage.data[b.offset])
    let op = cast[ptr UncheckedArray[T]](addr data[0])
    mmKernel(ap, bp, op, m, k, n)
    result = fromData(@[m, n], data, a.requiresGrad or b.requiresGrad)
    attachGraph(result, [a, b]):
      let gp = gradAddr(outT)
      let agp = gradAddr(a)
      let bgp = gradAddr(b)
      if a.requiresGrad:
        mmTbKernel(gp, bp, agp, m, k, n)   # dA = dOut @ B^T
      if b.requiresGrad:
        mmTaKernel(ap, gp, bgp, m, k, n)   # dB = A^T @ dOut
    when defined(torchnimMiniIa):
      recordMatmulObservation(observationStart, m, k, n, 1, true,
                              sizeof(T), "contiguous_2d")
    return result
  let m = a.shape[^2]
  let k = a.shape[^1]
  doAssert b.shape[^2] == k,
    &"matmul: {a.shape} @ {b.shape} não fecha"
  let n = b.shape[^1]
  let batchShape = broadcastShape(a.shape[0 ..< a.ndim - 2],
                                  b.shape[0 ..< b.ndim - 2])
  let outShape = batchShape & @[m, n]
  var data = newSeq[T](numel(outShape))
  let batches = numel(batchShape)
  if a.isContiguous and b.isContiguous:
    # caminho rápido em lote contíguo (atenção): ponteiros crus por lote
    proc batchFlat(t: Tensor[T], batchIdx: seq[int]): int =
      let tBatchDims = t.ndim - 2
      let shift = batchShape.len - tBatchDims
      var idx = newSeq[int](tBatchDims)
      for i in 0 ..< tBatchDims:
        idx[i] = if t.shape[i] == 1: 0 else: batchIdx[shift + i]
      ravel(idx, t.shape[0 ..< tBatchDims])
    let ap = a.dataPtr
    let bp = b.dataPtr
    let op = cast[ptr UncheckedArray[T]](addr data[0])
    for batch in 0 ..< batches:
      let batchIdx = unravel(batch, batchShape)
      let aBase = batchFlat(a, batchIdx) * m * k
      let bBase = batchFlat(b, batchIdx) * k * n
      let oBase = batch * m * n
      mmKernel(offsetPtr(ap, aBase), offsetPtr(bp, bBase),
               offsetPtr(op, oBase), m, k, n)
    result = fromData(outShape, data, a.requiresGrad or b.requiresGrad)
    attachGraph(result, [a, b]):
      let gp = gradAddr(outT)
      let agp = gradAddr(a)
      let bgp = gradAddr(b)
      for batch in 0 ..< batches:
        let batchIdx = unravel(batch, batchShape)
        let aBase = batchFlat(a, batchIdx) * m * k
        let bBase = batchFlat(b, batchIdx) * k * n
        let oBase = batch * m * n
        if a.requiresGrad:
          mmTbKernel(offsetPtr(gp, oBase), offsetPtr(bp, bBase),
                     offsetPtr(agp, aBase), m, k, n)
        if b.requiresGrad:
          mmTaKernel(offsetPtr(ap, aBase), offsetPtr(gp, oBase),
                     offsetPtr(bgp, bBase), m, k, n)
    when defined(torchnimMiniIa):
      recordMatmulObservation(observationStart, m, k, n, batches, true,
                              sizeof(T), "contiguous_batch")
    return result
  for batch in 0 ..< batches:
    let batchIdx = unravel(batch, batchShape)
    let aBase = batchOffset(a, batchIdx, batchShape)
    let bBase = batchOffset(b, batchIdx, batchShape)
    let oBase = batch * m * n
    for i in 0 ..< m:
      for kk in 0 ..< k:
        let aik = a.storage.data[aBase + i * a.strides[^2] +
                                 kk * a.strides[^1]]
        if aik == T(0): continue
        for j in 0 ..< n:
          data[oBase + i * n + j] += aik *
            b.storage.data[bBase + kk * b.strides[^2] + j * b.strides[^1]]
  result = fromData(outShape, data, a.requiresGrad or b.requiresGrad)
  attachGraph(result, [a, b]):
    for batch in 0 ..< batches:
      let batchIdx = unravel(batch, batchShape)
      let aBase = batchOffset(a, batchIdx, batchShape)
      let bBase = batchOffset(b, batchIdx, batchShape)
      let oBase = batch * m * n
      let aGradBase = batchGradBase(a, batchIdx, batchShape)
      let bGradBase = batchGradBase(b, batchIdx, batchShape)
      if a.requiresGrad:
        # dA = dOut @ B^T
        for i in 0 ..< m:
          for kk in 0 ..< k:
            var s = T(0)
            for j in 0 ..< n:
              s += outT.grad[oBase + i * n + j] *
                b.storage.data[bBase + kk * b.strides[^2] + j * b.strides[^1]]
            a.grad[aGradBase + i * k + kk] += s
      if b.requiresGrad:
        # dB = A^T @ dOut
        for kk in 0 ..< k:
          for i in 0 ..< m:
            let aik = a.storage.data[aBase + i * a.strides[^2] +
                                     kk * a.strides[^1]]
            if aik == T(0): continue
            for j in 0 ..< n:
              b.grad[bGradBase + kk * n + j] +=
                aik * outT.grad[oBase + i * n + j]
  when defined(torchnimMiniIa):
    recordMatmulObservation(observationStart, m, k, n, batches, false,
                            sizeof(T), "strided")

{.emit: """

/* MSE fundido CPU: soma de quadrados com parciais por tarefa +
   backward axpy. O laco Nim escalar com getFlat custava
   ~116 cpu_ms num 4096x1024 fwd+bwd. */
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
#define TN_MSE(T, NAME) \
typedef struct { \
  const T* a; const T* b; T* ga; double* partials; \
  long n; long chunk; double coef; \
} NAME##_ctx; \
static double NAME##_range(const T* a, const T* b, long begin, \
                           long end) { \
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0; \
  long i = begin; \
  for (; i + 4 <= end; i += 4) { \
    double d0 = (double)a[i] - b[i]; \
    double d1 = (double)a[i+1] - b[i+1]; \
    double d2 = (double)a[i+2] - b[i+2]; \
    double d3 = (double)a[i+3] - b[i+3]; \
    s0 += d0*d0; s1 += d1*d1; s2 += d2*d2; s3 += d3*d3; \
  } \
  for (; i < end; i++) { \
    double d = (double)a[i] - b[i]; \
    s0 += d*d; \
  } \
  return (s0 + s1) + (s2 + s3); \
} \
static void NAME##_fwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * c->chunk; \
  long end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  c->partials[task] = begin < end \
    ? NAME##_range(c->a, c->b, begin, end) : 0; \
} \
static void NAME##_bwd_range(const T* a, const T* b, T* ga, \
                             double coef, long begin, long end) { \
  for (long i = begin; i < end; i++) \
    ga[i] += (T)(coef * ((double)a[i] - b[i])); \
} \
static void NAME##_bwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * c->chunk; \
  long end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  if (begin < end) \
    NAME##_bwd_range(c->a, c->b, c->ga, c->coef, begin, end); \
} \
static int NAME##_ntasks(long n, long* chunk_out) { \
  const char* e = getenv("TORCHNIM_EW_THREADS"); \
  if (n < 2097152 || tn_gemm_threads() <= 1 || \
      (e && e[0] == '0')) { \
    *chunk_out = n; \
    return 1; \
  } \
  int want = tn_gemm_threads() * 2; \
  long chunk = (n + want - 1) / want; \
  if (chunk < 1) chunk = 1; \
  *chunk_out = chunk; \
  return (int)((n + chunk - 1) / chunk); \
} \
static double NAME##_fwd(const T* a, const T* b, long n, \
                         double* partials, int max_tasks) { \
  long chunk; \
  int ntasks = NAME##_ntasks(n, &chunk); \
  if (ntasks > max_tasks) ntasks = max_tasks; \
  NAME##_ctx c; \
  c.a = a; c.b = b; c.partials = partials; c.n = n; \
  c.chunk = (n + ntasks - 1) / ntasks; \
  if (ntasks == 1) \
    return NAME##_range(a, b, 0, n); \
  tn_parfor(NAME##_fwd_task, &c, ntasks, n); \
  double total = 0; \
  for (int t = 0; t < ntasks; t++) total += partials[t]; \
  return total; \
} \
static void NAME##_bwd(const T* a, const T* b, T* ga, \
                       double coef, long n) { \
  long chunk; \
  int ntasks = NAME##_ntasks(n, &chunk); \
  if (ntasks == 1) { \
    NAME##_bwd_range(a, b, ga, coef, 0, n); \
    return; \
  } \
  NAME##_ctx c; \
  c.a = a; c.b = b; c.ga = ga; c.coef = coef; c.n = n; \
  c.chunk = chunk; \
  tn_parfor(NAME##_bwd_task, &c, ntasks, n); \
}
TN_MSE(float, tn_mse_f32)
TN_MSE(double, tn_mse_f64)
""".}

proc tnMseFwdF32(a, b: ptr UncheckedArray[float32], n: clong,
                 partials: ptr UncheckedArray[float64],
                 maxTasks: cint): float64
  {.importc: "tn_mse_f32_fwd", nodecl.}
proc tnMseFwdF64(a, b: ptr UncheckedArray[float64], n: clong,
                 partials: ptr UncheckedArray[float64],
                 maxTasks: cint): float64
  {.importc: "tn_mse_f64_fwd", nodecl.}
proc tnMseBwdF32(a, b, ga: ptr UncheckedArray[float32],
                 coef: float64, n: clong)
  {.importc: "tn_mse_f32_bwd", nodecl.}
proc tnMseBwdF64(a, b, ga: ptr UncheckedArray[float64],
                 coef: float64, n: clong)
  {.importc: "tn_mse_f64_bwd", nodecl.}

proc mseLoss*[T](pred, target: Tensor[T]): Tensor[T] =
  doAssert pred.shape == target.shape
  if pred.device == devCuda:
    let diff = pred - target
    return mean(diff * diff)
  if pred.isContiguous and target.isContiguous:
    var partials = newSeq[float64](64)
    let total = when T is float32:
        tnMseFwdF32(pred.dataPtr, target.dataPtr, pred.numel.clong,
          cast[ptr UncheckedArray[float64]](addr partials[0]), 64)
      else:
        tnMseFwdF64(pred.dataPtr, target.dataPtr, pred.numel.clong,
          cast[ptr UncheckedArray[float64]](addr partials[0]), 64)
    result = fromData(newSeq[int](),
                      @[T(total / pred.numel.float64)],
                      pred.requiresGrad)
    attachGraph(result, [pred]):
      if pred.requiresGrad:
        let coef = float64(outT.grad[0]) * 2.0 /
                   pred.numel.float64
        when T is float32:
          tnMseBwdF32(pred.dataPtr, target.dataPtr, gradAddr(pred),
                      coef, pred.numel.clong)
        else:
          tnMseBwdF64(pred.dataPtr, target.dataPtr, gradAddr(pred),
                      coef, pred.numel.clong)
    return result
  var s = 0.0
  for i in 0 ..< pred.numel:
    let d = float64(pred.getFlat(i) - target.getFlat(i))
    s += d * d
  result = fromData(newSeq[int](),
                    @[T(s / pred.numel.float64)], pred.requiresGrad)
  attachGraph(result, [pred]):
    let n = pred.numel.float64
    for i in 0 ..< pred.numel:
      pred.grad[i] += outT.grad[0] *
        T(2.0 * float64(pred.getFlat(i) - target.getFlat(i)) / n)

# --------------------------------------------------------------------- nn

proc initLinear*[T: float32 | float64](
    inFeatures, outFeatures: int, rng: var Rand): Linear[T] =
  ## Inicialização Xavier/Glorot, como o nn.Linear do PyTorch aproxima.
  let scale = sqrt(2.0 / (inFeatures + outFeatures).float64)
  Linear[T](weight: randn[T](@[inFeatures, outFeatures], rng, scale, true),
            bias: zeros[T](@[outFeatures], true))

proc linear*(inFeatures, outFeatures: int,
             rng: var Rand): Linear[float64] =
  ## Atalho float64 de `initLinear[float64]`.
  initLinear[float64](inFeatures, outFeatures, rng)

proc forward*[T](l: Linear[T], x: Tensor[T]): Tensor[T] =
  ## x: [..., inFeatures] -> [..., outFeatures]; bias faz broadcast.
  ## Achata as dims da frente pra cair no matmul 2D rápido.
  if x.ndim == 2:
    return matmul(x, l.weight) + l.bias
  let inF = x.shape[^1]
  let outF = l.weight.shape[1]
  let flat = reshape(x, @[x.numel div inF, inF])
  reshape(matmul(flat, l.weight) + l.bias, x.shape[0 ..< x.ndim - 1] & @[outF])

proc parameters*[T](l: Linear[T]): seq[Tensor[T]] = @[l.weight, l.bias]

# ------------------------------------------------- gather / indexSelect

{.emit: """
/* gatherFlat CPU em C: forward com threads por faixa, backward
   scatter sequencial (indice repetido acumula sem corrida).
   Laco Nim custava ~23 cpu_ms em 1M indices fwd+bwd. */
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
#define TN_GATHER(T, NAME) \
typedef struct { \
  const T* src; const long* idx; T* dst; long n; long chunk; \
} NAME##_ctx; \
static void NAME##_range(const T* src, const long* idx, T* dst, \
                         long begin, long end) { \
  for (long i = begin; i < end; i++) \
    dst[i] = idx[i] >= 0 ? src[idx[i]] : (T)0; \
} \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * c->chunk; \
  long end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  if (begin < end) NAME##_range(c->src, c->idx, c->dst, begin, end); \
} \
static void NAME##_fwd(const T* src, const long* idx, T* dst, \
                       long n) { \
  const char* e = getenv("TORCHNIM_EW_THREADS"); \
  if (n < 262144 || tn_gemm_threads() <= 1 || (e && e[0] == '0')) { \
    NAME##_range(src, idx, dst, 0, n); \
    return; \
  } \
  NAME##_ctx c; \
  c.src = src; c.idx = idx; c.dst = dst; c.n = n; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (n + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_task, &c, (int)((n + c.chunk - 1) / c.chunk), n); \
} \
static void NAME##_bwd(const T* g, const long* idx, T* gx, \
                       long n) { \
  for (long i = 0; i < n; i++) \
    if (idx[i] >= 0) gx[idx[i]] += g[i]; \
}
TN_GATHER(float, tn_gather_f32)
TN_GATHER(double, tn_gather_f64)
""".}

proc tnGatherFwdF32(src: ptr UncheckedArray[float32],
                    idx: ptr UncheckedArray[clong],
                    dst: ptr UncheckedArray[float32], n: clong)
  {.importc: "tn_gather_f32_fwd", nodecl.}
proc tnGatherFwdF64(src: ptr UncheckedArray[float64],
                    idx: ptr UncheckedArray[clong],
                    dst: ptr UncheckedArray[float64], n: clong)
  {.importc: "tn_gather_f64_fwd", nodecl.}
proc tnGatherBwdF32(g: ptr UncheckedArray[float32],
                    idx: ptr UncheckedArray[clong],
                    gx: ptr UncheckedArray[float32], n: clong)
  {.importc: "tn_gather_f32_bwd", nodecl.}
proc tnGatherBwdF64(g: ptr UncheckedArray[float64],
                    idx: ptr UncheckedArray[clong],
                    gx: ptr UncheckedArray[float64], n: clong)
  {.importc: "tn_gather_f64_bwd", nodecl.}

proc gatherFlat*[T](t: Tensor[T], indices: openArray[int],
                    outShape: openArray[int]): Tensor[T] =
  ## Coleta elementos pelas posições lógicas planas; índice -1 vira zero
  ## (é assim que o padding do Conv2d entra). Backward é scatter-add,
  ## então índices repetidos acumulam gradiente. Na GPU é o im2col
  ## do Conv2d: índices sobem por chamada, scatter atômico no backward.
  doAssert indices.len == numel(outShape)
  if t.device == devCuda:
    let src = contiguous(t)
    for idx in indices:
      doAssert idx >= -1 and idx < src.numel,
        &"gatherFlat CUDA: índice {idx} fora de [0, {src.numel})"
    let idxDev = cudabackend.devUploadI32(indices)
    let outDev = cudabackend.devAlloc[T](indices.len)
    cudabackend.tnCudaGatherFlat(devPtr(src), idxDev, outDev,
                                 indices.len.cint)
    result = fromDevData[T](@outShape, outDev, src.requiresGrad)
    result.parents = @[src]
    result.devScratch.add (cast[ptr float32](idxDev), indices.len)
    let outT = result
    let nIdx = indices.len
    result.backwardFn = proc () =
      if src.requiresGrad:
        cudabackend.tnCudaGatherFlatBwd(ensureGradDev(outT), idxDev,
                                        ensureGradDev(src), nIdx.cint)
    return result
  var data = newSeqUninit[T](indices.len)
  var idxCopy = newSeq[clong](indices.len)
  for i, idx in indices: idxCopy[i] = idx.clong
  if t.isContiguous:
    let tp = cast[ptr UncheckedArray[T]](addr t.storage.data[t.offset])
    let op = cast[ptr UncheckedArray[T]](addr data[0])
    if indices.len > 0:
      when T is float32:
        tnGatherFwdF32(tp,
          cast[ptr UncheckedArray[clong]](addr idxCopy[0]), op,
          indices.len.clong)
      else:
        tnGatherFwdF64(tp,
          cast[ptr UncheckedArray[clong]](addr idxCopy[0]), op,
          indices.len.clong)
  else:
    for i, idx in indices:
      data[i] = if idx >= 0: t.getFlat(idx) else: T(0)
  result = fromData(@outShape, data, t.requiresGrad)
  attachGraph(result, [t]):
    if t.requiresGrad and idxCopy.len > 0:
      when T is float32:
        tnGatherBwdF32(gradAddr(outT),
          cast[ptr UncheckedArray[clong]](addr idxCopy[0]),
          gradAddr(t), idxCopy.len.clong)
      else:
        tnGatherBwdF64(gradAddr(outT),
          cast[ptr UncheckedArray[clong]](addr idxCopy[0]),
          gradAddr(t), idxCopy.len.clong)

{.emit: """
/* Scatter-add de linhas (backward do embedding/indexSelect):
   laco Nim elemento a elemento custava ~20 cpu_ms num
   4096x768 fwd+bwd. Sequencial de proposito: indice repetido
   acumula sem corrida. */
#define TN_SCATTER_ROWS(T, NAME) \
static void NAME(const T* __restrict__ g, \
                 const long* __restrict__ idx, \
                 T* __restrict__ gx, int nidx, int row) { \
  for (int i = 0; i < nidx; i++) { \
    T* dst = gx + idx[i] * row; \
    const T* src = g + (long)i * row; \
    for (int j = 0; j < row; j++) dst[j] += src[j]; \
  } \
}
TN_SCATTER_ROWS(float, tn_scatter_rows_f32)
TN_SCATTER_ROWS(double, tn_scatter_rows_f64)
/* Embedding paralelo: fwd copia linhas (dst disjunto por indice,
   prefetch da linha de daqui a 4); bwd particiona por FAIXA de
   idx (dst de cada tarefa e uma faixa contigua do gradiente, que
   cabe no cache; idx % nthreads espalhava o destino inteiro por
   tarefa e as tarefas brigavam pelo cache). Deterministico, sem
   atomics, ordem de acumulacao por linha identica a serial.
   TORCHNIM_EMB_OLD=1 volta p/ idx % nthreads (A/B).
   Antes serial: embedding 8192x256 Kaggle 6,6 ms contra 3,0
   do PyTorch. */
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
static void tn_prefetch_row(const void* p, long bytes) {
#if defined(__GNUC__) || defined(__clang__)
  const char* c = (const char*)p;
  for (long off = 0; off < bytes; off += 64)
    __builtin_prefetch(c + off, 0, 1);
#else
  (void)p; (void)bytes;
#endif
}
#define TN_INDEX_ROWS(T, NAME, SERIAL) \
typedef struct { \
  const T* src; const long* idx; T* dst; T* gx; \
  int nidx, row, chunk, nparts, nrows; \
} NAME##_ctx; \
static void NAME##_fwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->nidx ? begin + c->chunk : c->nidx; \
  for (int i = begin; i < end; i++) { \
    if (i + 4 < end) \
      tn_prefetch_row(c->src + c->idx[i + 4] * c->row, \
                      (long)sizeof(T) * c->row); \
    memcpy(c->dst + (long)i * c->row, \
           c->src + c->idx[i] * c->row, sizeof(T) * c->row); \
  } \
} \
static void NAME##_fwd(const T* src, const long* idx, T* dst, \
                       int nidx, int row) { \
  NAME##_ctx c; \
  c.src = src; c.idx = idx; c.dst = dst; c.nidx = nidx; \
  c.row = row; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (nidx + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_fwd_task, &c, (nidx + c.chunk - 1) / c.chunk, \
            (long long)nidx * row); \
} \
static void NAME##_bwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long lo, hi; \
  if (c->nrows > 0) { \
    lo = (long)c->nrows * task / c->nparts; \
    hi = (long)c->nrows * (task + 1) / c->nparts; \
  } else { lo = -1; hi = -1; } \
  for (int i = 0; i < c->nidx; i++) { \
    long id = c->idx[i]; \
    if (c->nrows > 0) { if (id < lo || id >= hi) continue; } \
    else if ((int)(id % c->nparts) != task) continue; \
    T* dst = c->gx + id * c->row; \
    const T* src = c->src + (long)i * c->row; \
    for (int j = 0; j < c->row; j++) dst[j] += src[j]; \
  } \
} \
static void NAME##_bwd(const T* g, const long* idx, T* gx, \
                       int nidx, int row, int nrows) { \
  int threads = tn_gemm_threads(); \
  const char* e = getenv("TORCHNIM_EW_THREADS"); \
  if (threads <= 1 || (long long)nidx * row < 262144 || \
      (e && e[0] == '0')) { \
    SERIAL(g, idx, gx, nidx, row); \
    return; \
  } \
  NAME##_ctx c; \
  c.src = g; c.idx = idx; c.gx = gx; c.nidx = nidx; c.row = row; \
  c.nparts = threads; \
  c.nrows = getenv("TORCHNIM_EMB_OLD") ? 0 : nrows; \
  tn_parfor(NAME##_bwd_task, &c, threads, \
            (long long)nidx * row * 4); \
}
TN_INDEX_ROWS(float, tn_index_rows_f32, tn_scatter_rows_f32)
TN_INDEX_ROWS(double, tn_index_rows_f64, tn_scatter_rows_f64)
""".}

proc tnIndexRowsFwdF32(src: ptr UncheckedArray[float32],
                       idx: ptr UncheckedArray[clong],
                       dst: ptr UncheckedArray[float32],
                       nidx, row: cint)
  {.importc: "tn_index_rows_f32_fwd", nodecl.}
proc tnIndexRowsFwdF64(src: ptr UncheckedArray[float64],
                       idx: ptr UncheckedArray[clong],
                       dst: ptr UncheckedArray[float64],
                       nidx, row: cint)
  {.importc: "tn_index_rows_f64_fwd", nodecl.}
proc tnIndexRowsBwdF32(g: ptr UncheckedArray[float32],
                       idx: ptr UncheckedArray[clong],
                       gx: ptr UncheckedArray[float32],
                       nidx, row, nrows: cint)
  {.importc: "tn_index_rows_f32_bwd", nodecl.}
proc tnIndexRowsBwdF64(g: ptr UncheckedArray[float64],
                       idx: ptr UncheckedArray[clong],
                       gx: ptr UncheckedArray[float64],
                       nidx, row, nrows: cint)
  {.importc: "tn_index_rows_f64_bwd", nodecl.}

proc tnScatterRowsF32(g: ptr UncheckedArray[float32],
                      idx: ptr UncheckedArray[clong],
                      gx: ptr UncheckedArray[float32],
                      nidx, row: cint)
  {.importc: "tn_scatter_rows_f32", nodecl.}
proc tnScatterRowsF64(g: ptr UncheckedArray[float64],
                      idx: ptr UncheckedArray[clong],
                      gx: ptr UncheckedArray[float64],
                      nidx, row: cint)
  {.importc: "tn_scatter_rows_f64", nodecl.}

proc indexSelect*[T](t: Tensor[T], dim: int,
                     indices: openArray[int]): Tensor[T] =
  ## Como `torch.index_select`: fatias de `dim` nos índices dados.
  ## Na GPU: dim 0 (é o embedding); índices sobem por chamada.
  let nd = normalizeDim(dim, t.ndim)
  var outShape = t.shape
  outShape[nd] = indices.len
  if t.device == devCuda:
    doAssert nd == 0, "indexSelect CUDA: só dim 0 (embedding)"
    let src = contiguous(t)
    let cols = src.numel div src.shape[0]
    for idx in indices:
      doAssert idx >= 0 and idx < src.shape[0]
    let idxDev = cudabackend.devUploadI32(indices)
    let outDev = cudabackend.devAlloc[T](indices.len * cols)
    cudabackend.tnCudaEmbedding(devPtr(src), idxDev, outDev,
                                indices.len.cint, cols.cint)
    result = fromDevData[T](outShape, outDev, src.requiresGrad)
    result.parents = @[src]
    result.devScratch.add (cast[ptr float32](idxDev), indices.len)
    let outT = result
    let nIdx = indices.len
    result.backwardFn = proc () =
      if src.requiresGrad:
        cudabackend.tnCudaEmbeddingBwd(ensureGradDev(outT), idxDev,
                                       ensureGradDev(src), nIdx.cint,
                                       cols.cint)
    return result
  if nd == 0 and t.isContiguous:
    # caminho rápido: copia linhas inteiras (é o batch do DataLoader)
    let rowSize = t.numel div t.shape[0]
    var data = newSeqUninit[T](indices.len * rowSize)
    var idxCopy = newSeq[clong](indices.len)
    for i, idx in indices:
      doAssert idx >= 0 and idx < t.shape[0]
      idxCopy[i] = idx.clong
    if indices.len > 0:
      let srcPtr = cast[ptr UncheckedArray[T]](
        addr t.storage.data[t.offset])
      let dstPtr = cast[ptr UncheckedArray[T]](addr data[0])
      let idxPtr = cast[ptr UncheckedArray[clong]](
        addr idxCopy[0])
      when T is float32:
        tnIndexRowsFwdF32(srcPtr, idxPtr, dstPtr,
                          indices.len.cint, rowSize.cint)
      else:
        tnIndexRowsFwdF64(srcPtr, idxPtr, dstPtr,
                          indices.len.cint, rowSize.cint)
    result = fromData(outShape, data, t.requiresGrad)
    attachGraph(result, [t]):
      if idxCopy.len > 0:
        when T is float32:
          tnIndexRowsBwdF32(gradAddr(outT),
            cast[ptr UncheckedArray[clong]](addr idxCopy[0]),
            gradAddr(t), idxCopy.len.cint, rowSize.cint,
            t.shape[0].cint)
        else:
          tnIndexRowsBwdF64(gradAddr(outT),
            cast[ptr UncheckedArray[clong]](addr idxCopy[0]),
            gradAddr(t), idxCopy.len.cint, rowSize.cint,
            t.shape[0].cint)
    return result
  var indexMap = newSeq[int](numel(outShape))
  for flat in 0 ..< indexMap.len:
    var idx = unravel(flat, outShape)
    idx[nd] = indices[idx[nd]]
    indexMap[flat] = ravel(idx, t.shape)
  gatherFlat(t, indexMap, outShape)

proc crossEntropyLossCuda*[T](logits: Tensor[T],
                              targets: openArray[int]): Tensor[T] =
  ## Cross-entropy média fundida na GPU: logits [N, classes].
  doAssert logits.device == devCuda and logits.ndim == 2 and
           targets.len == logits.shape[0]
  let src = contiguous(logits)
  let (rows, cols) = (src.shape[0], src.shape[1])
  for t in targets:
    doAssert t >= 0 and t < cols
  let tgtDev = cudabackend.devUploadI32(targets)
  let outDev = cudabackend.devAlloc[T](1)
  cudabackend.tnCudaCrossEntropy(devPtr(src), tgtDev, outDev,
                                 rows.cint, cols.cint)
  result = fromDevData[T](newSeq[int](), outDev, src.requiresGrad)
  result.parents = @[src]
  result.devScratch.add (cast[ptr float32](tgtDev), rows)
  let outT = result
  result.backwardFn = proc () =
    if src.requiresGrad:
      cudabackend.tnCudaCrossEntropyBwd(devPtr(src), tgtDev,
                                        ensureGradDev(outT),
                                        ensureGradDev(src), rows.cint,
                                        cols.cint)

proc tnCeFwdF32(logits: ptr UncheckedArray[float32],
                targets: ptr UncheckedArray[cint],
                probs, rowLoss: ptr UncheckedArray[float32],
                rows, cols: cint) {.importc: "tn_ce_f32_fwd", nodecl.}
proc tnCeFwdF64(logits: ptr UncheckedArray[float64],
                targets: ptr UncheckedArray[cint],
                probs, rowLoss: ptr UncheckedArray[float64],
                rows, cols: cint) {.importc: "tn_ce_f64_fwd", nodecl.}
proc tnCeBwdF32(probs: ptr UncheckedArray[float32],
                targets: ptr UncheckedArray[cint],
                gx: ptr UncheckedArray[float32], coef: float32,
                rows, cols: cint) {.importc: "tn_ce_f32_bwd", nodecl.}
proc tnCeBwdF64(probs: ptr UncheckedArray[float64],
                targets: ptr UncheckedArray[cint],
                gx: ptr UncheckedArray[float64], coef: float64,
                rows, cols: cint) {.importc: "tn_ce_f64_bwd", nodecl.}

proc tnLogSoftmaxFwdF32(x, y, probs: ptr UncheckedArray[float32],
                        rows, cols: cint)
  {.importc: "tn_logsoftmax_f32_fwd", nodecl.}
proc tnLogSoftmaxFwdF64(x, y, probs: ptr UncheckedArray[float64],
                        rows, cols: cint)
  {.importc: "tn_logsoftmax_f64_fwd", nodecl.}
proc tnLogSoftmaxBwdF32(probs, g, gx: ptr UncheckedArray[float32],
                        rows, cols: cint)
  {.importc: "tn_logsoftmax_f32_bwd", nodecl.}
proc tnLogSoftmaxBwdF64(probs, g, gx: ptr UncheckedArray[float64],
                        rows, cols: cint)
  {.importc: "tn_logsoftmax_f64_bwd", nodecl.}

proc logSoftmax*[T](a: Tensor[T], dim = -1): Tensor[T] =
  ## Estável: subtrai o max antes do exp (o gradiente do max cancela).
  ## Última dim em CPU contígua: kernel fundido um passe/linha.
  if a.device == devCpu and a.isContiguous and a.ndim >= 1 and
     normalizeDim(dim, a.ndim) == a.ndim - 1:
    let cols = a.shape[^1]
    let rows = a.numel div cols
    var data = newSeqUninit[T](a.numel)
    var probs = newSeqUninit[T](a.numel)
    when T is float32:
      tnLogSoftmaxFwdF32(a.dataPtr,
        cast[ptr UncheckedArray[T]](addr data[0]),
        cast[ptr UncheckedArray[T]](addr probs[0]),
        rows.cint, cols.cint)
    else:
      tnLogSoftmaxFwdF64(a.dataPtr,
        cast[ptr UncheckedArray[T]](addr data[0]),
        cast[ptr UncheckedArray[T]](addr probs[0]),
        rows.cint, cols.cint)
    result = fromData(a.shape, data, a.requiresGrad)
    attachGraph(result, [a]):
      if a.requiresGrad:
        when T is float32:
          tnLogSoftmaxBwdF32(
            cast[ptr UncheckedArray[T]](addr probs[0]),
            gradAddr(outT), gradAddr(a), rows.cint, cols.cint)
        else:
          tnLogSoftmaxBwdF64(
            cast[ptr UncheckedArray[T]](addr probs[0]),
            gradAddr(outT), gradAddr(a), rows.cint, cols.cint)
    return result
  let shifted = a - max(a, dim, keepdim = true)
  shifted - log(sum(exp(shifted), dim, keepdim = true))

# ------------------------------------------- suporte a ops customizadas

proc takeData*[T](t: Tensor[T]): seq[T] =
  ## Rouba o buffer de um tensor CPU contíguo descartável, sem
  ## copiar (o tensor fica vazio). Para montar nó customizado a
  ## partir de um intermediário: `node(shape, t.data, ...)` copiava
  ## a saída inteira do forward (conv/BitLinear).
  doAssert t.device == devCpu and t.isContiguous and t.offset == 0
  result = move(t.storage.data)
  t.storage.n = 0

proc node*[T](shape: openArray[int], data: sink seq[T],
              parents: openArray[Tensor[T]],
              backwardFn: proc (grad: openArray[T]) {.closure.}): Tensor[T] =
  ## Cria um nó do grafo para uma op customizada (nn, losses...).
  ## O `backwardFn` recebe o grad acumulado da saída e deve somar a
  ## contribuição em `parent.grad` de cada pai. O grad vai como
  ## `openArray` (vista explícita, sem cópia; parâmetro `seq`
  ## imutável também não copiava no Nim — conferido por endereço
  ## em 2026-12-31 — mas a vista deixa o contrato claro e impede
  ## guardar/copiar o grad sem querer dentro do nó).
  var anyGrad = false
  for p in parents:
    doAssert p.device == devCpu, "node customizado é CPU na v1"
    if p.requiresGrad: anyGrad = true
  result = fromData(@shape, move(data), anyGrad)
  attachGraph(result, parents):
    backwardFn(outT.grad)

proc crossEntropyLossCpu*[T](logits: Tensor[T],
                             targets: openArray[int]): Tensor[T] =
  ## Cross-entropy média fundida na CPU: um passe por linha,
  ## probs guardadas pro backward. logits [N, classes] contíguo.
  doAssert logits.device == devCpu and logits.ndim == 2 and
           logits.isContiguous and targets.len == logits.shape[0]
  let (rows, cols) = (logits.shape[0], logits.shape[1])
  var tgt = newSeq[cint](rows)
  for i, t in targets:
    doAssert t >= 0 and t < cols
    tgt[i] = t.cint
  var probs = newSeqUninit[T](rows * cols)
  var rowLoss = newSeqUninit[T](rows)
  when T is float32:
    tnCeFwdF32(logits.dataPtr,
               cast[ptr UncheckedArray[cint]](addr tgt[0]),
               cast[ptr UncheckedArray[T]](addr probs[0]),
               cast[ptr UncheckedArray[T]](addr rowLoss[0]),
               rows.cint, cols.cint)
  else:
    tnCeFwdF64(logits.dataPtr,
               cast[ptr UncheckedArray[cint]](addr tgt[0]),
               cast[ptr UncheckedArray[T]](addr probs[0]),
               cast[ptr UncheckedArray[T]](addr rowLoss[0]),
               rows.cint, cols.cint)
  var total = T(0)
  for v in rowLoss: total += v
  node(newSeq[int](), @[total / T(rows)], [logits],
    proc (grad: openArray[T]) =
      if logits.requiresGrad:
        let coef = grad[0] / T(rows)
        when T is float32:
          tnCeBwdF32(cast[ptr UncheckedArray[T]](addr probs[0]),
                     cast[ptr UncheckedArray[cint]](addr tgt[0]),
                     logits.gradPtr, coef, rows.cint, cols.cint)
        else:
          tnCeBwdF64(cast[ptr UncheckedArray[T]](addr probs[0]),
                     cast[ptr UncheckedArray[cint]](addr tgt[0]),
                     logits.gradPtr, coef, rows.cint, cols.cint))

# Linear+CrossEntropy fundido CPU: a cabeça do GPT fazia
# matmul(h, contiguous(w.t)) + CE — cópia transposta do peso a cada
# step (e scatter no backward), logits + probs + dlogits em três
# buffers [N, V] e grad zerado dos nós intermediários. Aqui os três
# GEMMs são os mesmos (h@w^T, dlogits@w, dlogits^T@h, acumulando
# direto nos grads), mas num buffer só: logits viram probs no lugar
# (CE in-place guarda o logit do alvo antes de sobrescrever,
# sem escalar as probs: 1/total por linha entra no backward) e
# o buffer vira dlogits no lugar. Loss idêntica à do caminho atual
# (mesma fórmula e ordem por linha); grads podem diferir em ulps
# pela ordem de soma do GEMM com a matriz não transposta.
{.emit: """
/* CE in-place p/ o linear+CE fundido: logits -> probs -> dlogits
   no mesmo buffer. Threads por linha acima de 2M elementos,
   como o CE comum. */
#define TN_CE_INPLACE(T, NAME, EXPROW, LOG) \
typedef struct { \
  T* buf; const int* targets; T* row_aux; T coef; \
  int rows, cols, chunk; \
} NAME##_ctx; \
static void NAME##_fwd_rows(T* buf, const int* targets, \
                            T* row_aux, int rows, int r0, \
                            int r1, int cols) { \
  for (int r = r0; r < r1; r++) { \
    T* lr = buf + (long)r * cols; \
    T mx = lr[0]; \
    for (int j = 1; j < cols; j++) if (lr[j] > mx) mx = lr[j]; \
    T lt = lr[targets[r]]; \
    EXPROW(lr, lr, cols, mx); \
    T total = 0; \
    for (int j = 0; j < cols; j++) total += lr[j]; \
    /* sem escalar as probs: guarda 1/total por linha e o \
       backward aplica (um passe a menos sobre o buffer) */ \
    row_aux[rows + r] = (T)1 / total; \
    row_aux[r] = (mx - lt) + LOG(total); \
  } \
} \
static void NAME##_bwd_rows(T* buf, const int* targets, \
                            const T* row_aux, int rows, \
                            T coef, int r0, int r1, int cols) { \
  for (int r = r0; r < r1; r++) { \
    T* pr = buf + (long)r * cols; \
    int t = targets[r]; \
    T inv = row_aux[rows + r]; \
    for (int j = 0; j < cols; j++) \
      pr[j] = (pr[j] * inv - (j == t ? (T)1 : (T)0)) * coef; \
  } \
} \
static void NAME##_fwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin < end) \
    NAME##_fwd_rows(c->buf, c->targets, c->row_aux, c->rows, \
                    begin, end, c->cols); \
} \
static void NAME##_bwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin < end) \
    NAME##_bwd_rows(c->buf, c->targets, c->row_aux, c->rows, \
                    c->coef, begin, end, c->cols); \
} \
static void NAME##_fwd(T* buf, const int* targets, T* row_aux, \
                       int rows, int cols) { \
  long long elems = (long long)rows * cols; \
  if (elems < 2097152 || tn_gemm_threads() <= 1 || \
      !tn_ew_threads_ok()) { \
    NAME##_fwd_rows(buf, targets, row_aux, rows, 0, rows, cols); \
    return; \
  } \
  NAME##_ctx c; \
  c.buf = buf; c.targets = targets; c.row_aux = row_aux; \
  c.rows = rows; c.cols = cols; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (rows + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_fwd_task, &c, (rows + c.chunk - 1) / c.chunk, \
            elems); \
} \
static void NAME##_bwd(T* buf, const int* targets, \
                       const T* row_aux, T coef, int rows, \
                       int cols) { \
  long long elems = (long long)rows * cols; \
  if (elems < 2097152 || tn_gemm_threads() <= 1 || \
      !tn_ew_threads_ok()) { \
    NAME##_bwd_rows(buf, targets, row_aux, rows, coef, 0, rows, \
                    cols); \
    return; \
  } \
  NAME##_ctx c; \
  c.buf = buf; c.targets = targets; c.row_aux = (T*)row_aux; \
  c.coef = coef; c.rows = rows; c.cols = cols; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (rows + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_bwd_task, &c, (rows + c.chunk - 1) / c.chunk, \
            elems); \
}
TN_CE_INPLACE(float, tn_ceip_f32, tn_softmax_exp_f32, logf)
TN_CE_INPLACE(double, tn_ceip_f64, tn_softmax_exp_f64, log)
""".}

proc tnCeIpFwdF32(buf: ptr UncheckedArray[float32],
                  targets: ptr UncheckedArray[cint],
                  rowLoss: ptr UncheckedArray[float32],
                  rows, cols: cint)
  {.importc: "tn_ceip_f32_fwd", nodecl.}
proc tnCeIpFwdF64(buf: ptr UncheckedArray[float64],
                  targets: ptr UncheckedArray[cint],
                  rowLoss: ptr UncheckedArray[float64],
                  rows, cols: cint)
  {.importc: "tn_ceip_f64_fwd", nodecl.}
proc tnCeIpBwdF32(buf: ptr UncheckedArray[float32],
                  targets: ptr UncheckedArray[cint],
                  rowAux: ptr UncheckedArray[float32],
                  coef: float32, rows, cols: cint)
  {.importc: "tn_ceip_f32_bwd", nodecl.}
proc tnCeIpBwdF64(buf: ptr UncheckedArray[float64],
                  targets: ptr UncheckedArray[cint],
                  rowAux: ptr UncheckedArray[float64],
                  coef: float64, rows, cols: cint)
  {.importc: "tn_ceip_f64_bwd", nodecl.}

proc linearCrossEntropyLoss*[T](x, weight: Tensor[T],
                                targets: openArray[int]): Tensor[T] =
  ## Cross-entropy média da cabeça linear, fundida: equivale a
  ## `crossEntropyLoss(matmul(x, contiguous(weight.t)), targets)`,
  ## com x [N, C] e weight [classes, C] (layout do embedding /
  ## cabeça amarrada, diferente do Linear [in, out]; sem bias).
  ## CPU contíguo roda fundido num buffer [N, classes] só; fora
  ## disso cai na composição (contiguous preserva o autograd; na
  ## GPU, matmul + CE fundida da GPU).
  doAssert x.ndim == 2 and weight.ndim == 2 and
           x.shape[1] == weight.shape[1] and
           targets.len == x.shape[0],
    &"linearCrossEntropyLoss: x {x.shape} weight {weight.shape} " &
    &"targets {targets.len}"
  if x.device == devCuda or weight.device == devCuda:
    doAssert x.device == devCuda and weight.device == devCuda,
      "linearCrossEntropyLoss entre CPU e CUDA: mova os dois"
    return crossEntropyLossCuda(
      matmul(x, contiguous(weight.t)), targets)
  if not x.isContiguous or not weight.isContiguous:
    return linearCrossEntropyLoss(contiguous(x),
                                  contiguous(weight), targets)
  let (rows, cols, vocab) = (x.shape[0], x.shape[1], weight.shape[0])
  var tgt = newSeq[cint](rows)
  for i, t in targets:
    doAssert t >= 0 and t < vocab
    tgt[i] = t.cint
  var buf = newSeq[T](rows * vocab)  # GEMM acumula: nasce zerado
  let xp = cast[ptr UncheckedArray[T]](addr x.storage.data[x.offset])
  let wp = cast[ptr UncheckedArray[T]](
    addr weight.storage.data[weight.offset])
  let bp = cast[ptr UncheckedArray[T]](addr buf[0])
  mmTbKernel(xp, wp, bp, rows, vocab, cols)  # logits = x @ weight^T
  var rowAux = newSeqUninit[T](2 * rows)  # [loss | 1/total]
  when T is float32:
    tnCeIpFwdF32(bp, cast[ptr UncheckedArray[cint]](addr tgt[0]),
                 cast[ptr UncheckedArray[T]](addr rowAux[0]),
                 rows.cint, vocab.cint)
  else:
    tnCeIpFwdF64(bp, cast[ptr UncheckedArray[cint]](addr tgt[0]),
                 cast[ptr UncheckedArray[T]](addr rowAux[0]),
                 rows.cint, vocab.cint)
  var total = T(0)
  for i in 0 ..< rows: total += rowAux[i]
  node(newSeq[int](), @[total / T(rows)], [x, weight],
    proc (grad: openArray[T]) =
      if x.requiresGrad or weight.requiresGrad:
        # bp recalculado de buf: a closure precisa segurar o seq,
        # não só o ponteiro cru (senão o buffer morre no retorno)
        let bp = cast[ptr UncheckedArray[T]](addr buf[0])
        let coef = grad[0] / T(rows)
        when T is float32:
          tnCeIpBwdF32(bp,
                       cast[ptr UncheckedArray[cint]](addr tgt[0]),
                       cast[ptr UncheckedArray[T]](addr rowAux[0]),
                       coef, rows.cint, vocab.cint)
        else:
          tnCeIpBwdF64(bp,
                       cast[ptr UncheckedArray[cint]](addr tgt[0]),
                       cast[ptr UncheckedArray[T]](addr rowAux[0]),
                       coef, rows.cint, vocab.cint)
        if x.requiresGrad:
          ensureGrad(x)
          mmKernel(bp, wp, gradAddr(x), rows, vocab, cols)
        if weight.requiresGrad:
          ensureGrad(weight)
          mmTaKernel(bp, xp, gradAddr(weight), rows, vocab, cols))

proc dataPtr*[T](t: Tensor[T]): ptr UncheckedArray[T] =
  ## Ponteiro cru pros dados CPU (tensor contíguo). Para kernels CPU.
  doAssert t.device == devCpu, "dataPtr é CPU; tensor está na GPU"
  doAssert t.isContiguous
  cast[ptr UncheckedArray[T]](addr t.storage.data[t.offset])

proc gradPtr*[T](t: Tensor[T]): ptr UncheckedArray[T] =
  ## Ponteiro cru pro gradiente CPU (materializa zerado se preciso).
  if t.device == devCuda:
    syncGrad(t)
  ensureGrad(t)
  if t.grad.len == 0:
    return nil
  gradAddr(t)

proc dataPtrCuda*[T](t: Tensor[T]): ptr T =
  ## Ponteiro cru pros dados na GPU (tensor contíguo). P/ otimizadores.
  devPtr(t)

proc gradDevPtr*[T](t: Tensor[T]): ptr T =
  ## Ponteiro cru pro gradiente na GPU (aloca zerado se preciso).
  ensureGradDev(t)
