## Backend CUDA do torchnim: FFI para cudart + kernels próprios.
##
## Os kernels vivem em `kernels.cu` (mesma pasta) e são compilados como
## biblioteca compartilhada. Tudo é carregado com dlopen preguiçoso na
## primeira chamada CUDA: importar torchnim e rodar na CPU não exige
## GPU, CUDA toolkit nem as bibliotecas presentes.
##
## Build da lib (ex.: no Colab com T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   LD_LIBRARY_PATH=. ./seu_programa
##
## Só float32 nas ops despachadas para GPU. Alocações passam por um
## cache com free-list por bucket potência de 2 (reuso só do bucket
## exato): `devFree` devolve o bloco ao cache em vez de `cudaFree`,
## então treino longo reusa a memória dos intermediários liberados
## no fim do backward/freeGraph em vez de vazar até estourar a GPU.

import std/[dynlib, tables]

type CudaError = cint

const
  HostToDevice = 1.cint
  DeviceToHost = 2.cint
  DeviceToDevice = 3.cint

# ------------------------------------------------------ dlopen preguiçoso

type
  CudaMallocFn = proc (p: ptr pointer, size: csize_t): CudaError {.cdecl.}
  CudaFreeFn = proc (p: pointer): CudaError {.cdecl.}
  CudaMemcpyFn = proc (dst, src: pointer, size: csize_t,
                       kind: cint): CudaError {.cdecl.}
  CudaMemsetFn = proc (p: pointer, v: cint, size: csize_t): CudaError {.cdecl.}
  CudaSyncFn = proc (): CudaError {.cdecl.}
  CudaErrStrFn = proc (e: CudaError): cstring {.cdecl.}
  CudaCountFn = proc (count: ptr cint): CudaError {.cdecl.}
  CudaMemInfoFn = proc (free, total: ptr csize_t): CudaError {.cdecl.}

var
  cudartLib: LibHandle
  pMalloc: CudaMallocFn
  pFree: CudaFreeFn
  pMemcpy: CudaMemcpyFn
  pMemset: CudaMemsetFn
  pSync: CudaSyncFn
  pErrStr: CudaErrStrFn
  pCount: CudaCountFn
  pMemInfo: CudaMemInfoFn

proc loadCudart(): bool =
  if cudartLib != nil:
    return true
  for name in ["libcudart.so", "libcudart.so.12", "libcudart.so.13",
               "/usr/local/cuda/lib64/libcudart.so",
               "/usr/local/cuda/lib64/libcudart.so.13",
               "/usr/local/cuda/lib64/libcudart.so.12"]:
    cudartLib = loadLib(name)
    if cudartLib != nil:
      break
  if cudartLib == nil:
    return false
  pMalloc = cast[CudaMallocFn](cudartLib.symAddr("cudaMalloc"))
  pFree = cast[CudaFreeFn](cudartLib.symAddr("cudaFree"))
  pMemcpy = cast[CudaMemcpyFn](cudartLib.symAddr("cudaMemcpy"))
  pMemset = cast[CudaMemsetFn](cudartLib.symAddr("cudaMemset"))
  pSync = cast[CudaSyncFn](cudartLib.symAddr("cudaDeviceSynchronize"))
  pErrStr = cast[CudaErrStrFn](cudartLib.symAddr("cudaGetErrorString"))
  pCount = cast[CudaCountFn](cudartLib.symAddr("cudaGetDeviceCount"))
  pMemInfo = cast[CudaMemInfoFn](cudartLib.symAddr("cudaMemGetInfo"))
  pMalloc != nil and pMemcpy != nil and pCount != nil

proc requireCudart() =
  if not loadCudart():
    raise newException(IOError,
      "libcudart.so não encontrada (CUDA toolkit ausente?)")

proc checkCuda*(e: CudaError, what: string) =
  if e != 0:
    let msg = if pErrStr != nil: $pErrStr(e) else: "erro " & $e
    raise newException(IOError, what & ": " & msg)

proc cudaAvailable*(): bool =
  if not loadCudart():
    return false
  var count: cint
  try:
    checkCuda pCount(addr count), "cudaGetDeviceCount"
    count > 0
  except CatchableError:
    false

# --------------------------------------------------- allocator com cache
# Free-list por bucket potência de 2 (em elementos float32), reuso
# SOMENTE do bucket exato. devFree não chama cudaFree: o bloco volta
# p/ reuso com a capacidade real registrada na alocação.
# devEmptyCache devolve tudo ao driver.
#
# Por que não best-fit (menor bloco que caiba)? No treino do GPT, as
# alocações escalares (loss da CE, ones do backward) acontecem com
# quase todos os blocos exatos vivos e o best-fit entregava um bloco
# grande (ex.: 2 MiB de ativação) p/ 1 elemento; no devFree o bloco
# voltava registrado pelo bucket do pedido (256) ou nem voltava
# (loss raiz), então o step seguinte fazia cudaMalloc novo p/ a
# ativação: ~2 MiB/step de crescimento com o cache "estável".
# Bucket exato é o size-class clássico: escalar reusa bloco escalar,
# ativação reusa ativação, e o total de cudaMalloc estabiliza.

var
  freeList: seq[tuple[p: ptr float32, cap: int]]
  liveCaps: Table[uint, int]  ## ptr -> cap real, p/ blocos fora do cache
  liveBytesTotal: int
  mallocBlocksTotal: int      ## cudaMalloc de verdade, acumulado
  mallocBytesTotal: int

proc bucketCap(n: int): int =
  result = 256
  while result < n:
    result *= 2

proc devAlloc*(n: int): ptr float32 =
  requireCudart()
  let cap = bucketCap(max(n, 1))
  for i, blk in freeList:
    if blk.cap == cap:
      result = blk.p
      freeList.delete(i)
      liveCaps[cast[uint](result)] = cap
      liveBytesTotal += cap * 4
      return result
  var p: pointer
  checkCuda pMalloc(addr p, csize_t(cap * 4)), "cudaMalloc"
  inc mallocBlocksTotal
  mallocBytesTotal += cap * 4
  result = cast[ptr float32](p)
  liveCaps[cast[uint](result)] = cap
  liveBytesTotal += cap * 4

proc devFree*(p: ptr float32, n: int) =
  ## Devolve o bloco ao cache (não ao driver), com a capacidade real
  ## registrada na alocação (`n` é só conferência do chamador).
  ## Ponteiro desconhecido (double-free) é ignorado p/ não entregar
  ## o mesmo bloco duas vezes.
  if p == nil:
    return
  let key = cast[uint](p)
  if key notin liveCaps:
    return
  let cap = liveCaps[key]
  liveCaps.del(key)
  liveBytesTotal -= cap * 4
  freeList.add (p, cap)

proc devCacheStats*(): tuple[blocks, bytes, liveBlocks, liveBytes,
                              mallocBlocks, mallocBytes: int] =
  ## `blocks`/`bytes`: parados no cache. `liveBlocks`/`liveBytes`:
  ## alocados e ainda fora do cache (parâmetros, estado do
  ## otimizador, intermediários do step corrente — se isto cresce
  ## step a step, há vazamento de verdade). `mallocBlocks`/
  ## `mallocBytes`: cudaMalloc acumulado; depois do warmup de um
  ## treino com shapes fixos tem que ficar plano.
  result.blocks = freeList.len
  for blk in freeList:
    result.bytes += blk.cap * 4
  result.liveBlocks = liveCaps.len
  result.liveBytes = liveBytesTotal
  result.mallocBlocks = mallocBlocksTotal
  result.mallocBytes = mallocBytesTotal

proc devEmptyCache*() =
  if loadCudart():
    for blk in freeList:
      discard pFree(blk.p)
  freeList.setLen(0)

proc devMemInfo*(): tuple[freeBytes: int, totalBytes: int] =
  requireCudart()
  var freeB, totalB: csize_t
  checkCuda pMemInfo(addr freeB, addr totalB), "cudaMemGetInfo"
  (int(freeB), int(totalB))

proc devUpload*(data: openArray[float32]): ptr float32 =
  result = devAlloc(data.len)
  if data.len > 0:
    checkCuda pMemcpy(result, unsafeAddr data[0],
                      csize_t(data.len * 4), HostToDevice),
              "cudaMemcpy H2D"

proc devDownload*(p: ptr float32, n: int): seq[float32] =
  requireCudart()
  result = newSeq[float32](n)
  if n > 0:
    checkCuda pMemcpy(addr result[0], p, csize_t(n * 4), DeviceToHost),
              "cudaMemcpy D2H"

proc devCopy*(dst, src: ptr float32, n: int) =
  requireCudart()
  if n > 0:
    checkCuda pMemcpy(dst, src, csize_t(n * 4), DeviceToDevice),
              "cudaMemcpy D2D"

proc devZero*(p: ptr float32, n: int) =
  requireCudart()
  if n > 0:
    checkCuda pMemset(p, 0, csize_t(n * 4)), "cudaMemset"

proc devSync*() =
  requireCudart()
  checkCuda pSync(), "cudaDeviceSynchronize"

proc devOffset*(p: ptr float32, i: int): ptr float32 =
  cast[ptr float32](cast[uint](p) + uint(i * 4))

proc devUploadAt*(p: ptr float32, offset: int, v: float32) =
  requireCudart()
  var tmp = v
  checkCuda pMemcpy(devOffset(p, offset), addr tmp, csize_t(4),
                    HostToDevice), "cudaMemcpy H2D (1 elem)"

proc devDownloadAt*(p: ptr float32, offset: int): float32 =
  requireCudart()
  checkCuda pMemcpy(addr result, devOffset(p, offset), csize_t(4),
                    DeviceToHost), "cudaMemcpy D2H (1 elem)"

proc devUploadI32*(data: openArray[int]): ptr int32 =
  ## Índices (embedding/targets) sobem como int32, reusando o cache.
  result = cast[ptr int32](devAlloc(data.len))
  if data.len > 0:
    var tmp = newSeq[int32](data.len)
    for i, v in data: tmp[i] = int32(v)
    checkCuda pMemcpy(result, addr tmp[0], csize_t(data.len * 4),
                      HostToDevice), "cudaMemcpy H2D (int32)"

proc devFreeI32*(p: ptr int32, n: int) =
  devFree(cast[ptr float32](p), n)

# ---------------------------------------------------------- launchers
# op/mode seguem a mesma numeração dos kernels CPU em tensor.nim.
# Carregados de libtorchnim_cuda.so na primeira chamada.

type
  BinaryFn = proc (op, mode: cint, a, b, o: ptr float32,
                   n, modv: cint) {.cdecl.}
  BinaryBwdFn = proc (op, mode: cint, a, b, g, ga, gb: ptr float32,
                      n, modv, needA, needB: cint) {.cdecl.}
  UnaryFn = proc (op: cint, a, o: ptr float32, n: cint,
                  scalar: float32) {.cdecl.}
  UnaryBwdFn = proc (op: cint, a, g, ga: ptr float32, n: cint,
                     scalar: float32) {.cdecl.}
  SoftmaxFn = proc (a, o: ptr float32, rows, last: cint) {.cdecl.}
  SoftmaxBwdFn = proc (o, g, ga: ptr float32, rows, last: cint) {.cdecl.}
  MatmulFn = proc (a, b, o: ptr float32, m, k, n: cint) {.cdecl.}
  ReduceLastFn = proc (a, o: ptr float32, rows, last: cint,
                       scale: float32) {.cdecl.}
  ReduceAllFn = proc (a, o: ptr float32, n: cint, scale: float32) {.cdecl.}
  FillFn = proc (o: ptr float32, n: cint, v: float32) {.cdecl.}
  AxpyFn = proc (a: float32, x, y: ptr float32, n: cint) {.cdecl.}
  MatmulBatchFn = proc (a, b, o: ptr float32, batch, m, k, n: cint,
                        aStride, bStride: cint) {.cdecl.}
  StridedCopyFn = proc (src, dst: ptr float32, n, ndim: cint,
                        s0, s1, s2, s3: cint, st0, st1, st2, st3: cint,
                        offset: cint) {.cdecl.}
  ViewScatterFn = proc (g, parentGrad: ptr float32, n: cint,
                        vNdim: cint, vs0, vs1, vs2, vs3: cint,
                        vst0, vst1, vst2, vst3: cint, vOffset: cint,
                        pNdim: cint, ps0, ps1, ps2, ps3: cint,
                        pst0, pst1, pst2, pst3: cint,
                        pOffset: cint) {.cdecl.}
  EmbeddingFn = proc (w: ptr float32, idx: ptr int32, o: ptr float32,
                      n, cols: cint) {.cdecl.}
  GatherFlatFn = proc (a: ptr float32, idx: ptr int32, o: ptr float32,
                       n: cint) {.cdecl.}
  CrossEntropyFn = proc (logits: ptr float32, targets: ptr int32,
                         outp: ptr float32, rows, cols: cint) {.cdecl.}
  CrossEntropyBwdFn = proc (logits: ptr float32, targets: ptr int32,
                            gOut, grad: ptr float32,
                            rows, cols: cint) {.cdecl.}
  AdamFn = proc (p, g, m, v: ptr float32, n: cint, lr, beta1, beta2,
                 eps, weightDecay, bc1, bc2: float32,
                 adamw: cint) {.cdecl.}
  MegaTrainFn = proc (corpus: ptr int32, corpusLen, vocab, batch, ctx,
                      embd, layers, heads, steps: cint,
                      seed: cuint, lr, weightDecay: float32,
                      w, g, m, v, acts, scratch, losses: ptr float32,
                      idx, targets, starts: ptr int32,
                      outBlocks: ptr cint): cint {.cdecl.}
  MegaSizeFn = proc (batch, ctx, embd, layers, heads,
                     vocab: cint): cint {.cdecl.}
  MegaParamFn = proc (vocab, ctx, embd, layers: cint): cint {.cdecl.}

var
  kernelLib: LibHandle
  pBinary: BinaryFn
  pBinaryBwd: BinaryBwdFn
  pUnary: UnaryFn
  pUnaryBwd: UnaryBwdFn
  pSoftmax: SoftmaxFn
  pSoftmaxBwd: SoftmaxBwdFn
  pMatmul: MatmulFn
  pMatmulTb: MatmulFn
  pMatmulTa: MatmulFn
  pReduceLast: ReduceLastFn
  pReduceAll: ReduceAllFn
  pBcastLast: ReduceLastFn
  pBcastAll: ReduceAllFn
  pFill: FillFn
  pAxpy: AxpyFn
  pMatmulBatch: MatmulBatchFn
  pMatmulBatchTb: MatmulBatchFn
  pMatmulBatchTa: MatmulBatchFn
  pStridedCopy: StridedCopyFn
  pViewScatter: ViewScatterFn
  pEmbedding: EmbeddingFn
  pEmbeddingBwd: EmbeddingFn
  pGatherFlat: GatherFlatFn
  pGatherFlatBwd: GatherFlatFn
  pCrossEntropy: CrossEntropyFn
  pCrossEntropyBwd: CrossEntropyBwdFn
  pAdam: AdamFn
  pMegaTrain: MegaTrainFn
  pMegaActFloats: MegaSizeFn
  pMegaScratchFloats: MegaSizeFn
  pMegaParamFloats: MegaParamFn

proc requireKernels() =
  requireCudart()
  if kernelLib != nil:
    return
  for name in ["libtorchnim_cuda.so", "./libtorchnim_cuda.so"]:
    kernelLib = loadLib(name)
    if kernelLib != nil:
      break
  if kernelLib == nil:
    raise newException(IOError,
      "libtorchnim_cuda.so não encontrada; compile com " &
      "nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC " &
      "src/torchnim/kernels.cu -o libtorchnim_cuda.so " &
      "e rode com LD_LIBRARY_PATH=. ")
  template sym[T](name: string): T =
    cast[T](kernelLib.symAddr(name))
  pBinary = sym[BinaryFn]("tnCudaBinary")
  pBinaryBwd = sym[BinaryBwdFn]("tnCudaBinaryBwd")
  pUnary = sym[UnaryFn]("tnCudaUnary")
  pUnaryBwd = sym[UnaryBwdFn]("tnCudaUnaryBwd")
  pSoftmax = sym[SoftmaxFn]("tnCudaSoftmax")
  pSoftmaxBwd = sym[SoftmaxBwdFn]("tnCudaSoftmaxBwd")
  pMatmul = sym[MatmulFn]("tnCudaMatmul")
  pMatmulTb = sym[MatmulFn]("tnCudaMatmulTb")
  pMatmulTa = sym[MatmulFn]("tnCudaMatmulTa")
  pReduceLast = sym[ReduceLastFn]("tnCudaReduceLast")
  pReduceAll = sym[ReduceAllFn]("tnCudaReduceAll")
  pBcastLast = sym[ReduceLastFn]("tnCudaBroadcastGradLast")
  pBcastAll = sym[ReduceAllFn]("tnCudaBroadcastGradAll")
  pFill = sym[FillFn]("tnCudaFill")
  pAxpy = sym[AxpyFn]("tnCudaAxpy")
  pMatmulBatch = sym[MatmulBatchFn]("tnCudaMatmulBatch")
  pMatmulBatchTb = sym[MatmulBatchFn]("tnCudaMatmulBatchTb")
  pMatmulBatchTa = sym[MatmulBatchFn]("tnCudaMatmulBatchTa")
  pStridedCopy = sym[StridedCopyFn]("tnCudaStridedCopy")
  pViewScatter = sym[ViewScatterFn]("tnCudaViewScatterBwd")
  pEmbedding = sym[EmbeddingFn]("tnCudaEmbedding")
  pEmbeddingBwd = sym[EmbeddingFn]("tnCudaEmbeddingBwd")
  pGatherFlat = sym[GatherFlatFn]("tnCudaGatherFlat")
  pGatherFlatBwd = sym[GatherFlatFn]("tnCudaGatherFlatBwd")
  pCrossEntropy = sym[CrossEntropyFn]("tnCudaCrossEntropy")
  pCrossEntropyBwd = sym[CrossEntropyBwdFn]("tnCudaCrossEntropyBwd")
  pAdam = sym[AdamFn]("tnCudaAdam")
  pMegaTrain = sym[MegaTrainFn]("tnCudaMegaTrain")
  pMegaActFloats = sym[MegaSizeFn]("tnCudaMegaActFloats")
  pMegaScratchFloats = sym[MegaSizeFn]("tnCudaMegaScratchFloats")
  pMegaParamFloats = sym[MegaParamFn]("tnCudaMegaParamFloats")

proc tnCudaBinary*(op, mode: cint, a, b, o: ptr float32, n, modv: cint) =
  requireKernels(); pBinary(op, mode, a, b, o, n, modv)

proc tnCudaBinaryBwd*(op, mode: cint, a, b, g, ga, gb: ptr float32,
                      n, modv: cint, needA, needB: cint) =
  requireKernels()
  pBinaryBwd(op, mode, a, b, g, ga, gb, n, modv, needA, needB)

proc tnCudaUnary*(op: cint, a, o: ptr float32, n: cint, scalar: float32) =
  requireKernels(); pUnary(op, a, o, n, scalar)

proc tnCudaUnaryBwd*(op: cint, a, g, ga: ptr float32, n: cint,
                     scalar: float32) =
  requireKernels(); pUnaryBwd(op, a, g, ga, n, scalar)

proc tnCudaSoftmax*(a, o: ptr float32, rows, last: cint) =
  requireKernels(); pSoftmax(a, o, rows, last)

proc tnCudaSoftmaxBwd*(o, g, ga: ptr float32, rows, last: cint) =
  requireKernels(); pSoftmaxBwd(o, g, ga, rows, last)

proc tnCudaMatmul*(a, b, o: ptr float32, m, k, n: cint) =
  requireKernels(); pMatmul(a, b, o, m, k, n)

proc tnCudaMatmulTb*(g, b, ga: ptr float32, m, k, n: cint) =
  requireKernels(); pMatmulTb(g, b, ga, m, k, n)

proc tnCudaMatmulTa*(a, g, gb: ptr float32, m, k, n: cint) =
  requireKernels(); pMatmulTa(a, g, gb, m, k, n)

proc tnCudaReduceLast*(a, o: ptr float32, rows, last: cint,
                       scale: float32) =
  requireKernels(); pReduceLast(a, o, rows, last, scale)

proc tnCudaReduceAll*(a, o: ptr float32, n: cint, scale: float32) =
  requireKernels(); pReduceAll(a, o, n, scale)

proc tnCudaBroadcastGradLast*(g, ga: ptr float32, rows, last: cint,
                              scale: float32) =
  requireKernels(); pBcastLast(g, ga, rows, last, scale)

proc tnCudaBroadcastGradAll*(g, ga: ptr float32, n: cint, scale: float32) =
  requireKernels(); pBcastAll(g, ga, n, scale)

proc tnCudaFill*(o: ptr float32, n: cint, v: float32) =
  requireKernels(); pFill(o, n, v)

proc tnCudaAxpy*(a: float32, x, y: ptr float32, n: cint) =
  requireKernels(); pAxpy(a, x, y, n)

proc tnCudaMatmulBatch*(a, b, o: ptr float32, batch, m, k, n: cint,
                        aStride, bStride: cint) =
  requireKernels()
  pMatmulBatch(a, b, o, batch, m, k, n, aStride, bStride)

proc tnCudaMatmulBatchTb*(g, b, ga: ptr float32, batch, m, k, n: cint,
                          bStride, gaStride: cint) =
  requireKernels()
  pMatmulBatchTb(g, b, ga, batch, m, k, n, bStride, gaStride)

proc tnCudaMatmulBatchTa*(a, g, gb: ptr float32, batch, m, k, n: cint,
                          aStride, gbStride: cint) =
  requireKernels()
  pMatmulBatchTa(a, g, gb, batch, m, k, n, aStride, gbStride)

proc tnCudaStridedCopy*(src, dst: ptr float32, n: int,
                        shape, strides: openArray[int], offset: int) =
  ## shape/strides até 4 dims (preenche com 1/0 nas que faltam).
  requireKernels()
  var sh = [1.cint, 1, 1, 1]
  var st = [0.cint, 0, 0, 0]
  for i in 0 ..< min(shape.len, 4):
    sh[i] = shape[i].cint
    st[i] = strides[i].cint
  pStridedCopy(src, dst, n.cint, shape.len.cint, sh[0], sh[1], sh[2],
               sh[3], st[0], st[1], st[2], st[3], offset.cint)

proc tnCudaViewScatterBwd*(g, parentGrad: ptr float32, n: int,
                           vShape, vStrides: openArray[int],
                           vOffset: int, pShape, pStrides: openArray[int],
                           pOffset: int) =
  requireKernels()
  var vs = [1.cint, 1, 1, 1]
  var vst = [0.cint, 0, 0, 0]
  var ps = [1.cint, 1, 1, 1]
  var pst = [0.cint, 0, 0, 0]
  for i in 0 ..< min(vShape.len, 4):
    vs[i] = vShape[i].cint
    vst[i] = vStrides[i].cint
  for i in 0 ..< min(pShape.len, 4):
    ps[i] = pShape[i].cint
    pst[i] = pStrides[i].cint
  pViewScatter(g, parentGrad, n.cint, vShape.len.cint, vs[0], vs[1],
               vs[2], vs[3], vst[0], vst[1], vst[2], vst[3],
               vOffset.cint, pShape.len.cint, ps[0], ps[1], ps[2],
               ps[3], pst[0], pst[1], pst[2], pst[3], pOffset.cint)

proc tnCudaEmbedding*(w: ptr float32, idx: ptr int32, o: ptr float32,
                      n, cols: cint) =
  requireKernels(); pEmbedding(w, idx, o, n, cols)

proc tnCudaEmbeddingBwd*(g: ptr float32, idx: ptr int32,
                         gradW: ptr float32, n, cols: cint) =
  requireKernels(); pEmbeddingBwd(g, idx, gradW, n, cols)

proc tnCudaGatherFlat*(a: ptr float32, idx: ptr int32, o: ptr float32,
                       n: cint) =
  requireKernels(); pGatherFlat(a, idx, o, n)

proc tnCudaGatherFlatBwd*(g: ptr float32, idx: ptr int32,
                          ga: ptr float32, n: cint) =
  requireKernels(); pGatherFlatBwd(g, idx, ga, n)

proc tnCudaCrossEntropy*(logits: ptr float32, targets: ptr int32,
                         outp: ptr float32, rows, cols: cint) =
  requireKernels(); pCrossEntropy(logits, targets, outp, rows, cols)

proc tnCudaCrossEntropyBwd*(logits: ptr float32, targets: ptr int32,
                            gOut, grad: ptr float32, rows, cols: cint) =
  requireKernels(); pCrossEntropyBwd(logits, targets, gOut, grad, rows, cols)

proc tnCudaAdam*(p, g, m, v: ptr float32, n: cint, lr, beta1, beta2, eps,
                 weightDecay, bc1, bc2: float32, adamw: cint) =
  requireKernels()
  pAdam(p, g, m, v, n, lr, beta1, beta2, eps, weightDecay, bc1, bc2, adamw)

# ------------------------------------------------- megakernel persistente
# Um launch cooperativo executa N steps inteiros na GPU (ver
# kernels.cu, seção megakernel, e torchnim/mega para a API de treino).

proc tnCudaMegaActFloats*(batch = 32, ctx = 128, embd = 128,
                          layers = 4, heads = 4, vocab = 128): int =
  requireKernels()
  int(pMegaActFloats(batch.cint, ctx.cint, embd.cint, layers.cint,
                     heads.cint, vocab.cint))

proc tnCudaMegaScratchFloats*(batch = 32, ctx = 128, embd = 128,
                              layers = 4, heads = 4,
                              vocab = 128): int =
  requireKernels()
  int(pMegaScratchFloats(batch.cint, ctx.cint, embd.cint,
                         layers.cint, heads.cint, vocab.cint))

proc tnCudaMegaParamFloats*(vocab: int, ctx = 128, embd = 128,
                            layers = 4): int =
  requireKernels()
  int(pMegaParamFloats(vocab.cint, ctx.cint, embd.cint, layers.cint))

proc tnCudaMegaTrain*(corpus: ptr int32, corpusLen, vocab, batch, ctx,
                      embd, layers, heads, steps: int,
                      seed: uint32, lr, weightDecay: float32,
                      w, g, m, v, acts, scratch,
                      losses: ptr float32,
                      idx, targets, starts: ptr int32): int =
  ## Lança o megakernel (1 launch p/ todos os steps) e devolve o
  ## tamanho do grid cooperativo lançado. Erro de lançamento ou
  ## grid que não cabe residente vira IOError com mensagem clara —
  ## nada fica rodando na GPU nesse caso.
  requireKernels()
  var blocks: cint
  let err = pMegaTrain(corpus, corpusLen.cint, vocab.cint, batch.cint,
                       ctx.cint, embd.cint, layers.cint, heads.cint,
                       steps.cint, seed.cuint, lr, weightDecay, w, g,
                       m, v, acts, scratch, losses, idx, targets,
                       starts, addr blocks)
  if err == -1:
    raise newException(IOError,
      "megakernel: nenhum bloco cooperativo cabe residente nesta " &
      "GPU (occupancy zero); treino não lançado")
  if err != 0:
    checkCuda(err, "cudaLaunchCooperativeKernel (megakernel, grid de " &
                   $blocks & " blocos não lançado; GPU livre)")
  int(blocks)
