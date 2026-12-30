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
## Float32 e float64 nas ops despachadas para GPU. Alocações passam por um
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
  freeList: seq[tuple[p: pointer, cap: int]]  ## cap em BYTES
  liveCaps: Table[uint, int]  ## ptr -> cap real, p/ blocos fora do cache
  liveBytesTotal: int
  mallocBlocksTotal: int      ## cudaMalloc de verdade, acumulado
  mallocBytesTotal: int

proc bucketCap(nBytes: int): int =
  result = 1024
  while result < nBytes:
    result *= 2

proc devAlloc*[T](n: int): ptr T =
  requireCudart()
  let cap = bucketCap(max(n, 1) * sizeof(T))
  for i, blk in freeList:
    if blk.cap == cap:
      result = cast[ptr T](blk.p)
      freeList.delete(i)
      liveCaps[cast[uint](result)] = cap
      liveBytesTotal += cap
      return result
  var p: pointer
  checkCuda pMalloc(addr p, csize_t(cap)), "cudaMalloc"
  inc mallocBlocksTotal
  mallocBytesTotal += cap
  result = cast[ptr T](p)
  liveCaps[cast[uint](result)] = cap
  liveBytesTotal += cap

proc devFree*[T](p: ptr T, n: int) =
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
  liveBytesTotal -= cap
  freeList.add (cast[pointer](p), cap)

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
    result.bytes += blk.cap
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

proc devUpload*[T](data: openArray[T]): ptr T =
  result = devAlloc[T](data.len)
  if data.len > 0:
    checkCuda pMemcpy(result, unsafeAddr data[0],
                      csize_t(data.len * sizeof(T)), HostToDevice),
              "cudaMemcpy H2D"

proc devDownload*[T](p: ptr T, n: int): seq[T] =
  requireCudart()
  result = newSeq[T](n)
  if n > 0:
    checkCuda pMemcpy(addr result[0], p, csize_t(n * sizeof(T)), DeviceToHost),
              "cudaMemcpy D2H"

proc devCopy*[T](dst, src: ptr T, n: int) =
  requireCudart()
  if n > 0:
    checkCuda pMemcpy(dst, src, csize_t(n * sizeof(T)), DeviceToDevice),
              "cudaMemcpy D2D"

proc devZero*[T](p: ptr T, n: int) =
  requireCudart()
  if n > 0:
    checkCuda pMemset(p, 0, csize_t(n * sizeof(T))), "cudaMemset"

proc devSync*() =
  requireCudart()
  checkCuda pSync(), "cudaDeviceSynchronize"

proc devOffset*[T](p: ptr T, i: int): ptr T =
  cast[ptr T](cast[uint](p) + uint(i * sizeof(T)))

proc devUploadAt*[T](p: ptr T, offset: int, v: T) =
  requireCudart()
  var tmp = v
  checkCuda pMemcpy(devOffset(p, offset), addr tmp, csize_t(sizeof(T)),
                    HostToDevice), "cudaMemcpy H2D (1 elem)"

proc devDownloadAt*[T](p: ptr T, offset: int): T =
  requireCudart()
  checkCuda pMemcpy(addr result, devOffset(p, offset), csize_t(sizeof(T)),
                    DeviceToHost), "cudaMemcpy D2H (1 elem)"

proc devUploadI32*(data: openArray[int]): ptr int32 =
  ## Índices (embedding/targets) sobem como int32, reusando o cache.
  result = devAlloc[int32](data.len)
  if data.len > 0:
    var tmp = newSeq[int32](data.len)
    for i, v in data: tmp[i] = int32(v)
    checkCuda pMemcpy(result, addr tmp[0], csize_t(data.len * 4),
                      HostToDevice), "cudaMemcpy H2D (int32)"

proc devFreeI32*(p: ptr int32, n: int) =
  devFree(p, n)

# ---------------------------------------------------------- launchers
# op/mode seguem a mesma numeração dos kernels CPU em tensor.nim.
# Carregados de libtorchnim_cuda.so na primeira chamada.

type
  BinaryFn[T] = proc (op, mode: cint, a, b, o: ptr T,
                   n, modv: cint) {.cdecl.}
  BinaryBwdFn[T] = proc (op, mode: cint, a, b, g, ga, gb: ptr T,
                      n, modv, needA, needB: cint) {.cdecl.}
  UnaryFn[T] = proc (op: cint, a, o: ptr T, n: cint,
                  scalar: T) {.cdecl.}
  UnaryBwdFn[T] = proc (op: cint, a, g, ga: ptr T, n: cint,
                     scalar: T) {.cdecl.}
  SoftmaxFn[T] = proc (a, o: ptr T, rows, last: cint) {.cdecl.}
  SoftmaxBwdFn[T] = proc (o, g, ga: ptr T, rows, last: cint) {.cdecl.}
  MatmulFn[T] = proc (a, b, o: ptr T, m, k, n: cint) {.cdecl.}
  HalfCacheCreateFn = proc (b: ptr float32, k, n: cint): pointer {.cdecl.}
  HalfCacheUpdateFn = proc (cache: pointer, b: ptr float32): cint {.cdecl.}
  HalfCacheFreeFn = proc (cache: pointer) {.cdecl.}
  MatmulCachedBFn = proc (a: ptr float32, cacheB: pointer, o: ptr float32,
                          m, k, n: cint): cint {.cdecl.}
  ReduceLastFn[T] = proc (a, o: ptr T, rows, last: cint,
                       scale: T) {.cdecl.}
  ReduceAllFn[T] = proc (a, o: ptr T, n: cint, scale: T) {.cdecl.}
  FillFn[T] = proc (o: ptr T, n: cint, v: T) {.cdecl.}
  AxpyFn[T] = proc (a: T, x, y: ptr T, n: cint) {.cdecl.}
  MatmulBatchFn[T] = proc (a, b, o: ptr T, batch, m, k, n: cint,
                        aStride, bStride: cint) {.cdecl.}
  StridedCopyFn[T] = proc (src, dst: ptr T, n, ndim: cint,
                        s0, s1, s2, s3: cint, st0, st1, st2, st3: cint,
                        offset: cint) {.cdecl.}
  ViewScatterFn[T] = proc (g, parentGrad: ptr T, n: cint,
                        vNdim: cint, vs0, vs1, vs2, vs3: cint,
                        vst0, vst1, vst2, vst3: cint, vOffset: cint,
                        pNdim: cint, ps0, ps1, ps2, ps3: cint,
                        pst0, pst1, pst2, pst3: cint,
                        pOffset: cint) {.cdecl.}
  EmbeddingFn[T] = proc (w: ptr T, idx: ptr int32, o: ptr T,
                      n, cols: cint) {.cdecl.}
  GatherFlatFn[T] = proc (a: ptr T, idx: ptr int32, o: ptr T,
                       n: cint) {.cdecl.}
  CrossEntropyFn[T] = proc (logits: ptr T, targets: ptr int32,
                         outp: ptr T, rows, cols: cint) {.cdecl.}
  CrossEntropyBwdFn[T] = proc (logits: ptr T, targets: ptr int32,
                            gOut, grad: ptr T,
                            rows, cols: cint) {.cdecl.}
  AdamFn[T] = proc (p, g, m, v: ptr T, n: cint, lr, beta1, beta2,
                 eps, weightDecay, bc1, bc2: T,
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
  pBinary32: BinaryFn[float32]
  pBinary64: BinaryFn[float64]
  pBinaryBwd32: BinaryBwdFn[float32]
  pBinaryBwd64: BinaryBwdFn[float64]
  pUnary32: UnaryFn[float32]
  pUnary64: UnaryFn[float64]
  pUnaryBwd32: UnaryBwdFn[float32]
  pUnaryBwd64: UnaryBwdFn[float64]
  pSoftmax32: SoftmaxFn[float32]
  pSoftmax64: SoftmaxFn[float64]
  pSoftmaxBwd32: SoftmaxBwdFn[float32]
  pSoftmaxBwd64: SoftmaxBwdFn[float64]
  pMatmul32: MatmulFn[float32]
  pMatmul64: MatmulFn[float64]
  pMatmulTb32: MatmulFn[float32]
  pMatmulTb64: MatmulFn[float64]
  pMatmulTa32: MatmulFn[float32]
  pMatmulTa64: MatmulFn[float64]
  pMatmulWmma32: MatmulFn[float32]
  pMatmulAuto32: MatmulFn[float32]
  pHalfCacheCreate: HalfCacheCreateFn
  pHalfCacheUpdate: HalfCacheUpdateFn
  pHalfCacheFree: HalfCacheFreeFn
  pMatmulWmmaCachedB: MatmulCachedBFn
  pReduceLast32: ReduceLastFn[float32]
  pReduceLast64: ReduceLastFn[float64]
  pReduceAll32: ReduceAllFn[float32]
  pReduceAll64: ReduceAllFn[float64]
  pBcastLast32: ReduceLastFn[float32]
  pBcastLast64: ReduceLastFn[float64]
  pBcastAll32: ReduceAllFn[float32]
  pBcastAll64: ReduceAllFn[float64]
  pFill32: FillFn[float32]
  pFill64: FillFn[float64]
  pAxpy32: AxpyFn[float32]
  pAxpy64: AxpyFn[float64]
  pMatmulBatch32: MatmulBatchFn[float32]
  pMatmulBatch64: MatmulBatchFn[float64]
  pMatmulBatchTb32: MatmulBatchFn[float32]
  pMatmulBatchTb64: MatmulBatchFn[float64]
  pMatmulBatchTa32: MatmulBatchFn[float32]
  pMatmulBatchTa64: MatmulBatchFn[float64]
  pStridedCopy32: StridedCopyFn[float32]
  pStridedCopy64: StridedCopyFn[float64]
  pViewScatter32: ViewScatterFn[float32]
  pViewScatter64: ViewScatterFn[float64]
  pEmbedding32: EmbeddingFn[float32]
  pEmbedding64: EmbeddingFn[float64]
  pEmbeddingBwd32: EmbeddingFn[float32]
  pEmbeddingBwd64: EmbeddingFn[float64]
  pGatherFlat32: GatherFlatFn[float32]
  pGatherFlat64: GatherFlatFn[float64]
  pGatherFlatBwd32: GatherFlatFn[float32]
  pGatherFlatBwd64: GatherFlatFn[float64]
  pCrossEntropy32: CrossEntropyFn[float32]
  pCrossEntropy64: CrossEntropyFn[float64]
  pCrossEntropyBwd32: CrossEntropyBwdFn[float32]
  pCrossEntropyBwd64: CrossEntropyBwdFn[float64]
  pAdam32: AdamFn[float32]
  pAdam64: AdamFn[float64]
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
  pBinary32 = sym[BinaryFn[float32]]("tnCudaBinary")
  pBinary64 = sym[BinaryFn[float64]]("tnCudaBinaryF64")
  pBinaryBwd32 = sym[BinaryBwdFn[float32]]("tnCudaBinaryBwd")
  pBinaryBwd64 = sym[BinaryBwdFn[float64]]("tnCudaBinaryBwdF64")
  pUnary32 = sym[UnaryFn[float32]]("tnCudaUnary")
  pUnary64 = sym[UnaryFn[float64]]("tnCudaUnaryF64")
  pUnaryBwd32 = sym[UnaryBwdFn[float32]]("tnCudaUnaryBwd")
  pUnaryBwd64 = sym[UnaryBwdFn[float64]]("tnCudaUnaryBwdF64")
  pSoftmax32 = sym[SoftmaxFn[float32]]("tnCudaSoftmax")
  pSoftmax64 = sym[SoftmaxFn[float64]]("tnCudaSoftmaxF64")
  pSoftmaxBwd32 = sym[SoftmaxBwdFn[float32]]("tnCudaSoftmaxBwd")
  pSoftmaxBwd64 = sym[SoftmaxBwdFn[float64]]("tnCudaSoftmaxBwdF64")
  pMatmul32 = sym[MatmulFn[float32]]("tnCudaMatmul")
  pMatmul64 = sym[MatmulFn[float64]]("tnCudaMatmulF64")
  pMatmulTb32 = sym[MatmulFn[float32]]("tnCudaMatmulTb")
  pMatmulTb64 = sym[MatmulFn[float64]]("tnCudaMatmulTbF64")
  pMatmulTa32 = sym[MatmulFn[float32]]("tnCudaMatmulTa")
  pMatmulTa64 = sym[MatmulFn[float64]]("tnCudaMatmulTaF64")
  pMatmulWmma32 = sym[MatmulFn[float32]]("tnCudaMatmulWmma")
  pMatmulAuto32 = sym[MatmulFn[float32]]("tnCudaMatmulAuto")
  pHalfCacheCreate = sym[HalfCacheCreateFn]("tnCudaHalfCacheCreate")
  pHalfCacheUpdate = sym[HalfCacheUpdateFn]("tnCudaHalfCacheUpdate")
  pHalfCacheFree = sym[HalfCacheFreeFn]("tnCudaHalfCacheFree")
  pMatmulWmmaCachedB = sym[MatmulCachedBFn]("tnCudaMatmulWmmaCachedB")
  pReduceLast32 = sym[ReduceLastFn[float32]]("tnCudaReduceLast")
  pReduceLast64 = sym[ReduceLastFn[float64]]("tnCudaReduceLastF64")
  pReduceAll32 = sym[ReduceAllFn[float32]]("tnCudaReduceAll")
  pReduceAll64 = sym[ReduceAllFn[float64]]("tnCudaReduceAllF64")
  pBcastLast32 = sym[ReduceLastFn[float32]]("tnCudaBroadcastGradLast")
  pBcastLast64 = sym[ReduceLastFn[float64]]("tnCudaBroadcastGradLastF64")
  pBcastAll32 = sym[ReduceAllFn[float32]]("tnCudaBroadcastGradAll")
  pBcastAll64 = sym[ReduceAllFn[float64]]("tnCudaBroadcastGradAllF64")
  pFill32 = sym[FillFn[float32]]("tnCudaFill")
  pFill64 = sym[FillFn[float64]]("tnCudaFillF64")
  pAxpy32 = sym[AxpyFn[float32]]("tnCudaAxpy")
  pAxpy64 = sym[AxpyFn[float64]]("tnCudaAxpyF64")
  pMatmulBatch32 = sym[MatmulBatchFn[float32]]("tnCudaMatmulBatch")
  pMatmulBatch64 = sym[MatmulBatchFn[float64]]("tnCudaMatmulBatchF64")
  pMatmulBatchTb32 = sym[MatmulBatchFn[float32]]("tnCudaMatmulBatchTb")
  pMatmulBatchTb64 = sym[MatmulBatchFn[float64]]("tnCudaMatmulBatchTbF64")
  pMatmulBatchTa32 = sym[MatmulBatchFn[float32]]("tnCudaMatmulBatchTa")
  pMatmulBatchTa64 = sym[MatmulBatchFn[float64]]("tnCudaMatmulBatchTaF64")
  pStridedCopy32 = sym[StridedCopyFn[float32]]("tnCudaStridedCopy")
  pStridedCopy64 = sym[StridedCopyFn[float64]]("tnCudaStridedCopyF64")
  pViewScatter32 = sym[ViewScatterFn[float32]]("tnCudaViewScatterBwd")
  pViewScatter64 = sym[ViewScatterFn[float64]]("tnCudaViewScatterBwdF64")
  pEmbedding32 = sym[EmbeddingFn[float32]]("tnCudaEmbedding")
  pEmbedding64 = sym[EmbeddingFn[float64]]("tnCudaEmbeddingF64")
  pEmbeddingBwd32 = sym[EmbeddingFn[float32]]("tnCudaEmbeddingBwd")
  pEmbeddingBwd64 = sym[EmbeddingFn[float64]]("tnCudaEmbeddingBwdF64")
  pGatherFlat32 = sym[GatherFlatFn[float32]]("tnCudaGatherFlat")
  pGatherFlat64 = sym[GatherFlatFn[float64]]("tnCudaGatherFlatF64")
  pGatherFlatBwd32 = sym[GatherFlatFn[float32]]("tnCudaGatherFlatBwd")
  pGatherFlatBwd64 = sym[GatherFlatFn[float64]]("tnCudaGatherFlatBwdF64")
  pCrossEntropy32 = sym[CrossEntropyFn[float32]]("tnCudaCrossEntropy")
  pCrossEntropy64 = sym[CrossEntropyFn[float64]]("tnCudaCrossEntropyF64")
  pCrossEntropyBwd32 = sym[CrossEntropyBwdFn[float32]]("tnCudaCrossEntropyBwd")
  pCrossEntropyBwd64 = sym[CrossEntropyBwdFn[float64]]("tnCudaCrossEntropyBwdF64")
  pAdam32 = sym[AdamFn[float32]]("tnCudaAdam")
  pAdam64 = sym[AdamFn[float64]]("tnCudaAdamF64")
  pMegaTrain = sym[MegaTrainFn]("tnCudaMegaTrain")
  pMegaActFloats = sym[MegaSizeFn]("tnCudaMegaActFloats")
  pMegaScratchFloats = sym[MegaSizeFn]("tnCudaMegaScratchFloats")
  pMegaParamFloats = sym[MegaParamFn]("tnCudaMegaParamFloats")

proc tnCudaBinary*[T](op, mode: cint, a, b, o: ptr T, n, modv: cint) =
  requireKernels(); (when T is float64: pBinary64 else: pBinary32)(op, mode, a, b, o, n, modv)

proc tnCudaBinaryBwd*[T](op, mode: cint, a, b, g, ga, gb: ptr T,
                      n, modv: cint, needA, needB: cint) =
  requireKernels()
  (when T is float64: pBinaryBwd64 else: pBinaryBwd32)(op, mode, a, b, g, ga, gb, n, modv, needA, needB)

proc tnCudaUnary*[T](op: cint, a, o: ptr T, n: cint, scalar: T) =
  requireKernels(); (when T is float64: pUnary64 else: pUnary32)(op, a, o, n, scalar)

proc tnCudaUnaryBwd*[T](op: cint, a, g, ga: ptr T, n: cint,
                     scalar: T) =
  requireKernels(); (when T is float64: pUnaryBwd64 else: pUnaryBwd32)(op, a, g, ga, n, scalar)

proc tnCudaSoftmax*[T](a, o: ptr T, rows, last: cint) =
  requireKernels(); (when T is float64: pSoftmax64 else: pSoftmax32)(a, o, rows, last)

proc tnCudaSoftmaxBwd*[T](o, g, ga: ptr T, rows, last: cint) =
  requireKernels(); (when T is float64: pSoftmaxBwd64 else: pSoftmaxBwd32)(o, g, ga, rows, last)

proc tnCudaMatmul*[T](a, b, o: ptr T, m, k, n: cint) =
  requireKernels(); (when T is float64: pMatmul64 else: pMatmul32)(a, b, o, m, k, n)

proc tnCudaMatmulWmma*(a, b, o: ptr float32, m, k, n: cint) =
  ## Tensor cores FP16 (sobrescreve `o`); .so antigo sem o símbolo
  ## cai no matmul float32 comum. O scratch de conversão é
  ## compartilhado: chamadas WMMA devem ser sequenciais numa única
  ## stream (premissa de todo o backend); concorrência entre
  ## threads/streams corrompe o scratch.
  requireKernels()
  if pMatmulWmma32 != nil:
    pMatmulWmma32(a, b, o, m, k, n)
  else:
    pMatmul32(a, b, o, m, k, n)

proc tnCudaMatmulAuto*(a, b, o: ptr float32, m, k, n: cint) =
  ## Dispatch automático OPT-IN: matmul grande e alinhado
  ## (m%256, n%64, k%16, m*k*n >= 16.777.216) vai pros tensor cores
  ## FP16, com precisão menor declarada; o resto fica no float32
  ## comum. `tnCudaMatmul` não muda de semântica.
  requireKernels()
  if pMatmulAuto32 != nil:
    pMatmulAuto32(a, b, o, m, k, n)
  elif m mod 256 == 0 and n mod 64 == 0 and k mod 16 == 0 and
       int64(m) * int64(k) * int64(n) >= 16777216'i64:
    tnCudaMatmulWmma(a, b, o, m, k, n)
  else:
    pMatmul32(a, b, o, m, k, n)

proc tnCudaHalfCacheCreate*(b: ptr float32, k, n: cint): pointer =
  ## Converte o peso B [k,n] (device) para half uma vez e devolve o
  ## handle do cache. Libere com `tnCudaHalfCacheFree`. IOError se o
  ## .so é antigo ou a alocação falhou.
  requireKernels()
  if pHalfCacheCreate == nil:
    raise newException(IOError,
      "tnCudaHalfCacheCreate ausente: recompile libtorchnim_cuda.so")
  result = pHalfCacheCreate(b, k, n)
  if result == nil:
    raise newException(IOError, "tnCudaHalfCacheCreate falhou")

proc tnCudaHalfCacheUpdate*(cache: pointer, b: ptr float32) =
  ## Reconverte B no mesmo cache (peso mudou entre chamadas).
  requireKernels()
  if pHalfCacheUpdate == nil or pHalfCacheUpdate(cache, b) != 0:
    raise newException(IOError, "tnCudaHalfCacheUpdate falhou")

proc tnCudaHalfCacheFree*(cache: pointer) =
  requireKernels()
  if pHalfCacheFree != nil:
    pHalfCacheFree(cache)

proc tnCudaMatmulWmmaCachedB*(a: ptr float32, cacheB: pointer,
                              o: ptr float32, m, k, n: cint) =
  ## A [m,k] @ B cacheado half -> o [m,n], tensor cores FP16.
  ## IOError se dimensões/alinhamento não batem com o cache.
  requireKernels()
  if pMatmulWmmaCachedB == nil:
    raise newException(IOError,
      "tnCudaMatmulWmmaCachedB ausente: recompile libtorchnim_cuda.so")
  if pMatmulWmmaCachedB(a, cacheB, o, m, k, n) != 0:
    raise newException(IOError,
      "tnCudaMatmulWmmaCachedB: cache/dimensões/alinhamento inválidos")

proc tnCudaMatmulTb*[T](g, b, ga: ptr T, m, k, n: cint) =
  requireKernels(); (when T is float64: pMatmulTb64 else: pMatmulTb32)(g, b, ga, m, k, n)

proc tnCudaMatmulTa*[T](a, g, gb: ptr T, m, k, n: cint) =
  requireKernels(); (when T is float64: pMatmulTa64 else: pMatmulTa32)(a, g, gb, m, k, n)

proc tnCudaReduceLast*[T](a, o: ptr T, rows, last: cint,
                       scale: T) =
  requireKernels(); (when T is float64: pReduceLast64 else: pReduceLast32)(a, o, rows, last, scale)

proc tnCudaReduceAll*[T](a, o: ptr T, n: cint, scale: T) =
  requireKernels(); (when T is float64: pReduceAll64 else: pReduceAll32)(a, o, n, scale)

proc tnCudaBroadcastGradLast*[T](g, ga: ptr T, rows, last: cint,
                              scale: T) =
  requireKernels(); (when T is float64: pBcastLast64 else: pBcastLast32)(g, ga, rows, last, scale)

proc tnCudaBroadcastGradAll*[T](g, ga: ptr T, n: cint, scale: T) =
  requireKernels(); (when T is float64: pBcastAll64 else: pBcastAll32)(g, ga, n, scale)

proc tnCudaFill*[T](o: ptr T, n: cint, v: T) =
  requireKernels(); (when T is float64: pFill64 else: pFill32)(o, n, v)

proc tnCudaAxpy*[T](a: T, x, y: ptr T, n: cint) =
  requireKernels(); (when T is float64: pAxpy64 else: pAxpy32)(a, x, y, n)

proc tnCudaMatmulBatch*[T](a, b, o: ptr T, batch, m, k, n: cint,
                        aStride, bStride: cint) =
  requireKernels()
  (when T is float64: pMatmulBatch64 else: pMatmulBatch32)(a, b, o, batch, m, k, n, aStride, bStride)

proc tnCudaMatmulBatchTb*[T](g, b, ga: ptr T, batch, m, k, n: cint,
                          bStride, gaStride: cint) =
  requireKernels()
  (when T is float64: pMatmulBatchTb64 else: pMatmulBatchTb32)(g, b, ga, batch, m, k, n, bStride, gaStride)

proc tnCudaMatmulBatchTa*[T](a, g, gb: ptr T, batch, m, k, n: cint,
                          aStride, gbStride: cint) =
  requireKernels()
  (when T is float64: pMatmulBatchTa64 else: pMatmulBatchTa32)(a, g, gb, batch, m, k, n, aStride, gbStride)

proc tnCudaStridedCopy*[T](src, dst: ptr T, n: int,
                        shape, strides: openArray[int], offset: int) =
  ## shape/strides até 4 dims (preenche com 1/0 nas que faltam).
  requireKernels()
  var sh = [1.cint, 1, 1, 1]
  var st = [0.cint, 0, 0, 0]
  for i in 0 ..< min(shape.len, 4):
    sh[i] = shape[i].cint
    st[i] = strides[i].cint
  (when T is float64: pStridedCopy64 else: pStridedCopy32)(src, dst, n.cint, shape.len.cint, sh[0], sh[1], sh[2],
               sh[3], st[0], st[1], st[2], st[3], offset.cint)

proc tnCudaViewScatterBwd*[T](g, parentGrad: ptr T, n: int,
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
  (when T is float64: pViewScatter64 else: pViewScatter32)(g, parentGrad, n.cint, vShape.len.cint, vs[0], vs[1],
               vs[2], vs[3], vst[0], vst[1], vst[2], vst[3],
               vOffset.cint, pShape.len.cint, ps[0], ps[1], ps[2],
               ps[3], pst[0], pst[1], pst[2], pst[3], pOffset.cint)

proc tnCudaEmbedding*[T](w: ptr T, idx: ptr int32, o: ptr T,
                      n, cols: cint) =
  requireKernels(); (when T is float64: pEmbedding64 else: pEmbedding32)(w, idx, o, n, cols)

proc tnCudaEmbeddingBwd*[T](g: ptr T, idx: ptr int32,
                         gradW: ptr T, n, cols: cint) =
  requireKernels(); (when T is float64: pEmbeddingBwd64 else: pEmbeddingBwd32)(g, idx, gradW, n, cols)

proc tnCudaGatherFlat*[T](a: ptr T, idx: ptr int32, o: ptr T,
                       n: cint) =
  requireKernels(); (when T is float64: pGatherFlat64 else: pGatherFlat32)(a, idx, o, n)

proc tnCudaGatherFlatBwd*[T](g: ptr T, idx: ptr int32,
                          ga: ptr T, n: cint) =
  requireKernels(); (when T is float64: pGatherFlatBwd64 else: pGatherFlatBwd32)(g, idx, ga, n)

proc tnCudaCrossEntropy*[T](logits: ptr T, targets: ptr int32,
                         outp: ptr T, rows, cols: cint) =
  requireKernels(); (when T is float64: pCrossEntropy64 else: pCrossEntropy32)(logits, targets, outp, rows, cols)

proc tnCudaCrossEntropyBwd*[T](logits: ptr T, targets: ptr int32,
                            gOut, grad: ptr T, rows, cols: cint) =
  requireKernels(); (when T is float64: pCrossEntropyBwd64 else: pCrossEntropyBwd32)(logits, targets, gOut, grad, rows, cols)

proc tnCudaAdam*[T](p, g, m, v: ptr T, n: cint, lr, beta1, beta2, eps,
                 weightDecay, bc1, bc2: T, adamw: cint) =
  requireKernels()
  (when T is float64: pAdam64 else: pAdam32)(p, g, m, v, n, lr, beta1, beta2, eps, weightDecay, bc1, bc2, adamw)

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

