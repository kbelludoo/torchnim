## Spike CUDA do torchnim: Nim chamando kernels CUDA via FFI.
## O Nim controla tudo (alocação, cópias, lançamento); os kernels .cu
## são compilados com nvcc e linkados no binário Nim.
##
## Build (no Colab):
##   nvcc -O3 -arch=sm_75 -c kernels.cu -o kernels.o
##   nim c -d:release --mm:orc --passL:kernels.o \
##     --passL:-L/usr/local/cuda/lib64 --passL:-lcudart \
##     --passL:-Wl,-rpath,/usr/local/cuda/lib64 cuda_spike.nim
import std/[math, random, strformat, times]

const Cudart = "libcudart.so"
type CudaError = cint
proc cudaMalloc(p: ptr pointer, size: csize_t): CudaError
  {.importc, dynlib: Cudart.}
proc cudaFree(p: pointer): CudaError {.importc, dynlib: Cudart.}
proc cudaMemcpy(dst, src: pointer, size: csize_t, kind: cint): CudaError
  {.importc, dynlib: Cudart.}
proc cudaDeviceSynchronize(): CudaError {.importc, dynlib: Cudart.}
proc cudaGetErrorString(e: CudaError): cstring {.importc, dynlib: Cudart.}
proc cudaGetDeviceCount(count: ptr cint): CudaError {.importc, dynlib: Cudart.}

const
  HostToDevice = 1.cint
  DeviceToHost = 2.cint

proc check(e: CudaError, what: string) =
  if e != 0:
    raise newException(IOError, what & ": " & $cudaGetErrorString(e))

# Launchers dos kernels (kernels.cu)
proc tnSaxpy(a: float32, x, y: ptr float32, n: cint) {.importc.}
proc tnMatmul(a, b, c: ptr float32, m, n, k: cint) {.importc.}

proc devAlloc(n: int): ptr float32 =
  var p: pointer
  check cudaMalloc(addr p, csize_t(n * 4)), "cudaMalloc"
  cast[ptr float32](p)

proc toDev(data: seq[float32]): ptr float32 =
  result = devAlloc(data.len)
  check cudaMemcpy(result, unsafeAddr data[0], csize_t(data.len * 4),
                   HostToDevice), "cudaMemcpy H2D"

proc toHost(p: ptr float32, n: int): seq[float32] =
  result = newSeq[float32](n)
  check cudaMemcpy(addr result[0], p, csize_t(n * 4), DeviceToHost),
        "cudaMemcpy D2H"

var devCount: cint
check cudaGetDeviceCount(addr devCount), "cudaGetDeviceCount"
echo &"dispositivos CUDA: {devCount}"
doAssert devCount > 0

# --- saxpy: y = 2*x + y ---
let n = 1_000_000
var x = newSeq[float32](n)
var y = newSeq[float32](n)
for i in 0 ..< n:
  x[i] = float32(i mod 97)
  y[i] = 1.0'f32
let dx = toDev(x)
let dy = toDev(y)
tnSaxpy(2.0'f32, dx, dy, cint(n))
check cudaDeviceSynchronize(), "sync saxpy"
let yOut = toHost(dy, n)
var saxpyOk = true
for i in 0 ..< n:
  if abs(yOut[i] - (2.0'f32 * x[i] + 1.0'f32)) > 1e-4: saxpyOk = false
echo &"saxpy n={n}: ", if saxpyOk: "OK" else: "FALHOU"
discard cudaFree(dx); discard cudaFree(dy)
doAssert saxpyOk

# --- matmul 1024x1024: confere amostra + bench ---
let m = 1024
var rng = initRand(42)
var a = newSeq[float32](m * m)
var b = newSeq[float32](m * m)
for i in 0 ..< m * m:
  a[i] = rng.rand(1.0).float32
  b[i] = rng.rand(1.0).float32
let da = toDev(a)
let db = toDev(b)
let dc = devAlloc(m * m)
tnMatmul(da, db, dc, cint(m), cint(m), cint(m)) # warmup
check cudaDeviceSynchronize(), "sync warmup"
let t0 = cpuTime()
let reps = 20
for _ in 0 ..< reps:
  tnMatmul(da, db, dc, cint(m), cint(m), cint(m))
check cudaDeviceSynchronize(), "sync matmul"
let dt = (cpuTime() - t0) / reps.float
let gflops = 2.0 * float(m)^3 / dt / 1e9
echo &"matmul {m}x{m} GPU (kernel ingênuo): {dt*1000:.2f} ms, {gflops:.1f} GFLOPS"
let c = toHost(dc, m * m)
var maxErr = 0.0'f32
for (row, col) in [(0, 0), (10, 20), (512, 512), (1023, 1023), (100, 900)]:
  var acc = 0.0'f64
  for k in 0 ..< m: acc += float64(a[row * m + k]) * float64(b[k * m + col])
  maxErr = max(maxErr, abs(c[row * m + col] - acc.float32))
echo &"matmul erro máx. (amostra): {maxErr}"
doAssert maxErr < 1e-2
discard cudaFree(da); discard cudaFree(db); discard cudaFree(dc)
echo "spike CUDA OK"
