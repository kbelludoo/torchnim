## Bench reproduzível de elementwise/redução CPU: cpu-time
## (CLOCK_PROCESS_CPUTIME_ID, soma de todas as threads) + wall
## (CLOCK_MONOTONIC), sem gradiente salvo no caso *_bwd, pela API
## pública. Uso: bench_elementwise_cpu [indice-do-caso] [divisor-reps]
## Sem argumento roda todos; com índice roda só um (p/ intercalar
## binários A/B caso a caso e cancelar deriva/steal do host).
## GB/s = bytes lógicos tocados / tempo (add/mul: 3 fluxos;
## unária/escalar/bias: 2; redução: 1 de leitura). Checksum é a soma
## float64 de TODA a saída da última repetição (fora do tempo):
## A/B têm que imprimir checksum idêntico caso a caso.
## Footprint mínimo por caso (host disputado/sem RAM sobrando):
## só aloca o que o caso usa; a2 é view reshape de a (mesmo storage).
import std/[os, random, strformat, strutils]
import ../src/torchnim

type Timespec = object
  tv_sec: clong
  tv_nsec: clong
proc clock_gettime(clk: cint, ts: ptr Timespec): cint {.importc, header: "<time.h>".}
const CLOCK_MONOTONIC = 1.cint
const CLOCK_PROCESS_CPUTIME_ID = 2.cint

proc now(clk: cint): float64 =
  var ts: Timespec
  discard clock_gettime(clk, addr ts)
  float64(ts.tv_sec) + float64(ts.tv_nsec) * 1e-9

proc fullChecksum[T](y: Tensor[T]): float64 =
  for i in 0 ..< y.numel:
    result += float64(y.getFlat(i))

proc benchCase[T](label: string, bytesPerRep: float64, reps: int,
                  body: proc (): Tensor[T]) =
  var y: Tensor[T]
  for _ in 1 .. 2: # warmup: páginas, allocator, pool
    y = body()
  let cpu0 = now(CLOCK_PROCESS_CPUTIME_ID)
  let wall0 = now(CLOCK_MONOTONIC)
  for _ in 1 .. reps:
    y = body()
  let cpu = now(CLOCK_PROCESS_CPUTIME_ID) - cpu0
  let wall = now(CLOCK_MONOTONIC) - wall0
  let bytes = bytesPerRep * float64(reps)
  echo &"{label} reps={reps} " &
       &"wall_ms={wall * 1000 / float64(reps):.3f} " &
       &"cpu_ms={cpu * 1000 / float64(reps):.3f} " &
       &"gbps_wall={bytes / wall / 1e9:.2f} " &
       &"gbps_cpu={bytes / cpu / 1e9:.2f} " &
       &"checksum={fullChecksum(y):.6f}"

const N = 8_388_608        # 8M f32 = 32 MiB por tensor (régua antiga)
const Rows = 8192
const Cols = 1024          # Rows*Cols = N

let only = if paramCount() >= 1: parseInt(paramStr(1)) else: -1
let repsDiv = if paramCount() >= 2: parseInt(paramStr(2)) else: 1
proc reps(base: int): int = max(3, base div repsDiv)
proc run(i: int): bool = only < 0 or i == only
let f32n = float64(N * 4)

var rng = initRand(42)
let a = randn[float32](@[N], rng, 0.5, false)
let needB = run(0) or run(1) or run(11) or run(14)
let b = if needB: randn[float32](@[N], rng, 0.5, false)
        else: randn[float32](@[1], rng, 0.5, false)
let a2 = a.reshape(@[Rows, Cols])   # view, mesmo storage de a
let bias = randn[float32](@[Cols], rng, 0.5, false)

if run(0): benchCase("add_f32_8m", 3 * f32n, reps(30),
  proc (): Tensor[float32] = a + b)
if run(1): benchCase("mul_f32_8m", 3 * f32n, reps(30),
  proc (): Tensor[float32] = a * b)
if run(2): benchCase("relu_f32_8m", 2 * f32n, reps(30),
  proc (): Tensor[float32] = relu(a))
if run(3): benchCase("tanh_f32_8m", 2 * f32n, reps(10),
  proc (): Tensor[float32] = tanh(a))
if run(4): benchCase("sigmoid_f32_8m", 2 * f32n, reps(10),
  proc (): Tensor[float32] = sigmoid(a))
if run(5): benchCase("add_scalar_f32_8m", 2 * f32n, reps(30),
  proc (): Tensor[float32] = a + 1.5)
if run(6): benchCase("add_bias_f32_8192x1024", 2 * f32n, reps(30),
  proc (): Tensor[float32] = a2 + bias)
if run(7): benchCase("sum_all_f32_8m", f32n, reps(30),
  proc (): Tensor[float32] = sum(a))
if run(8): benchCase("sum_last_f32_8192x1024", f32n, reps(30),
  proc (): Tensor[float32] = sum(a2, dim = -1))
if run(9): benchCase("max_last_f32_8192x1024", f32n, reps(10),
  proc (): Tensor[float32] = max(a2, dim = -1))
if run(10):
  var rng64 = initRand(7)
  let a64 = randn[float64](@[N div 2], rng64, 0.5, false)
  let b64 = randn[float64](@[N div 2], rng64, 0.5, false)
  benchCase("add_f64_4m", 3 * float64(N div 2 * 8), reps(30),
    proc (): Tensor[float64] = a64 + b64)
if run(12): benchCase("sum_first_f32_8192x1024", f32n, reps(30),
  proc (): Tensor[float32] = sum(a2, dim = 0))
if run(13): benchCase("silu_f32_8m", 2 * f32n, reps(10),
  proc (): Tensor[float32] = silu(a))
if run(14): benchCase("mul_add_eager_f32_8m", 5 * f32n, reps(20),
  # cadeia eager: intermediário de mesmo tamanho morre a cada rep;
  # é o caso que o cache de buffers CPU deve acelerar (reuso).
  proc (): Tensor[float32] = a * b + a)
if run(11):
  # forward+backward de mul (gradiente nos dois lados); bytes lógicos
  # aproximados: fwd 3 fluxos + bwd lê a,b,g e escreve ga,gb = 5.
  a.requiresGrad = true
  b.requiresGrad = true
  benchCase("mul_fwd_bwd_f32_8m", 8 * f32n, reps(10),
    proc (): Tensor[float32] =
      zeroGrad([a, b])
      let y = a * b
      sum(y).backward()
      y)
