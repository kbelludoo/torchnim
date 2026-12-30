## Bench da fusão elementwise gerada em compilação (fused1/2/3)
## contra o eager do próprio torchnim: cpu-time + wall, API pública.
## Uso: bench_fused_cpu [indice-do-caso] [divisor-reps]
## Checksum é a soma float64 de TODA a saída da última repetição:
## eager e fundido têm que imprimir checksum idêntico no mesmo caso.
import std/[math, os, random, strformat, strutils]
import ../src/torchnim

type Timespec = object
  tv_sec: clong
  tv_nsec: clong
proc clock_gettime(clk: cint, ts: ptr Timespec): cint
  {.importc, header: "<time.h>".}
const CLOCK_MONOTONIC = 1.cint
const CLOCK_PROCESS_CPUTIME_ID = 2.cint

proc now(clk: cint): float64 =
  var ts: Timespec
  discard clock_gettime(clk, addr ts)
  float64(ts.tv_sec) + float64(ts.tv_nsec) * 1e-9

proc benchCase(label: string, reps: int,
               body: proc (): Tensor[float32]) =
  var y: Tensor[float32]
  for _ in 1 .. 2: y = body()
  let cpu0 = now(CLOCK_PROCESS_CPUTIME_ID)
  let wall0 = now(CLOCK_MONOTONIC)
  for _ in 1 .. reps: y = body()
  let cpu = now(CLOCK_PROCESS_CPUTIME_ID) - cpu0
  let wall = now(CLOCK_MONOTONIC) - wall0
  var cs = 0.0
  for i in 0 ..< y.numel: cs += float64(y.getFlat(i))
  echo &"{label} reps={reps} " &
       &"wall_ms={wall * 1000 / float64(reps):.3f} " &
       &"cpu_ms={cpu * 1000 / float64(reps):.3f} " &
       &"checksum={cs:.6f}"

const N = 8_388_608
let only = if paramCount() >= 1: parseInt(paramStr(1)) else: -1
let repsDiv = if paramCount() >= 2: parseInt(paramStr(2)) else: 1
proc reps(base: int): int = max(3, base div repsDiv)
proc run(i: int): bool = only < 0 or i == only

var rng = initRand(42)
let a = randn[float32](@[N], rng, 0.5, false)
let b = randn[float32](@[N], rng, 0.5, false)
let c = randn[float32](@[N], rng, 0.5, false)

if run(0): benchCase("eager_mul_add_8m", reps(20),
  proc (): Tensor[float32] = a * b + c)
if run(1): benchCase("fused_mul_add_8m", reps(20),
  proc (): Tensor[float32] = fused3(a, b, c, x * y + z))
if run(2): benchCase("eager_relu_add_8m", reps(20),
  proc (): Tensor[float32] = relu(a + b))
if run(3): benchCase("fused_relu_add_8m", reps(20),
  proc (): Tensor[float32] =
    fused2(a, b, max(x + y, 0'f32)))
if run(4): benchCase("eager_tanh_add_8m", reps(10),
  proc (): Tensor[float32] = tanh(a + b))
if run(5): benchCase("fused_tanh_add_8m", reps(10),
  proc (): Tensor[float32] =
    fused2(a, b, float32(math.tanh(float64(x + y)))))
if run(6): benchCase("eager_silu_8m", reps(10),
  proc (): Tensor[float32] = a * sigmoid(a))
if run(7): benchCase("fused_silu_8m", reps(10),
  proc (): Tensor[float32] =
    fused1(a, x / (1'f32 + float32(math.exp(-float64(x))))))
if run(8): benchCase("silu_kernel_8m", reps(10),
  proc (): Tensor[float32] = silu(a))
