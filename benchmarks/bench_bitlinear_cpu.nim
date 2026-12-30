## Bench reproduzível da inferência BitLinear empacotada (2 bits/peso)
## CPU: cpu-time + wall, pela API pública. Uso:
## bench_bitlinear_cpu [indice-do-caso] [divisor-reps]
## Checksum é a soma float64 de TODA a saída da última repetição
## (fora do tempo): A/B têm que imprimir checksum idêntico caso a
## caso quando a ordem de soma não muda; se mudar, declarar.
import std/[os, random, strformat, strutils]
import ../src/torchnim
import ../src/torchnim/tensor as tnst
import ../src/torchnim/nn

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

let only = if paramCount() >= 1: parseInt(paramStr(1)) else: -1
let repsDiv = if paramCount() >= 2: parseInt(paramStr(2)) else: 1
proc reps(base: int): int = max(3, base div repsDiv)
proc run(i: int): bool = only < 0 or i == only

var rng = initRand(42)
let lin = initBitLinear[float32](4096, 4096, rng)
let packed = packWeights(lin)
let x1 = randn[float32](@[1, 4096], rng, 1.0, false)
let x4 = randn[float32](@[4, 4096], rng, 1.0, false)
let x32 = randn[float32](@[32, 4096], rng, 1.0, false)
let linSmall = initBitLinear[float32](512, 1024, rng)
let packedSmall = packWeights(linSmall)
let xs = randn[float32](@[1, 512], rng, 1.0, false)

if run(0): benchCase("packed_m1_4096x4096", reps(20),
  proc (): Tensor[float32] = forwardPacked(packed, x1))
if run(1): benchCase("packed_m4_4096x4096", reps(20),
  proc (): Tensor[float32] = forwardPacked(packed, x4))
if run(2): benchCase("packed_m32_4096x4096", reps(20),
  proc (): Tensor[float32] = forwardPacked(packed, x32))
if run(3): benchCase("packed_m1_512x1024", reps(50),
  proc (): Tensor[float32] = forwardPacked(packedSmall, xs))

let bl = initBitLinear[float32](1024, 1024, rng)
let xt = randn[float32](@[64, 1024], rng, 1.0, true)
if run(4):
  var y: Tensor[float32]
  for _ in 1 .. 2: y = ternaryQuantize(bl.weight)
  let cpu0 = now(CLOCK_PROCESS_CPUTIME_ID)
  for _ in 1 .. reps(20): y = ternaryQuantize(bl.weight)
  let cpu = now(CLOCK_PROCESS_CPUTIME_ID) - cpu0
  var cs = 0.0
  for i in 0 ..< y.numel: cs += float64(y.getFlat(i))
  echo &"quantize_1024x1024 cpu_ms={cpu * 1000 / float64(reps(20)):.3f} checksum={cs:.6f}"
if run(5):
  proc step(): float64 =
    tnst.zeroGrad([xt, bl.weight, bl.bias])
    let y = bl.forward(xt)
    sum(y).backward()
    float64(y.getFlat(7)) + float64(bl.weight.grad[7])
  var cs = 0.0
  for _ in 1 .. 2: cs = step()
  let cpu0 = now(CLOCK_PROCESS_CPUTIME_ID)
  for _ in 1 .. reps(10): cs = step()
  let cpu = now(CLOCK_PROCESS_CPUTIME_ID) - cpu0
  echo &"bitlinear_fwd_bwd_64x1024 cpu_ms={cpu * 1000 / float64(reps(10)):.3f} checksum={cs:.6f}"
