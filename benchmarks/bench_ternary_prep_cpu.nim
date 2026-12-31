## Bench do preparo ternário no forward CPU (BitLinear e forwardBit):
## cpu-time + wall, pela API pública. Uso:
## bench_ternary_prep_cpu [indice-do-caso] [divisor-reps]
## Checksum é soma float64 da saída (+ gradientes no fwd+bwd) da
## última repetição, fora do tempo: A/B têm que imprimir checksum
## idêntico caso a caso (preparo fundido não muda valor nenhum).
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

proc benchCase(label: string, reps: int, body: proc (): float64) =
  var cs = 0.0
  for _ in 1 .. 2: cs = body()
  let cpu0 = now(CLOCK_PROCESS_CPUTIME_ID)
  let wall0 = now(CLOCK_MONOTONIC)
  for _ in 1 .. reps: cs = body()
  let cpu = now(CLOCK_PROCESS_CPUTIME_ID) - cpu0
  let wall = now(CLOCK_MONOTONIC) - wall0
  echo &"{label} reps={reps} " &
       &"wall_ms={wall * 1000 / float64(reps):.3f} " &
       &"cpu_ms={cpu * 1000 / float64(reps):.3f} " &
       &"checksum={cs:.6f}"

let only = if paramCount() >= 1: parseInt(paramStr(1)) else: -1
let repsDiv = if paramCount() >= 2: parseInt(paramStr(2)) else: 1
proc reps(base: int): int = max(3, base div repsDiv)
proc run(i: int): bool = only < 0 or i == only

proc sumAll(t: Tensor[float32]): float64 =
  for i in 0 ..< t.numel: result += float64(t.getFlat(i))
proc sumGrad(t: Tensor[float32]): float64 =
  for v in t.grad: result += float64(v)

var rng = initRand(42)
# lote pequeno do especialista: peso 512x512, lote 32
let bl = initBitLinear[float32](512, 512, rng)
let x32 = randn[float32](@[32, 512], rng, 1.0, true)
let lin = initLinear[float32](512, 512, rng)
# treino maior: 64x1024x1024
let blBig = initBitLinear[float32](1024, 1024, rng)
let x64 = randn[float32](@[64, 1024], rng, 1.0, true)
let linBig = initLinear[float32](1024, 1024, rng)

if run(0): benchCase("bitlinear_fwd_32x512x512", reps(50),
  proc (): float64 = sumAll(bl.forward(x32)))
if run(1): benchCase("bitlinear_fwd_bwd_32x512x512", reps(50),
  proc (): float64 =
    tnst.zeroGrad([x32, bl.weight, bl.bias])
    let y = bl.forward(x32)
    sum(y).backward()
    sumAll(y) + sumGrad(x32) + sumGrad(bl.weight) + sumGrad(bl.bias))
if run(2): benchCase("forwardbit_fwd_32x512x512", reps(50),
  proc (): float64 = sumAll(lin.forwardBit(x32)))
if run(3): benchCase("forwardbit_fwd_bwd_32x512x512", reps(50),
  proc (): float64 =
    tnst.zeroGrad([x32, lin.weight, lin.bias])
    let y = lin.forwardBit(x32)
    sum(y).backward()
    sumAll(y) + sumGrad(x32) + sumGrad(lin.weight) + sumGrad(lin.bias))
if run(4): benchCase("bitlinear_fwd_bwd_64x1024x1024", reps(20),
  proc (): float64 =
    tnst.zeroGrad([x64, blBig.weight, blBig.bias])
    let y = blBig.forward(x64)
    sum(y).backward()
    sumAll(y) + sumGrad(x64) + sumGrad(blBig.weight) +
      sumGrad(blBig.bias))
if run(5): benchCase("forwardbit_fwd_bwd_64x1024x1024", reps(20),
  proc (): float64 =
    tnst.zeroGrad([x64, linBig.weight, linBig.bias])
    let y = linBig.forwardBit(x64)
    sum(y).backward()
    sumAll(y) + sumGrad(x64) + sumGrad(linBig.weight) +
      sumGrad(linBig.bias))
# preparo isolado, velho contra fundido, no mesmo processo
if run(6): benchCase("prep_velho_bitlinear_512x512", reps(100),
  proc (): float64 =
    sumAll(contiguous(ternaryQuantize(bl.weight).t)))
if run(7): benchCase("prep_fundido_bitlinear_512x512", reps(100),
  proc (): float64 = sumAll(ternaryQuantizeT(bl.weight, false)))
if run(8): benchCase("prep_velho_forwardbit_512x512", reps(100),
  proc (): float64 =
    let wT = contiguous(detach(lin.weight).t)
    sumAll(contiguous(ternaryQuantize(wT).t)))
if run(9): benchCase("prep_fundido_forwardbit_512x512", reps(100),
  proc (): float64 = sumAll(ternaryQuantizeT(lin.weight, true)))
