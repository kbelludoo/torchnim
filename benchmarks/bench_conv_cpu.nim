## Bench de Conv2d CPU: cpu-time + wall, API pública.
## Uso: bench_conv_cpu [indice-do-caso]
import std/[os, random, strformat, strutils]
import ../src/torchnim
import ../src/torchnim/nn

type Timespec = object
  tv_sec: clong
  tv_nsec: clong
proc clock_gettime(clk: cint, ts: ptr Timespec): cint
  {.importc, header: "<time.h>".}
proc now(clk: cint): float64 =
  var ts: Timespec
  discard clock_gettime(clk, addr ts)
  float64(ts.tv_sec) + float64(ts.tv_nsec) * 1e-9

proc benchCase(label: string, reps: int, body: proc (): float64) =
  var cs = 0.0
  for _ in 1 .. 2: cs = body()
  let cpu0 = now(2)
  let wall0 = now(1)
  for _ in 1 .. reps: cs = body()
  let cpu = now(2) - cpu0
  let wall = now(1) - wall0
  echo &"{label} reps={reps} " &
       &"wall_ms={wall * 1000 / float64(reps):.3f} " &
       &"cpu_ms={cpu * 1000 / float64(reps):.3f} " &
       &"checksum={cs:.6f}"

let only = if paramCount() >= 1: parseInt(paramStr(1)) else: -1
proc run(i: int): bool = only < 0 or i == only
var rng = initRand(42)
let conv = initConv2d[float32](3, 32, 3, rng, padding = 1)
let img = randn[float32](@[64, 3, 28, 28], rng, 1.0, true)
if run(0): benchCase("conv_fwd_bwd_64x3x28x28_c32k3p1", 5,
  proc (): float64 =
    zeroGrad([img, conv.weight, conv.bias])
    let y = conv.forward(img)
    sum(y).backward()
    float64(y.getFlat(7)) + float64(img.grad[7]) +
      float64(conv.weight.grad[7]))
let conv2 = initConv2d[float32](32, 64, 3, rng, padding = 1)
let img2 = randn[float32](@[32, 32, 14, 14], rng, 1.0, true)
if run(1): benchCase("conv_fwd_bwd_32x32x14x14_c64k3p1", 5,
  proc (): float64 =
    zeroGrad([img2, conv2.weight, conv2.bias])
    let y = conv2.forward(img2)
    sum(y).backward()
    float64(y.getFlat(7)) + float64(img2.grad[7]) +
      float64(conv2.weight.grad[7]))
