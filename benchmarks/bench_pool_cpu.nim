## Bench de pooling CPU: cpu-time + wall, API pública.
## Uso: bench_pool_cpu [indice-do-caso]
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
let img = randn[float32](@[64, 32, 28, 28], rng, 1.0, true)
if run(0): benchCase("maxpool_fwd_bwd_64x32x28x28_k2", 10,
  proc (): float64 =
    zeroGrad([img])
    let y = maxPool2d(img, 2)
    sum(y).backward()
    float64(y.getFlat(7)) + float64(img.grad[7]))
if run(1): benchCase("avgpool_fwd_bwd_64x32x28x28_k2", 10,
  proc (): float64 =
    zeroGrad([img])
    let y = avgPool2d(img, 2)
    sum(y).backward()
    float64(y.getFlat(7)) + float64(img.grad[7]))
