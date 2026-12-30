## Bench de LayerNorm/RMSNorm CPU: cpu-time + wall, API pública.
## Uso: bench_ln_cpu [indice-do-caso] [divisor-reps]
## Checksum: soma float64 da saída + gradientes (fora do tempo).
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

var rng = initRand(42)
let x = randn[float32](@[4096, 1024], rng, 1.0, true)
let ln = initLayerNorm[float32](1024)
let xng = randn[float32](@[4096, 1024], rng, 1.0, false)
let lnNg = initLayerNorm[float32](1024)
lnNg.weight.requiresGrad = false
lnNg.bias.requiresGrad = false

if run(0): benchCase("ln_fwd_bwd_4096x1024", reps(10),
  proc (): float64 =
    tnst.zeroGrad([x, ln.weight, ln.bias])
    let y = ln.forward(x)
    sum(y).backward()
    float64(y.getFlat(0)) + float64(x.grad[0]) +
      float64(ln.weight.grad[0]) + float64(ln.bias.grad[0]))
if run(1): benchCase("ln_fwd_nograd_4096x1024", reps(20),
  proc (): float64 = float64(lnNg.forward(xng).getFlat(12345)))
when declared(initRMSNorm):
  let rms = initRMSNorm[float32](1024)
  if run(2): benchCase("rms_fwd_bwd_4096x1024", reps(10),
    proc (): float64 =
      tnst.zeroGrad([x, rms.weight])
      let y = rms.forward(x)
      sum(y).backward()
      float64(y.getFlat(0)) + float64(x.grad[0]) +
        float64(rms.weight.grad[0]))
  if run(3): benchCase("rms_fwd_nograd_4096x1024", reps(20),
    proc (): float64 =
      var r2 = initRMSNorm[float32](1024)
      r2.weight.requiresGrad = false
      float64(r2.forward(xng).getFlat(12345)))
