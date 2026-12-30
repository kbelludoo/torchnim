## Bench de crossEntropyLoss CPU: cpu-time + wall, API pública.
import std/[random, strformat]
import ../src/torchnim
import ../src/torchnim/tensor as tnst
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

var rng = initRand(42)
let x = randn[float32](@[4096, 1024], rng, 1.0, true)
var targets = newSeq[int](4096)
for i in 0 ..< 4096: targets[i] = i mod 1024
proc step(): float64 =
  tnst.zeroGrad([x])
  let l = crossEntropyLoss(x, targets)
  l.backward()
  float64(l.getFlat(0)) + float64(x.grad[5])
var cs = 0.0
for _ in 1 .. 2: cs = step()
let cpu0 = now(2)
let wall0 = now(1)
for _ in 1 .. 10: cs = step()
let cpu = now(2) - cpu0
let wall = now(1) - wall0
echo &"crossent_fwd_bwd_4096x1024 reps=10 wall_ms={wall * 100:.3f} cpu_ms={cpu * 100:.3f} checksum={cs:.6f}"
