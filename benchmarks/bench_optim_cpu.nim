## Bench reproduzível dos otimizadores CPU (Adam/AdamW/SGD):
## cpu-time + wall, pela API pública. Uso:
## bench_optim_cpu [indice-do-caso] [divisor-reps]
## Checksum é a soma float64 de TODO o parâmetro após os steps
## (fora do tempo): A/B têm que imprimir checksum idêntico caso a
## caso quando a fórmula não muda.
import std/[os, random, strformat, strutils]
import ../src/torchnim
import ../src/torchnim/optim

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

proc benchCase[T](label: string, reps: int, p: Tensor[T],
                  step: proc ()) =
  for _ in 1 .. 2: step()          # warmup: páginas, allocator
  let cpu0 = now(CLOCK_PROCESS_CPUTIME_ID)
  let wall0 = now(CLOCK_MONOTONIC)
  for _ in 1 .. reps: step()
  let cpu = now(CLOCK_PROCESS_CPUTIME_ID) - cpu0
  let wall = now(CLOCK_MONOTONIC) - wall0
  var cs = 0.0
  for i in 0 ..< p.numel: cs += float64(p.getFlat(i))
  echo &"{label} reps={reps} " &
       &"wall_ms={wall * 1000 / float64(reps):.3f} " &
       &"cpu_ms={cpu * 1000 / float64(reps):.3f} " &
       &"checksum={cs:.6f}"

const N = 4_194_304        # 4M f32 = 16 MiB por tensor
let only = if paramCount() >= 1: parseInt(paramStr(1)) else: -1
let repsDiv = if paramCount() >= 2: parseInt(paramStr(2)) else: 1
proc reps(base: int): int = max(3, base div repsDiv)
proc run(i: int): bool = only < 0 or i == only

proc makeParam[T](n: int, seed: int): Tensor[T] =
  var rng = initRand(seed)
  result = randn[T](@[n], rng, 0.5, true)
  zeroGrad([result])  # grad preguiçoso
  for i in 0 ..< n:
    result.grad[i] = T(0.001 * float64((i mod 97) - 48))

if run(0):
  let p = makeParam[float32](N, 42)
  var opt = initAdamW[float32]([p], lr = 1e-3)
  benchCase("adamw_f32_4m", reps(20), p, proc () = opt.step())
if run(1):
  let p = makeParam[float32](N, 43)
  var opt = initAdam[float32]([p], lr = 1e-3, weightDecay = 0.01)
  benchCase("adam_l2_f32_4m", reps(20), p, proc () = opt.step())
if run(2):
  let p = makeParam[float64](N div 2, 44)
  var opt = initAdamW[float64]([p], lr = 1e-3)
  benchCase("adamw_f64_2m", reps(20), p, proc () = opt.step())
if run(3):
  let p = makeParam[float32](N, 45)
  var opt = initSGD[float32]([p], lr = 0.01, momentum = 0.9,
                             weightDecay = 0.0001)
  benchCase("sgd_mom_wd_f32_4m", reps(20), p, proc () = opt.step())
if run(4):
  let p = makeParam[float64](N div 2, 46)
  var opt = initSGD[float64]([p], lr = 0.01, momentum = 0.9)
  benchCase("sgd_mom_f64_2m", reps(20), p, proc () = opt.step())
