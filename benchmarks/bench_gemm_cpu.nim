## Bench reproduzível do GEMM CPU: cpu-time (CLOCK_PROCESS_CPUTIME_ID,
## soma de todas as threads) + wall (CLOCK_MONOTONIC), sem gradiente,
## pela API pública. Uso: bench_gemm_cpu [indice-da-forma]
## Sem argumento roda todas; com índice roda só uma (p/ intercalar
## binários A/B forma a forma e cancelar deriva/steal do host).
## Threads via OMP_NUM_THREADS. GFLOPS_wall = 2*m*k*n/wall;
## cpu_ms/rep com N threads ~ N x wall se escalar perfeito.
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

proc bench[T](label: string, m, k, n, reps: int) =
  var rng = initRand(42)
  let a = randn[T](@[m, k], rng, 0.1, false)
  let b = randn[T](@[k, n], rng, 0.1, false)
  var checksum = 0.0
  for _ in 1 .. 2: # warmup: buffers TLS, páginas, pool OpenMP
    let y = matmul(a, b)
    checksum += float64(y.getFlat(0)) + float64(y.getFlat(m * n - 1))
  let cpu0 = now(CLOCK_PROCESS_CPUTIME_ID)
  let wall0 = now(CLOCK_MONOTONIC)
  for _ in 1 .. reps:
    let y = matmul(a, b)
    checksum += float64(y.getFlat(0)) + float64(y.getFlat(m * n - 1))
  let cpu = now(CLOCK_PROCESS_CPUTIME_ID) - cpu0
  let wall = now(CLOCK_MONOTONIC) - wall0
  let flops = 2.0 * float64(m) * float64(k) * float64(n) * float64(reps)
  echo &"{label} m={m} k={k} n={n} reps={reps} " &
       &"wall_ms={wall * 1000 / float64(reps):.3f} " &
       &"cpu_ms={cpu * 1000 / float64(reps):.3f} " &
       &"gflops_wall={flops / wall / 1e9:.2f} " &
       &"gflops_cpu={flops / cpu / 1e9:.2f} checksum={checksum:.4f}"

let shapes: seq[tuple[label: string, m, k, n, reps: int, f64: bool]] = @[
  ("f32_512", 512, 512, 512, 60, false),
  ("f32_1024", 1024, 1024, 1024, 12, false),
  ("f32_500", 500, 500, 500, 60, false),
  ("f32_64x1024x1024", 64, 1024, 1024, 60, false),
  ("f32_1024x1024x64", 1024, 1024, 64, 60, false),
  ("f32_1024x64x1024", 1024, 64, 1024, 60, false),
  ("f32_128x512x128", 128, 512, 128, 200, false),
  ("f64_512", 512, 512, 512, 40, true),
  ("f64_1024", 1024, 1024, 1024, 8, true),
]

let only = if paramCount() >= 1: parseInt(paramStr(1)) else: -1
let repsDiv = if paramCount() >= 2: parseInt(paramStr(2)) else: 1
for i, s in shapes:
  if only >= 0 and i != only: continue
  let reps = max(3, s.reps div repsDiv)
  if s.f64: bench[float64](s.label, s.m, s.k, s.n, reps)
  else: bench[float32](s.label, s.m, s.k, s.n, reps)
