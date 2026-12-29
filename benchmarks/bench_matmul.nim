## Benchmark de matmul e elementwise (forward e forward+backward).
## Melhor de N repetições (a máquina compartilhada tem ruído; o mínimo
## é a medida menos contaminada). Sem PyTorch nesta máquina para
## comparar — baseline é o próprio torchnim antes da fase 4.
import std/[random, strformat, times]
import ../src/torchnim

proc bench[T](n, reps: int) =
  var rng = initRand(42)
  let a = randn[T](@[n, n], rng, 0.1, true)
  let b = randn[T](@[n, n], rng, 0.1, true)
  var checksum = 0.0
  var bestFwd = Inf
  for _ in 1 .. reps:
    let t0 = epochTime()
    let y = matmul(a, b)
    checksum += float64(y.getFlat(0))
    freeGraph(y)
    bestFwd = min(bestFwd, epochTime() - t0)
  var bestBwd = Inf
  for _ in 1 .. reps:
    zeroGrad([a, b])
    let t0 = epochTime()
    sum(matmul(a, b)).backward()
    bestBwd = min(bestBwd, epochTime() - t0)
  let gflops = 2.0 * float64(n * n * n) / bestFwd / 1e9
  echo &"matmul {n}x{n} {$T}: forward {bestFwd * 1000:.2f} ms " &
       &"({gflops:.2f} GFLOPS), forward+backward {bestBwd * 1000:.2f} ms" &
       &"  [checksum {checksum:.4f}]"

proc benchElem[T](n, reps: int) =
  var rng = initRand(42)
  let a = randn[T](@[n], rng, 0.1, true)
  let b = randn[T](@[n], rng, 0.1, true)
  var checksum = 0.0
  var best = Inf
  for _ in 1 .. reps:
    let t0 = epochTime()
    let y = a * b + a
    checksum += float64(y.getFlat(0))
    freeGraph(y)
    best = min(best, epochTime() - t0)
  let gbs = float64(n * sizeof(T) * 5) / best / 1e9
  echo &"elementwise {n} {$T} (a*b+a): {best * 1000:.2f} ms " &
       &"({gbs:.2f} GB/s)  [checksum {checksum:.4f}]"

bench[float32](512, 15)
bench[float32](1024, 7)
bench[float64](512, 15)
bench[float64](1024, 7)
benchElem[float32](8_000_000, 7)
benchElem[float64](8_000_000, 7)
