## Benchmark simples de matmul (forward e forward+backward).
## Não é comparação com PyTorch ainda — isso é a fase 4, com o mesmo
## modelo/dataset dos dois lados. Aqui é só para acompanhar regressão.
import std/[random, strformat, times]
import ../src/torchnim

proc bench[T](n, reps: int) =
  var rng = initRand(42)
  let a = randn[T](@[n, n], rng, 0.1, true)
  let b = randn[T](@[n, n], rng, 0.1, true)
  var checksum = 0.0
  var t0 = cpuTime()
  for _ in 1 .. reps:
    checksum += float64(matmul(a, b).getFlat(0))
  let fwd = (cpuTime() - t0) / reps.float64
  t0 = cpuTime()
  for _ in 1 .. reps:
    zeroGrad([a, b])
    sum(matmul(a, b)).backward()
  let fwdBwd = (cpuTime() - t0) / reps.float64
  let gflops = 2.0 * float64(n * n * n) / fwd / 1e9
  echo &"{n}x{n} {$T}: forward {fwd * 1000:.2f} ms ({gflops:.2f} GFLOPS), " &
       &"forward+backward {fwdBwd * 1000:.2f} ms  [checksum {checksum:.4f}]"

bench[float64](256, 20)
bench[float64](512, 5)
bench[float32](512, 5)
