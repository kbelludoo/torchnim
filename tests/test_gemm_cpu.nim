## GEMM CPU contra referência ingênua: formas ímpares/borda (não
## múltiplas de MR/NR/MC/NC), retangulares e os três sentidos
## (forward, dA, dB). Rodar com OMP_NUM_THREADS=1 e =4 e com
## TORCHNIM_GEMM=avx2/avx512 para cobrir pool, serial e dispatch.
import std/[math, random, unittest]
import ../src/torchnim

proc checkShape[T](m, k, n: int, tol: float64) =
  var rng = initRand(1234 + m * 100 + k * 10 + n)
  let a = randn[T](@[m, k], rng, 0.1, true)
  let b = randn[T](@[k, n], rng, 0.1, true)
  let y = matmul(a, b)
  for i in 0 ..< m:
    for j in 0 ..< n:
      var s = 0.0
      for kk in 0 ..< k:
        s += float64(a[i, kk]) * float64(b[kk, j])
      check abs(float64(y[i, j]) - s) < tol
  # backward com gradiente de saída conhecido: loss = sum(y * g)
  var grng = initRand(99)
  let g = randn[T](@[m, n], grng, 0.1, false)
  zeroGrad([a, b])
  sum(matmul(a, b) * g).backward()
  for i in 0 ..< m:
    for kk in 0 ..< k:
      var s = 0.0
      for j in 0 ..< n:
        s += float64(g[i, j]) * float64(b[kk, j])
      check abs(float64(a.grad[i * k + kk]) - s) < tol
  for kk in 0 ..< k:
    for j in 0 ..< n:
      var s = 0.0
      for i in 0 ..< m:
        s += float64(a[i, kk]) * float64(g[i, j])
      check abs(float64(b.grad[kk * n + j]) - s) < tol

suite "GEMM CPU vs referência ingênua":
  test "formas ímpares e retangulares f32":
    for (m, k, n) in [(1, 1, 1), (3, 5, 7), (6, 16, 32), (7, 33, 31),
                      (65, 33, 129), (129, 257, 65), (64, 128, 96),
                      (200, 40, 180)]:
      checkShape[float32](m, k, n, 1e-3)
  test "formas ímpares e retangulares f64":
    for (m, k, n) in [(3, 5, 7), (65, 33, 129), (129, 65, 97)]:
      checkShape[float64](m, k, n, 1e-9)
  test "forma grande o bastante p/ threads e sonda de dispatch":
    checkShape[float32](256, 256, 256, 1e-2)
