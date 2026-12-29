## Benchmark de passo de treino MLP (forward+backward+AdamW),
## melhor de N repetições. Mede o caminho inteiro: GEMM, bias,
## ativação, redução e otimizador.
import std/[random, strformat, times]
import ../src/torchnim

proc bench(batch, hidden, reps: int) =
  var rng = initRand(42)
  let x = randn[float32](@[batch, hidden], rng, 0.1)
  let l1 = initLinear[float32](hidden, hidden, rng)
  let l2 = initLinear[float32](hidden, hidden, rng)
  let params = l1.parameters & l2.parameters
  var opt = initAdamW[float32](params, lr = 1e-3)
  var best = Inf
  var checksum = 0.0
  for _ in 1 .. reps:
    zeroGrad(params)
    let t0 = epochTime()
    let loss = mean(l2.forward(relu(l1.forward(x))))
    loss.backward()
    opt.step()
    checksum += float64(loss.item)
    best = min(best, epochTime() - t0)
  let gflops = 6.0 * float64(batch * hidden * hidden) / best / 1e9
  echo &"MLP {batch}x{hidden}x{hidden} f32 passo: {best * 1000:.2f} ms " &
       &"({gflops:.1f} GFLOPS) [checksum {checksum:.4f}]"

bench(512, 512, 15)
bench(256, 1024, 9)
