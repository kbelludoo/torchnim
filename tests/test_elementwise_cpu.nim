## Elementwise/redução CPU: inferência sem grafo/grad, kernels
## especializados (forward+backward), libmvec, reduções vetoriais e
## fast-paths de max/argmax. Rodar: nim c -r -d:release --mm:orc
## tests/test_elementwise_cpu.nim (TORCHNIM_NO_VEC_MATH=1 também).
import std/[math, random, unittest]
import ../src/torchnim

suite "elementwise/redução CPU":
  test "inferência não aloca grad nem monta grafo":
    var rng = initRand(1)
    let a = randn[float32](@[1000], rng, 0.5, false)
    let b = randn[float32](@[1000], rng, 0.5, false)
    let y = relu(a * b + 1.5)
    check y.grad.len == 0
    check a.grad.len == 0
    check sum(y).grad.len == 0
    check y.reshape(@[10, 100]).grad.len == 0
    for i in 0 ..< 1000:
      check abs(float64(y.getFlat(i)) -
                max(0.0, float64(a.getFlat(i)) *
                         float64(b.getFlat(i)) + 1.5)) < 1e-6

  test "requiresGrad ligado à mão: zeroGrad/backward materializam":
    let a = tensor(@[1.0'f32, 2.0, 3.0])
    a.requiresGrad = true
    zeroGrad([a])
    check a.grad == @[0.0'f32, 0, 0]
    sum(a * a).backward()
    check a.grad == @[2.0'f32, 4, 6]

  test "backward binário: modos broadcast e ímpares":
    # sufixo (bias), escalar por linha e mesmo shape, tamanho ímpar
    var rng = initRand(2)
    let a = randn[float64](@[37, 53], rng, 0.5, true)
    let bias = randn[float64](@[53], rng, 0.5, true)
    let col = randn[float64](@[37, 1], rng, 0.5, true)
    zeroGrad([a, bias, col])
    sum((a + bias) * col - a / (bias + 3.0)).backward()
    # referência ingênua em float64
    var ga = newSeq[float64](37 * 53)
    var gbias = newSeq[float64](53)
    var gcol = newSeq[float64](37)
    for r in 0 ..< 37:
      for j in 0 ..< 53:
        let x = float64(a[r, j])
        let bb = float64(bias[j])
        let c = float64(col[r, 0])
        ga[r * 53 + j] += c - 1.0 / (bb + 3.0)
        gbias[j] += c + x / ((bb + 3.0) * (bb + 3.0))
        gcol[r] += x + bb
    for i in 0 ..< ga.len:
      check abs(float64(a.grad[i]) - ga[i]) < 1e-9
    for j in 0 ..< 53:
      check abs(float64(bias.grad[j]) - gbias[j]) < 1e-9
    for r in 0 ..< 37:
      check abs(float64(col.grad[r]) - gcol[r]) < 1e-9

  test "unárias vetorizadas: valor e backward (cauda ímpar)":
    var rng = initRand(3)
    let n = 100_003  # não múltiplo de 8/4: exercita a cauda
    let a = randn[float32](@[n], rng, 0.7, false)
    for (y, f) in [(tanh(a), proc (x: float64): float64 = tanh(x)),
                   (exp(a), proc (x: float64): float64 = exp(x)),
                   (sigmoid(a),
                    proc (x: float64): float64 = 1.0 / (1.0 + exp(-x))),
                   (gelu(a), proc (x: float64): float64 =
                      0.5 * x * (1.0 + tanh(0.7978845608028654 *
                        (x + 0.044715 * x * x * x))))]:
      var mx = 0.0
      for i in 0 ..< n:
        mx = max(mx, abs(float64(y.getFlat(i)) -
                         f(float64(a.getFlat(i)))))
      check mx < 2e-6  # libmvec ~1 ulp; escalar também passa
    let pos = relu(a) + 0.5
    let lg = log(pos)
    let sq = sqrt(pos)
    for i in 0 ..< n:
      let x = float64(pos.getFlat(i))
      check abs(float64(lg.getFlat(i)) - ln(x)) < 2e-6
      check abs(float64(sq.getFlat(i)) - sqrt(x)) < 1e-6
    # extremos do exp vetorizado: overflow inf, underflow 0, NaN
    let ext = exp(tensor(@[100.0'f32, -200, 0, 1, NaN, 88, -80, 2]))
    check ext.getFlat(0) == Inf
    check ext.getFlat(1) == 0.0'f32
    check abs(float64(ext.getFlat(2)) - 1.0) < 1e-7
    check abs(float64(ext.getFlat(3)) - exp(1.0)) < 1e-6
    check ext.getFlat(4).isNaN
    check abs(float64(ext.getFlat(6)) / exp(-80.0) - 1.0) < 1e-5
    # backward de tanh/sigmoid contra derivada analítica
    let g = randn[float32](@[n], rng, 0.5, true)
    zeroGrad([g])
    sum(tanh(g) + sigmoid(g)).backward()
    for i in 0 ..< n:
      let x = float64(g.getFlat(i))
      let t = tanh(x)
      let s = 1.0 / (1.0 + exp(-x))
      check abs(float64(g.grad[i]) -
                ((1.0 - t * t) + s * (1.0 - s))) < 2e-6

  test "soma grande vetorial contra referência float64":
    var rng = initRand(4)
    let a = randn[float32](@[1_000_003], rng, 1.0, true)
    var ref64 = 0.0
    for i in 0 ..< a.numel:
      ref64 += float64(a.getFlat(i))
    let total = sum(a)
    # ordem vetorial: erro bem abaixo do sequencial float32
    check abs(float64(total.item) - ref64) < 0.05
    zeroGrad([a])
    total.backward()
    for i in [0, 1, 500_000, 1_000_002]:
      check a.grad[i] == 1.0'f32

  test "sum/mean última e primeira dim, com backward":
    var rng = initRand(5)
    let a = randn[float64](@[41, 67], rng, 0.5, true)
    let last = sum(a, dim = -1)
    let first = sum(a, dim = 0)
    let meanFirst = mean(a, dim = 0)
    for r in 0 ..< 41:
      var s = 0.0
      for j in 0 ..< 67: s += float64(a[r, j])
      check abs(float64(last.getFlat(r)) - s) < 1e-9
    for j in 0 ..< 67:
      var s = 0.0
      for r in 0 ..< 41: s += float64(a[r, j])
      check abs(float64(first.getFlat(j)) - s) < 1e-9
      check abs(float64(meanFirst.getFlat(j)) - s / 41.0) < 1e-9
    check sum(a, dim = 0, keepdim = true).shape == @[1, 67]
    zeroGrad([a])
    (sum(last) + sum(first)).backward()
    for i in 0 ..< a.numel:
      check abs(float64(a.grad[i]) - 2.0) < 1e-12

  test "max/argmax última e primeira dim, empate e backward":
    let a = tensor(@[@[1.0'f32, 5, 5, 2], @[7, 0, 7, 1],
                     @[3, 3, 2, 9]])
    check max(a, dim = -1).data == @[5.0'f32, 7, 9]
    check argmax(a, dim = -1) == @[1, 0, 3]  # empate: primeiro
    check max(a, dim = 0).data == @[7.0'f32, 5, 7, 9]
    check argmax(a, dim = 0) == @[1, 0, 1, 2]
    check max(a, dim = 1, keepdim = true).shape == @[3, 1]
    let g = tensor(@[@[1.0'f32, 5, 5, 2], @[7, 0, 7, 1]],
                    requiresGrad = true)
    zeroGrad([g])
    sum(max(g, dim = -1)).backward()
    check g.grad == @[0.0'f32, 1, 0, 0, 1, 0, 0, 0]
    # regressão: max inferência grande (threads por linha)
    # escrevia fora do buffer de saída [rows]
    var big = newSeq[float32](4096 * 1024)
    for i in 0 ..< big.len:
      big[i] = float32((i * 37) mod 101) / 10.0'f32
    let bt = tensor(big, @[4096, 1024], false)
    let bm = max(bt, dim = -1)
    check bm.shape == @[4096]
    for r in [0, 1000, 4095]:
      var expect = 0.0'f32
      for j in 0 ..< 1024:
        expect = max(expect, big[r * 1024 + j])
      check bm.data[r] == expect
    zeroGrad([g])
    sum(max(g, dim = 0)).backward()
    check g.grad == @[0.0'f32, 1, 0, 1, 1, 0, 1, 0]

  test "view sem gradiente e com gradiente":
    var rng = initRand(6)
    let a = randn[float32](@[30, 40], rng, 0.5, false)
    let t = a.t
    check t.shape == @[40, 30]
    check t.getFlat(1) == a.getFlat(40)
    check sum(t).item == sum(a).item or
          abs(float64(sum(t).item) - float64(sum(a).item)) < 1e-3
    let g = randn[float64](@[6, 5], rng, 0.5, true)
    zeroGrad([g])
    sum(g.t * g.t).backward()
    for i in 0 ..< g.numel:
      check abs(float64(g.grad[i]) - 2.0 * float64(g.getFlat(i))) < 1e-9

  test "softmax linhas somam 1 (exp vetorizado)":
    var rng = initRand(7)
    let a = randn[float32](@[128, 257], rng, 1.0, true)
    let y = softmax(a)
    for r in 0 ..< 128:
      var s = 0.0
      for j in 0 ..< 257: s += float64(y[r, j])
      check abs(s - 1.0) < 1e-5
    zeroGrad([a])
    sum(y * y).backward()
    var gsum = 0.0
    for i in 0 ..< a.numel: gsum += abs(float64(a.grad[i]))
    check gsum > 0.0

  test "fused1/2/3 gerados em compilação == eager; empty":
    var rng = initRand(8)
    let a = randn[float32](@[1000], rng, 0.5, false)
    let b = randn[float32](@[1000], rng, 0.5, false)
    let c = randn[float32](@[1000], rng, 0.5, false)
    let y = fused3(a, b, c, x * y + z)
    let ye = a * b + c
    check y.grad.len == 0
    for i in 0 ..< 1000:
      check abs(float64(y.getFlat(i)) - float64(ye.getFlat(i))) < 1e-6
    let r = fused2(a, b, max(x + y, 0'f32))
    let re = relu(a + b)
    for i in 0 ..< 1000:
      check r.getFlat(i) == re.getFlat(i)
    let e = empty[float32](@[4])
    check e.shape == @[4]
    check e.grad.len == 0

  test "silu == x*sigmoid(x), gradcheck numérico":
    var rng = initRand(9)
    let a = randn[float64](@[50], rng, 1.0, true)
    let y = silu(a)
    let ye = a * sigmoid(a)
    for i in 0 ..< 50:
      check abs(float64(y.getFlat(i)) - float64(ye.getFlat(i))) < 1e-12
    zeroGrad([a])
    sum(y).backward()
    for i in [0, 7, 49]:
      let h = 1e-6
      let orig = a.getFlat(i)
      a.setFlat(i, orig + h)
      let lp = sum(silu(a)).item
      a.setFlat(i, orig - h)
      let lm = sum(silu(a)).item
      a.setFlat(i, orig)
      check abs(float64(a.grad[i]) - (lp - lm) / (2 * h)) < 1e-6

  test "saída grande sem cópia escondida: valor e semântica de cópia":
    # Regressão do `sink` em fromData/node: a saída da op não pode
    # ser copiada ao virar tensor (era ~4,8 cpu_ms num add 8M),
    # mas `tensor(seq)` do usuário continua copiando, como o
    # torch.tensor: mutar o seq depois não muda o tensor.
    var rng = initRand(11)
    let a = randn[float32](@[1_000_000], rng, 0.5, false)
    let b = randn[float32](@[1_000_000], rng, 0.5, false)
    var esperado = 0.0
    for i in 0 ..< 1_000_000:
      esperado += float64(a.getFlat(i)) + float64(b.getFlat(i))
    var y: Tensor[float32]
    for rep in 1 .. 5:
      y = a + b
      var soma = 0.0
      for i in 0 ..< 1_000_000: soma += float64(y.getFlat(i))
      check abs(soma - esperado) < 1e-3
    let view = y.reshape(@[1000, 1000])
    y = nil
    check abs(float64(view.getFlat(0)) -
              float64(a.getFlat(0)) - float64(b.getFlat(0))) < 1e-6
    var z: Tensor[float32]
    for rep in 1 .. 3:
      z = zeros[float32](@[1_000_000])
      check z.getFlat(0) == 0 and z.getFlat(500_000) == 0 and
            z.getFlat(999_999) == 0
    var dados = @[1.0'f32, 2.0, 3.0]
    let t = tensor(dados)
    dados[0] = 99.0'f32
    check t.getFlat(0) == 1.0'f32

  test "binária grande (NT store) e transcendente ímpar: valores":
    # n ímpar > 8M: faixas de thread >= 1M exercitam o caminho
    # NT (cabeça de alinhamento + cauda) onde ele liga; onde não
    # liga, o valor tem que ser o mesmo. tanh/silu ímpares
    # exercitam libmvec AVX-512 (se houver) + cauda AVX2/escalar.
    let n = 8_388_619
    var rng = initRand(12)
    let a = randn[float32](@[n], rng, 0.5, false)
    let b = randn[float32](@[n], rng, 0.5, false)
    let soma = a + b
    let prod = a * b
    let dif = a - b
    let th = tanh(a)
    let sl = silu(a)
    for i in [0, 1, 7, 8, 15, 16, 17, 1_048_575, 1_048_576,
              4_000_001, n - 2, n - 1]:
      let x = float64(a.getFlat(i))
      let y = float64(b.getFlat(i))
      check abs(float64(soma.getFlat(i)) - (x + y)) < 1e-6
      check abs(float64(prod.getFlat(i)) - x * y) < 1e-6
      check abs(float64(dif.getFlat(i)) - (x - y)) < 1e-6
      check abs(float64(th.getFlat(i)) - tanh(x)) < 2e-6
      check abs(float64(sl.getFlat(i)) -
                x / (1.0 + exp(-x))) < 2e-6
    # bias broadcast grande (NT broadcast) + relu grande (NT unária)
    let m = randn[float32](@[8192, 1024], rng, 0.5, false)
    let bias = randn[float32](@[1024], rng, 0.5, false)
    let comBias = m + bias
    let rl = relu(a)
    for i in [0, 1, 7, 8, 1023, 1024, 1025, 4_000_001,
              8192 * 1024 - 1]:
      check abs(float64(comBias.getFlat(i)) -
                float64(m.getFlat(i)) -
                float64(bias.getFlat(i mod 1024))) < 1e-6
      check rl.getFlat(i) == max(a.getFlat(i), 0.0'f32)
