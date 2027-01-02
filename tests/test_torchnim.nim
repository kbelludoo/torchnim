import std/[math, random, sequtils, unittest]
import ../src/torchnim

proc gradcheck[T](params: openArray[Tensor[T]],
                  lossFn: proc (): Tensor[T], tol = 1e-6) =
  ## Compara gradiente analítico (backward) com numérico (diferença
  ## central) em todos os elementos de todos os params.
  zeroGrad(params)
  lossFn().backward()
  let eps = 1e-6
  for p in params:
    for i in 0 ..< p.numel:
      let orig = p.getFlat(i)
      p.setFlat(i, orig + T(eps))
      let plus = float64(lossFn().item)
      p.setFlat(i, orig - T(eps))
      let minus = float64(lossFn().item)
      p.setFlat(i, orig)
      let numeric = (plus - minus) / (2 * eps)
      if abs(numeric - float64(p.grad[i])) >= tol:
        echo "gradcheck falhou: shape=", p.shape, " i=", i,
             " numérico=", numeric, " analítico=", p.grad[i]
      check abs(numeric - float64(p.grad[i])) < tol

suite "torchnim fase 0 (regressão)":
  test "matmul + bias":
    let a = tensor(@[@[1.0, 2.0], @[3.0, 4.0]])
    let w = tensor(@[@[1.0, 0.0], @[0.0, 1.0]])
    let b = tensor(@[@[10.0, 20.0]])
    let y = matmul(a, w) + b
    check y[0, 0] == 11.0 and y[0, 1] == 22.0
    check y[1, 0] == 13.0 and y[1, 1] == 24.0

  test "MLP aprende XOR":
    var rng = initRand(7)
    let x = tensor(@[@[0.0, 0.0], @[0.0, 1.0], @[1.0, 0.0], @[1.0, 1.0]])
    let y = tensor(@[@[0.0], @[1.0], @[1.0], @[0.0]])
    let l1 = linear(2, 8, rng)
    let l2 = linear(8, 1, rng)
    let params = l1.parameters & l2.parameters
    proc forward(x: Tensor[float64]): Tensor[float64] =
      sigmoid(l2.forward(tanh(l1.forward(x))))
    var loss = 1.0
    for epoch in 1 .. 3000:
      zeroGrad(params)
      let l = mseLoss(forward(x), y)
      loss = l.item
      l.backward()
      sgdStep(params, 0.5)
    check loss < 0.01
    let pred = forward(x)
    check pred[0, 0] < 0.5 and pred[1, 0] > 0.5
    check pred[2, 0] > 0.5 and pred[3, 0] < 0.5

suite "torchnim fase 1: shape, strides, views":
  test "tensor N-d e indexação":
    let a = tensor(@[1.0, 2, 3, 4, 5, 6, 7, 8], @[2, 2, 2])
    check a.shape == @[2, 2, 2]
    check a.ndim == 3 and a.numel == 8
    check a[1, 0, 1] == 6.0
    check a.isContiguous

  test "transpose é view: compartilha storage":
    var a = tensor(@[@[1.0, 2.0, 3.0], @[4.0, 5.0, 6.0]])
    let at = a.t
    check at.shape == @[3, 2]
    check not at.isContiguous
    check at[2, 1] == 6.0
    a.setFlat(1, 99.0)          # mexe no pai...
    check at[1, 0] == 99.0      # ...a view enxerga

  test "contiguous de transposta não-quadrada (regressão 2026-12-30)":
    var rng = initRand(3)
    for (r, c) in [(64, 256), (256, 64), (100, 50), (37, 129)]:
      let a = randn[float32](@[r, c], rng, 1.0)
      let t = contiguous(a.t)
      check t.shape == @[c, r]
      for i in 0 ..< r:
        for j in 0 ..< c:
          check t.getFlat(j * r + i) == a.getFlat(i * c + j)
      let ad = randn[float64](@[r, c], rng, 1.0)
      let td = contiguous(ad.t)
      for i in 0 ..< r:
        for j in 0 ..< c:
          check td.getFlat(j * r + i) == ad.getFlat(i * c + j)

  test "reshape com -1, squeeze/unsqueeze, slice, select, expand":
    let a = tensor(@[1.0, 2, 3, 4, 5, 6], @[2, 3])
    check reshape(a, @[3, -1]).shape == @[3, 2]
    check unsqueeze(a, 0).shape == @[1, 2, 3]
    check squeeze(unsqueeze(a, 0)).shape == @[2, 3]
    let s = slice(a, 1, 0, 3, step = 2)
    check s.shape == @[2, 2] and s[0, 1] == 3.0 and s[1, 1] == 6.0
    check select(a, 0, 1).data == @[4.0, 5.0, 6.0]
    let e = expand(tensor(@[@[1.0], @[2.0]]), @[2, 4])
    check e.shape == @[2, 4] and e[1, 3] == 2.0

  test "gradcheck: permute + reshape de não-contíguo + slice":
    var rng = initRand(3)
    let a = randn[float64](@[2, 3, 4], rng, 1.0, true)
    let w = randn[float64](@[4, 2], rng)
    gradcheck([a], proc (): Tensor[float64] =
      let p = permute(a, @[0, 2, 1])            # [2,4,3] não-contíguo
      let r = reshape(p, @[2, 12])
      let s = slice(r, 1, 0, 8)                 # [2,8]
      sum(tanh(matmul(s, reshape(w, @[8, 1])))))

suite "torchnim fase 1: broadcasting e elementwise":
  test "broadcast [3,1] + [1,4] e [2,3] * [3]":
    let a = tensor(@[@[1.0], @[2.0], @[3.0]])
    let b = tensor(@[@[10.0, 20.0, 30.0, 40.0]])
    let c = a + b
    check c.shape == @[3, 4]
    check c[2, 3] == 43.0 and c[0, 0] == 11.0
    let d = tensor(@[@[1.0, 2.0, 3.0], @[4.0, 5.0, 6.0]]) *
            tensor(@[10.0, 100.0, 1000.0])
    check d[1, 2] == 6000.0

  test "gradcheck: broadcast mul/add (grad soma nas dims esticadas)":
    var rng = initRand(11)
    let a = randn[float64](@[3, 1], rng, 1.0, true)
    let b = randn[float64](@[4], rng, 1.0, true)
    let c = randn[float64](@[3, 4], rng)
    gradcheck([a, b], proc (): Tensor[float64] =
      sum(tanh(a * b + c) * (a - b)))

  test "gradcheck: sub/div/exp/log/sqrt/pow/clamp/escalar":
    let a = tensor(@[@[0.5, 1.5], @[2.0, 0.8]], requiresGrad = true)
    # (0.9 e não 1.0: a-b = -0.5 cairia exatamente no kink do clamp,
    # onde a derivada numérica central não é definida)
    let b = tensor(@[@[0.9, 0.7], @[0.3, 1.2]], requiresGrad = true)
    gradcheck([a, b], proc (): Tensor[float64] =
      sum(log(exp(a) / b) + sqrt(a * b) + pow(a, 3.0) +
          clamp(a - b, -0.5, 0.5) * 2.0 - 1.0))

  test "borda de clamp/abs: subgradiente 0 nos kinks (float64 e float32)":
    # Subgradiente escolhido nos kinks: 0 no limite do clamp (x <= lo ou
    # x >= hi) e 0 em abs(0), como no PyTorch; fora: clamp'=1 em (lo, hi),
    # abs'=sinal(x). Limitação: CPU, float32/float64; o gradcheck usa
    # float64 e pontos longe dos kinks (diferença central eps=1e-6).
    let a = tensor(@[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0],
                   requiresGrad = true)
    let w = tensor(@[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    zeroGrad([a])
    sum((clamp(a, -1.0, 1.0) + abs(a)) * w).backward()
    check a.grad == @[-1.0, -2.0, 0.0, 4.0, 10.0, 6.0, 7.0]
    let af = tensor(@[-1.0'f32, 0.0'f32, 1.0'f32], requiresGrad = true)
    zeroGrad([af])
    sum(clamp(af, -1.0, 1.0) + abs(af)).backward()
    check af.grad == @[-1.0'f32, 1.0'f32, 1.0'f32]

  test "gradcheck: clamp e abs fora dos pontos de borda":
    # Pontos a >= 0.2 de -1, 0 e 1: a diferença central não cruza kink.
    let a = tensor(@[-1.7, -0.8, -0.3, 0.2, 0.7, 1.4],
                   requiresGrad = true)
    let wc = tensor(@[1.5, 2.0, 0.7, 0.5, 3.0, 1.2])
    let wa = tensor(@[2.0, 1.5, 1.0, 1.5, 0.5, 2.5])
    gradcheck([a], proc (): Tensor[float64] =
      sum(clamp(a, -1.0, 1.0) * wc))
    gradcheck([a], proc (): Tensor[float64] =
      sum(abs(a) * wa))

suite "torchnim fase 1: reduções, softmax, cat":
  test "sum/mean/max/argmax por dim":
    let a = tensor(@[@[1.0, 2.0, 3.0], @[4.0, 5.0, 6.0]])
    check sum(a).item == 21.0
    check sum(a, dim = 0).data == @[5.0, 7.0, 9.0]
    check mean(a, dim = 1).data == @[2.0, 5.0]
    check sum(a, dim = 1, keepdim = true).shape == @[2, 1]
    check max(a, dim = 1).data == @[3.0, 6.0]
    check argmax(a, dim = 1) == @[2, 2]

  test "gradcheck: mean/max/softmax/cat/stack":
    var rng = initRand(5)
    let a = randn[float64](@[3, 4], rng, 1.0, true)
    let b = randn[float64](@[2, 4], rng, 1.0, true)
    gradcheck([a, b], proc (): Tensor[float64] =
      let c = cat([a, b], dim = 0)             # [5,4]
      let s = softmax(c, dim = 1)
      sum(mean(s, dim = 0) * max(c, dim = 0)) +
        sum(stack([sum(a, dim = 0), sum(b, dim = 0)])))

  test "cat backward: gradZero sobrescreve, segundo ramo acumula":
    for dim in [0, 1]:
      let a = tensor(@[@[1.0'f32, 2.0], @[3.0, 4.0]], true)
      let b = tensor(@[@[5.0'f32, 6.0], @[7.0, 8.0]], true)
      zeroGrad(@[a, b])
      sum(cat([a, b], dim = dim)).backward()
      check a.grad == @[1.0'f32, 1.0, 1.0, 1.0]
      check b.grad == @[1.0'f32, 1.0, 1.0, 1.0]
      # sem zeroGrad: acumula sobre o anterior
      sum(cat([a, b], dim = dim)).backward()
      check a.grad == @[2.0'f32, 2.0, 2.0, 2.0]
      check b.grad == @[2.0'f32, 2.0, 2.0, 2.0]

  test "sum/mean grande paralelo: gradZero sobrescreve, acumula":
    # >2M elementos: kernels de linha/flat paralelos + fill sem ler
    let a = tensor(newSeqWith(2048 * 1024, 0.5'f32), @[2048, 1024], true)
    zeroGrad(@[a])
    sum(a).backward()
    check a.grad[0] == 1.0'f32 and a.grad[^1] == 1.0'f32
    mean(a).backward()  # acumula 1/n sobre o 1
    check abs(a.grad[0] - (1.0'f32 + 1.0'f32 / 2097152.0'f32)) < 1e-9
    zeroGrad(@[a])
    sum(a, dim = 1).backward()  # bcast_last paralelo
    check a.grad[0] == 1.0'f32 and a.grad[^1] == 1.0'f32
    zeroGrad(@[a])
    sum(a, dim = 0).backward()  # bcast_first + sum_first paralelos
    check a.grad[0] == 1.0'f32 and a.grad[^1] == 1.0'f32

  test "cat multi grande: 3 tensores desiguais, dim 0 e 1":
    for dim in [0, 1]:
      let shp = if dim == 0: @[@[300, 7], @[200, 7], @[100, 7]]
                else: @[@[50, 300], @[50, 200], @[50, 100]]
      var ts: seq[Tensor[float32]]
      for si, s in shp:
        var d = newSeq[float32](s[0] * s[1])
        for i in 0 ..< d.len: d[i] = float32(si + 1)
        ts.add tensor(d, s, true)
      zeroGrad(ts)
      let c = cat(ts, dim = dim)
      check c.shape == (if dim == 0: @[600, 7] else: @[50, 600])
      # valor em cada faixa e grad 1 em tudo, depois acumula p/ 2
      sum(c).backward()
      for si, t in ts:
        for g in t.grad: check g == 1.0'f32
      let cd = c.data
      if dim == 0:
        check cd[0] == 1 and cd[300 * 7] == 2 and cd[500 * 7] == 3
      else:
        check cd[0] == 1 and cd[300] == 2 and cd[500] == 3
      sum(cat(ts, dim = dim)).backward()
      for t in ts:
        for g in t.grad: check g == 2.0'f32

  test "softmax soma 1 e é estável com valores grandes":
    let a = tensor(@[@[1000.0, 1001.0, 999.0]])
    let s = softmax(a, dim = 1)
    check abs(sum(s).item - 1.0) < 1e-12
    check s[0, 1] > s[0, 0] and s[0, 0] > s[0, 2]

suite "torchnim fase 1: matmul em lote e float32":
  test "matmul batched com broadcast de lote":
    var rng = initRand(9)
    let a = randn[float64](@[1, 2, 3], rng)     # lote 1 estica
    let b = randn[float64](@[4, 3, 2], rng)
    let c = matmul(a, b)
    check c.shape == @[4, 2, 2]
    # confere um lote contra o matmul 2D equivalente
    let expect = matmul(select(a, 0, 0), select(b, 0, 2))
    let got = select(c, 0, 2)
    for i in 0 ..< 4:
      check abs(got.getFlat(i) - expect.getFlat(i)) < 1e-12

  test "gradcheck: matmul batched":
    var rng = initRand(13)
    let a = randn[float64](@[2, 2, 3], rng, 0.7, true)
    let b = randn[float64](@[3, 2], rng, 0.7, true)  # sem lote: broadcast
    let w = randn[float64](@[2, 2, 2], rng)
    gradcheck([a, b], proc (): Tensor[float64] =
      sum(tanh(matmul(a, b)) * w))

  test "gradcheck: matmul 2D maior que o microkernel (packing)":
    # shapes que cruzam MR/NR e bordas: regressão do packing
    # transposto de B (dA = G @ B^T) no GEMM com painéis
    var rng = initRand(23)
    for (m, k, n) in [(7, 13, 11), (16, 16, 16), (3, 7, 2), (20, 5, 18)]:
      let a = randn[float64](@[m, k], rng, 0.5, true)
      let b = randn[float64](@[k, n], rng, 0.5, true)
      let w = randn[float64](@[m, n], rng)
      gradcheck([a, b], proc (): Tensor[float64] =
        sum(matmul(a, b) * w))

  test "float32 de ponta a ponta (forward, backward, Linear)":
    var rng = initRand(17)
    let x = tensor(@[@[1.0'f32, 2.0'f32], @[3.0'f32, 4.0'f32]])
    let layer = initLinear[float32](2, 3, rng)
    let y = layer.forward(x)
    check y.shape == @[2, 3]
    zeroGrad(layer.parameters)
    sum(y * y).backward()
    var anyGrad = false
    for g in layer.weight.grad:
      if g != 0: anyGrad = true
    check anyGrad
    # Linear aceita entrada N-d: [..., in] -> [..., out]
    let x3 = randn[float32](@[5, 7, 2], rng)
    check layer.forward(x3).shape == @[5, 7, 3]
