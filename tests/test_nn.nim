import std/[math, os, random, unittest]
import ../src/torchnim

proc gradcheck[T](params: openArray[Tensor[T]],
                  lossFn: proc (): Tensor[T], tol = 1e-6) =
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

suite "torchnim fase 2: nn":
  test "Conv2d shape com stride/padding e gradcheck":
    var rng = initRand(21)
    let conv = initConv2d[float64](2, 3, 3, rng, stride = 2, padding = 1)
    let x = randn[float64](@[2, 2, 7, 7], rng, 0.5, true)
    check conv.forward(x).shape == @[2, 3, 4, 4]
    let w = randn[float64](@[2, 3, 4, 4], rng)
    gradcheck([x, conv.weight, conv.bias], proc (): Tensor[float64] =
      sum(tanh(conv.forward(x)) * w))

  test "Conv2d direta f32 k3/s1 == im2col (valores e grads)":
    var rng = initRand(61)
    for pad in [0, 1]:
      let conv = initConv2d[float32](3, 5, 3, rng, stride = 1,
                                     padding = pad)
      let x = randn[float32](@[2, 3, 9, 11], rng, 0.5, true)
      let w = randn[float32](@[2, 5, 9 + 2 * pad - 2,
                                11 + 2 * pad - 2], rng)
      zeroGrad([x, conv.weight, conv.bias])
      let yNew = conv.forward(x)
      sum(tanh(yNew) * w).backward()
      let gxNew = x.grad
      let gwNew = conv.weight.grad
      let gbNew = conv.bias.grad
      putEnv("TORCHNIM_CONV_OLD", "1")
      zeroGrad([x, conv.weight, conv.bias])
      let yOld = conv.forward(x)
      sum(tanh(yOld) * w).backward()
      delEnv("TORCHNIM_CONV_OLD")
      for i in 0 ..< yNew.numel:
        check abs(yNew.getFlat(i) - yOld.getFlat(i)) < 1e-4
      for i in 0 ..< x.numel:
        check abs(x.grad[i] - gxNew[i]) < 1e-3
      for i in 0 ..< conv.weight.numel:
        check abs(conv.weight.grad[i] - gwNew[i]) < 1e-3
      for i in 0 ..< conv.bias.numel:
        check abs(conv.bias.grad[i] - gbNew[i]) < 1e-3

  test "MaxPool/AvgPool shape e gradcheck":
    var rng = initRand(23)
    let x = randn[float64](@[2, 3, 6, 6], rng, 1.0, true)
    check maxPool2d(x, 2).shape == @[2, 3, 3, 3]
    check avgPool2d(x, 3, stride = 1).shape == @[2, 3, 4, 4]
    gradcheck([x], proc (): Tensor[float64] =
      sum(maxPool2d(x, 2)) + sum(avgPool2d(x, 2) * avgPool2d(x, 2)))

  test "Embedding: índice repetido acumula gradiente":
    var rng = initRand(29)
    let emb = initEmbedding[float64](10, 4, rng)
    let embOut = emb.forward(@[3, 1, 3])
    check embOut.shape == @[3, 4]
    check emb.forward(@[@[1, 2], @[3, 4]]).shape == @[2, 2, 4]
    gradcheck([emb.weight], proc (): Tensor[float64] =
      sum(tanh(emb.forward(@[3, 1, 3, 3]))))

  test "LayerNorm normaliza e gradcheck":
    var rng = initRand(31)
    let ln = initLayerNorm[float64](5)
    let x = randn[float64](@[4, 5], rng, 2.0, true)
    let y = ln.forward(x)
    # gamma=1, beta=0 no início: cada linha tem média ~0 e var ~1
    for r in 0 ..< 4:
      var mu = 0.0
      for c in 0 ..< 5: mu += y[r, c]
      mu /= 5
      check abs(mu) < 1e-9
    gradcheck([x, ln.weight, ln.bias], proc (): Tensor[float64] =
      sum(tanh(ln.forward(x)) * x))

  test "grad zerado: dois ramos acumulam, touchGrad protege manual":
    # backward escreve sem acumular quando o grad está zerado
    # conhecido; o segundo ramo no mesmo pai tem que somar.
    var rng = initRand(53)
    let x = randn[float64](@[6, 8], rng, 1.0, true)
    let ln = initLayerNorm[float64](8)
    zeroGrad(@[x] & ln.parameters)
    let loss = sum(tanh(ln.forward(x)) * x) + sum(x * x)
    loss.backward()
    let gx = x.grad
    gradcheck([x, ln.weight, ln.bias], proc (): Tensor[float64] =
      sum(tanh(ln.forward(x)) * x) + sum(x * x))
    for i in 0 ..< x.numel:
      check abs(x.grad[i] - gx[i]) < 1e-9
    # escrita manual depois de zeroGrad + touchGrad: acumula
    zeroGrad([x])
    x.grad[0] = 0.25
    touchGrad(x)
    sum(x * x).backward()
    check abs(x.grad[0] - (2 * float64(x.getFlat(0)) + 0.25)) < 1e-9

  test "LayerNorm f32 com deslocamento grande (uma passada)":
    # x ~ 1000 + ruído: E[x^2]-mu^2 sem deslocamento cancelaria;
    # a passada deslocada (x - x0) tem que manter a variância.
    var rng = initRand(59)
    let ln = initLayerNorm[float32](64)
    var data = newSeq[float32](8 * 64)
    for i in 0 ..< data.len:
      data[i] = 1000.0'f32 + float32(rng.rand(2.0) - 1.0)
    let x = tensor(data, @[8, 64], true)
    let y = ln.forward(x)
    for r in 0 ..< 8:
      var mu, varr = 0.0
      for c in 0 ..< 64: mu += float64(y[r, c])
      mu /= 64
      for c in 0 ..< 64:
        let d = float64(y[r, c]) - mu
        varr += d * d
      varr /= 64
      check abs(mu) < 1e-3
      check abs(varr - 1.0) < 1e-2

  test "Dropout: avaliação é identidade, treino escala e zera":
    var rng = initRand(37)
    let x = ones[float64](@[100, 100])
    check dropout(x, 0.5, rng, training = false).data == x.data
    let y = dropout(x, 0.5, rng, training = true)
    var zeros = 0
    var sumY = 0.0
    for v in y.data:
      if v == 0: inc zeros
      else: check v == 2.0  # 1/(1-0.5)
      sumY += v
    check zeros > 4000 and zeros < 6000
    check abs(sumY / 10000.0 - 1.0) < 0.05  # média preservada

  test "CrossEntropy: valor conhecido e gradcheck":
    let logits = tensor(@[@[2.0, 1.0, 0.1], @[0.5, 2.5, 0.3]],
                        requiresGrad = true)
    let loss = crossEntropyLoss(logits, @[0, 1])
    # -mean(log softmax) calculado à mão
    let expected = -0.5 * (ln(exp(2.0) / (exp(2.0) + exp(1.0) + exp(0.1))) +
                           ln(exp(2.5) / (exp(0.5) + exp(2.5) + exp(0.3))))
    check abs(loss.item - expected) < 1e-12
    gradcheck([logits], proc (): Tensor[float64] =
      crossEntropyLoss(logits, @[0, 1]))

  test "linear+CrossEntropy fundido = composição (loss e grads)":
    # equivalência numérica contra matmul(x, contiguous(w.t)) + CE,
    # em forma ímpar (bordas do GEMM) f64 e f32, com grad prévio
    # no peso (acumulação, caso da cabeça amarrada ao embedding)
    for (n, c, v) in [(37, 13, 29), (64, 32, 48)]:
      var rng = initRand(43)
      let x = randn[float64](@[n, c], rng, 1.0, true)
      let w = randn[float64](@[v, c], rng, 0.5, true)
      var targets = newSeq[int](n)
      for i in 0 ..< n: targets[i] = (i * 7) mod v
      zeroGrad([x, w])
      let lossRef = crossEntropyLoss(matmul(x, contiguous(w.t)),
                                     targets)
      lossRef.backward()
      let gxRef = x.grad
      let gwRef = w.grad
      zeroGrad([x, w])
      w.grad[0] = 0.25  # contribuição de outro ramo (embedding)
      touchGrad(w)      # escrita manual: backward acumula, não sobrescreve
      let lossF = linearCrossEntropyLoss(x, w, targets)
      lossF.backward()
      check abs(lossF.item - lossRef.item) < 1e-9
      for i in 0 ..< x.numel:
        check abs(x.grad[i] - gxRef[i]) < 1e-9
      check abs(w.grad[0] - (gwRef[0] + 0.25)) < 1e-9
      for i in 1 ..< w.numel:
        check abs(w.grad[i] - gwRef[i]) < 1e-9
      gradcheck([x, w], proc (): Tensor[float64] =
        linearCrossEntropyLoss(x, w, targets))
    var rng32 = initRand(47)
    let x32 = randn[float32](@[128, 64], rng32, 1.0, true)
    let w32 = randn[float32](@[96, 64], rng32, 0.2, true)
    var t32 = newSeq[int](128)
    for i in 0 ..< 128: t32[i] = (i * 5) mod 96
    zeroGrad([x32, w32])
    let ref32 = crossEntropyLoss(matmul(x32, contiguous(w32.t)), t32)
    ref32.backward()
    let gx32 = x32.grad
    zeroGrad([x32, w32])
    let f32 = linearCrossEntropyLoss(x32, w32, t32)
    f32.backward()
    check abs(float64(f32.item) - float64(ref32.item)) < 1e-5
    for i in 0 ..< x32.numel:
      check abs(float64(x32.grad[i]) - float64(gx32[i])) < 1e-5
    # x não-contíguo (view transposta) cai na composição via
    # contiguous e mantém o autograd
    var rngT = initRand(53)
    let xt = randn[float64](@[13, 37], rngT, 1.0, true)
    let wt = randn[float64](@[29, 13], rngT, 0.5, true)
    var tt = newSeq[int](37)
    for i in 0 ..< 37: tt[i] = i mod 29
    gradcheck([xt, wt], proc (): Tensor[float64] =
      linearCrossEntropyLoss(xt.t, wt, tt))

  test "indexSelect gradcheck (dim do meio)":
    var rng = initRand(41)
    let x = randn[float64](@[3, 5, 2], rng, 1.0, true)
    gradcheck([x], proc (): Tensor[float64] =
      sum(tanh(indexSelect(x, 1, @[4, 0, 4]))))

suite "torchnim fase 2: otimizadores":
  test "Adam minimiza quadrática; AdamW encolhe peso sem gradiente":
    let p = tensor(@[3.0, -4.0], requiresGrad = true)
    var opt = initAdam([p], lr = 0.1)
    for step in 1 .. 200:
      opt.zeroGrad()
      sum(p * p).backward()
      opt.step()
    check abs(p.getFlat(0)) < 0.05 and abs(p.getFlat(1)) < 0.05
    let q = tensor(@[1.0], requiresGrad = true)
    var optW = initAdamW([q], lr = 0.1, weightDecay = 0.1)
    optW.zeroGrad()
    sum(q * 0.0).backward()   # gradiente zero: só o decay age
    optW.step()
    check abs(q.getFlat(0) - 0.99) < 1e-12

  test "SGD com momentum desce mais rápido que sem":
    proc run(momentum: float64): float64 =
      let p = tensor(@[5.0], requiresGrad = true)
      var opt = initSGD([p], lr = 0.01, momentum = momentum)
      for step in 1 .. 50:
        opt.zeroGrad()
        sum(p * p).backward()
        opt.step()
      abs(p.getFlat(0))
    check run(0.9) < run(0.0)

suite "torchnim fase 2: DataLoader e pesos":
  test "DataLoader: batches, último parcial, shuffle determinístico":
    let x = tensor(@[0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9], @[10, 1])
    let y = @[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    var loader = initDataLoader(x, y, batchSize = 4, shuffle = false)
    check loader.len == 3
    var sizes: seq[int]
    var seen: seq[int]
    for batch in loader.batches:
      sizes.add batch.y.len
      seen.add batch.y
      check batch.x.shape == @[batch.y.len, 1]
    check sizes == @[4, 4, 2]
    check seen == y
    var l1 = initDataLoader(x, y, batchSize = 10, shuffle = true, seed = 7)
    var l2 = initDataLoader(x, y, batchSize = 10, shuffle = true, seed = 7)
    for batch in l1.batches: seen = batch.y
    var seen2: seq[int]
    for batch in l2.batches: seen2 = batch.y
    check seen == seen2          # mesma seed, mesma ordem
    check seen != y              # e embaralhou de verdade

  test "save/load state dict roundtrip (float32 e float64)":
    var rng = initRand(43)
    let layer = initLinear[float32](4, 3, rng)
    let path = getTempDir() / "torchnim-test-weights.bin"
    saveStateDict(path, [("fc.weight", layer.weight),
                         ("fc.bias", layer.bias)])
    let fresh = initLinear[float32](4, 3, rng)
    loadStateDict(path, [("fc.weight", fresh.weight),
                         ("fc.bias", fresh.bias)])
    check fresh.weight.data == layer.weight.data
    check fresh.bias.data == layer.bias.data
    let loaded = loadStateDictFile[float32](path)
    check loaded.len == 2 and loaded[0][0] == "fc.weight"
    removeFile(path)

  test "RMSNorm normaliza e gradcheck (kernel fundido)":
    var rng = initRand(47)
    let rn = initRMSNorm[float64](7)
    let x = randn[float64](@[4, 7], rng, 2.0, true)
    let y = rn.forward(x)
    # gamma=1: mean(y^2) ~ 1 por linha (eps desprezível)
    for r in 0 ..< 4:
      var ms = 0.0
      for c in 0 ..< 7: ms += y[r, c] * y[r, c]
      check abs(ms / 7 - 1.0) < 1e-5
    gradcheck([x, rn.weight], proc (): Tensor[float64] =
      sum(tanh(rn.forward(x)) * x))
    # float32 e forma 3D também passam pelo kernel
    let x32 = randn[float32](@[2, 3, 7], rng, 1.0, false)
    var rn32 = initRMSNorm[float32](7)
    rn32.weight.requiresGrad = false
    let y32 = rn32.forward(x32)
    check y32.shape == @[2, 3, 7]
    check y32.grad.len == 0

  test "node customizado: grad openArray e takeData sem cópia":
    # backwardFn recebe vista do grad (openArray); takeData rouba
    # o buffer do intermediário em vez de copiar a saída
    let x = tensor(@[1.0'f64, 2.0, 3.0], @[3], true)
    let tmp = x * x
    let y = node(@[3], takeData(tmp), [x],
      proc (grad: openArray[float64]) =
        check grad.len == 3
        for i in 0 ..< 3: x.grad[i] += grad[i] * 2 * x.getFlat(i))
    check tmp.numel == 3  # shape fica, buffer foi roubado
    sum(y).backward()
    check x.grad == @[2.0'f64, 4.0, 6.0]
    # BitLinear/forwardBit: backward direto no ponteiro do grad
    var rng = initRand(99)
    let bl = initBitLinear[float64](5, 4, rng)
    let xb = randn[float64](@[3, 5], rng, 1.0, true)
    gradcheck([xb, bl.bias], proc (): Tensor[float64] =
      sum(tanh(bl.forward(xb))), tol = 1e-5)
    let lin = initLinear[float64](5, 4, rng)
    gradcheck([xb, lin.bias], proc (): Tensor[float64] =
      sum(tanh(forwardBit(lin, xb))), tol = 1e-5)
