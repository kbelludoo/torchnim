import std/[math, random, unittest]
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

suite "torchnim fase 3: transformer":
  test "gelu: valores conhecidos":
    let y = gelu(tensor(@[-1.0, 0.0, 1.0, 2.0]))
    check abs(y.getFlat(1)) < 1e-12
    check abs(y.getFlat(2) - 0.8413) < 1e-3
    check abs(y.getFlat(0) + 0.1587) < 1e-3

  test "atenção é causal: futuro não muda o passado":
    var rng = initRand(53)
    let model = initGPT[float64](11, 8, 2, 2, 16, rng)
    let a = model.forward(@[@[1, 2, 3, 4, 5, 6]], rng)
    let b = model.forward(@[@[1, 2, 3, 9, 9, 9]], rng)
    # logits das 3 primeiras posições têm que ser idênticos
    for pos in 0 ..< 3:
      for v in 0 ..< 11:
        check abs(a.getFlat(pos * 11 + v) - b.getFlat(pos * 11 + v)) < 1e-12
    # e os da última posição, diferentes
    var differs = false
    for v in 0 ..< 11:
      if abs(a.getFlat(5 * 11 + v) - b.getFlat(5 * 11 + v)) > 1e-9:
        differs = true
    check differs

  test "gradcheck do GPT minúsculo (embedding, atenção, lnF)":
    var rng = initRand(59)
    let model = initGPT[float64](11, 8, 2, 2, 16, rng)
    let idx = @[@[1, 2, 3, 4], @[5, 6, 7, 8]]
    let targets = @[@[2, 3, 4, 5], @[6, 7, 8, 9]]
    gradcheck([model.tokEmb.weight,
               model.blocks[0].attn.cAttn.weight,
               model.lnF.weight],
              proc (): Tensor[float64] =
                model.loss(idx, targets, rng, training = false))

  test "generate: tamanho, vocabulário e determinismo com seed":
    var rng = initRand(61)
    let model = initGPT[float32](20, 16, 2, 2, 32, rng)
    var rng1 = initRand(7)
    var rng2 = initRand(7)
    let out1 = model.generate(@[1, 2, 3], 25, rng1, temperature = 0.8,
                              topK = 5)
    let out2 = model.generate(@[1, 2, 3], 25, rng2, temperature = 0.8,
                              topK = 5)
    check out1.len == 28
    check out1 == out2
    for tok in out1:
      check tok >= 0 and tok < 20
    # contexto maior que o blockSize é cortado, não quebra
    var rng3 = initRand(7)
    check model.generate(out1, 5, rng3, temperature = 0.0).len == 33

  test "GPT aprende um padrão repetido (overfit de brinquedo)":
    var rng = initRand(67)
    # corpus: "abcabcabc..." como ids 0,1,2
    var corpus: seq[int]
    for i in 0 ..< 3000:
      corpus.add i mod 3
    let model = initGPT[float32](3, 16, 2, 2, 32, rng)
    var opt = initAdam(model.parameters, lr = 3e-3)
    proc batch(): (seq[seq[int]], seq[seq[int]]) =
      var idx, targets: seq[seq[int]]
      for _ in 0 ..< 16:
        let start = rng.rand(corpus.len - 17)
        idx.add corpus[start ..< start + 16]
        targets.add corpus[start + 1 ..< start + 17]
      (idx, targets)
    var firstLoss, lastLoss = 0.0
    for step in 1 .. 150:
      let (idx, targets) = batch()
      opt.zeroGrad()
      let loss = model.loss(idx, targets, rng)
      loss.backward()
      opt.step()
      if step == 1: firstLoss = float64(loss.item)
      lastLoss = float64(loss.item)
    check lastLoss < firstLoss * 0.2
    check lastLoss < 0.1

  test "GPT BitLinear 1,58-bit aprende padrão (loss <= 2x float)":
    proc train(bit: bool): float64 =
      var rng = initRand(67)
      var corpus: seq[int]
      for i in 0 ..< 3000: corpus.add i mod 3
      let model = initGPT[float32](3, 16, 2, 2, 32, rng,
                                   bitLinear = bit)
      var opt = initAdam(model.parameters, lr = 3e-3)
      for step in 1 .. 150:
        var idx, targets: seq[seq[int]]
        for _ in 0 ..< 16:
          let start = rng.rand(corpus.len - 17)
          idx.add corpus[start ..< start + 16]
          targets.add corpus[start + 1 ..< start + 17]
        opt.zeroGrad()
        let loss = model.loss(idx, targets, rng)
        loss.backward()
        opt.step()
        result = float64(loss.item)
    let lossFloat = train(false)
    let lossBit = train(true)
    echo "  GPT loss float=", lossFloat, " bitlinear=", lossBit
    check lossBit < 0.5
    check lossBit <= max(2.0 * lossFloat, 0.1)
