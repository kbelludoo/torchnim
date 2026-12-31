## Preparo ternário fundido (ternaryQuantizeT) e nó BitLinear/
## forwardBit CPU: o preparo novo tem que ser bit a bit o velho
## (quantize + transposta materializada; no forwardBit, detach +
## transposta + quantize + transposta), inclusive caudas que não
## fecham em 8/32 e linha/coluna zerada (escala 0).
import std/[math, random, unittest]
import ../src/torchnim

proc maxDiff[T](a, b: Tensor[T]): float64 =
  doAssert a.shape == b.shape
  let da = a.data
  let db = b.data
  for i in 0 ..< da.len:
    result = max(result, abs(float64(da[i]) - float64(db[i])))

suite "BitLinear CPU: preparo ternário fundido":
  test "ternaryQuantizeT bit a bit igual ao preparo velho":
    var rng = initRand(123)
    for (outF, inF) in [(512, 512), (37, 53), (8, 8), (7, 9),
                        (64, 65), (65, 64), (1, 16), (16, 1),
                        (33, 40), (128, 96)]:
      # BitLinear: mestre [out, in], escala por linha
      let w = randn[float32](@[outF, inF], rng, 1.0, false)
      for c in 0 ..< inF: w.setFlat(c, 0'f32)  # linha 0 zerada
      let novo = ternaryQuantizeT(w, false)
      let velho = contiguous(ternaryQuantize(w).t)
      check novo.shape == @[inF, outF]
      check novo.data == velho.data
      # forwardBit: mestre [in, out], escala por coluna
      let w2 = randn[float32](@[inF, outF], rng, 1.0, false)
      for i in 0 ..< inF: w2.setFlat(i * outF, 0'f32)  # coluna 0
      let novo2 = ternaryQuantizeT(w2, true)
      let velho2 = contiguous(ternaryQuantize(contiguous(w2.t)).t)
      check novo2.shape == @[inF, outF]
      check novo2.data == velho2.data
      # float64, mesmos formatos
      let w64 = randn[float64](@[outF, inF], rng, 1.0, false)
      check ternaryQuantizeT(w64, false).data ==
        contiguous(ternaryQuantize(w64).t).data
      let w264 = randn[float64](@[inF, outF], rng, 1.0, false)
      check ternaryQuantizeT(w264, true).data ==
        contiguous(ternaryQuantize(contiguous(w264.t)).t).data

  test "BitLinear fwd exato e gradientes STE conferem":
    var rng = initRand(7)
    let bl = initBitLinear[float32](53, 37, rng)
    let x = randn[float32](@[4, 53], rng, 1.0, true)
    let y = bl.forward(x)
    let yRef = matmul(x, contiguous(ternaryQuantize(bl.weight).t)) +
      bl.bias
    check y.data == yRef.data
    zeroGrad([x, bl.weight, bl.bias])
    sum(y * y).backward()
    # STE: dx = g @ wq, dW = g^T @ x, dbias = soma de g
    let g = y * tensor(@[2'f32], @[1])
    let wq = ternaryQuantize(bl.weight)
    check maxDiff(tensor(x.grad, x.shape), matmul(g, wq)) < 1e-4
    check maxDiff(tensor(bl.weight.grad, bl.weight.shape),
                  matmul(contiguous(g.t), x)) < 1e-4
    check maxDiff(tensor(bl.bias.grad, bl.bias.shape),
                  sum(g, dim = 0)) < 1e-4

  test "forwardBit fwd exato, gradientes e forma 3D":
    var rng = initRand(11)
    let lin = initLinear[float32](53, 37, rng)
    let x = randn[float32](@[2, 3, 53], rng, 1.0, true)
    let y = lin.forwardBit(x)
    check y.shape == @[2, 3, 37]
    let wqT = ternaryQuantizeT(lin.weight, true)
    let x2 = reshape(x, @[6, 53])
    let yRef = reshape(matmul(x2, wqT) + lin.bias, @[2, 3, 37])
    check y.data == yRef.data
    zeroGrad([x, lin.weight, lin.bias])
    sum(y * y).backward()
    let g = reshape(y, @[6, 37]) * tensor(@[2'f32], @[1])
    let wq = contiguous(wqT.t)
    check maxDiff(tensor(x.grad, @[6, 53]), matmul(g, wq)) < 1e-4
    # dW volta transposto pro mestre [in, out]
    let dwRef = contiguous(matmul(contiguous(g.t), x2).t)
    check maxDiff(tensor(lin.weight.grad, lin.weight.shape),
                  dwRef) < 1e-4
    check maxDiff(tensor(lin.bias.grad, lin.bias.shape),
                  sum(g, dim = 0)) < 1e-4
