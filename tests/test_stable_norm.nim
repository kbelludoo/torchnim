import std/[math, unittest]
import ../src/torchnim

proc checkStable[T: SomeFloat](k: T) =
  for cols in [2, 9]:
    let vals = newSeq[T](2 * cols)
    var logits = vals
    for j in cols ..< 2 * cols: logits[j] = k
    let a = tensor(logits, @[2,cols], requiresGrad = true)
    let r = logSoftmax(a)
    var weights = newSeq[T](2 * cols)
    weights[0] = T(1); weights[cols + 1] = T(1)
    sum(r * tensor(weights, @[2,cols])).backward()
    let expect = ln(T(cols))
    for row in 0..1:
      var total = T(0)
      for j in 0..<cols:
        let idx = row * cols+j
        check abs(r.data[idx] + expect) < T(1e-5)
        total += exp(r.data[idx])
        check abs(a.grad[idx] - (weights[idx]-T(1)/T(cols))) < T(1e-5)
      check abs(total - T(1)) < T(1e-5)
    let l = tensor(logits[cols..<2*cols], @[1,cols], requiresGrad = true)
    let ce = crossEntropyLoss(l, @[0])
    check abs(ce.item-expect) < T(1e-5)
    ce.backward()
    for j in 0..<cols: check abs(l.grad[j] - (T(1)/T(cols) - (if j==0: T(1) else: T(0)))) < T(1e-5)
    let x = tensor(@[T(1)], @[1,1], requiresGrad = true)
    var wv = newSeq[T](cols)
    for j in 0..<cols: wv[j] = k
    let w = tensor(wv, @[cols,1], requiresGrad = true)
    let fused = linearCrossEntropyLoss(x,w,@[0])
    check abs(fused.item-expect) < T(1e-5)
    fused.backward()
    for j in 0..<cols: check abs(w.grad[j] - (T(1)/T(cols) - (if j==0: T(1) else: T(0)))) < T(1e-5)

suite "normalizacao estavel em logits grandes e finitos":
  test "float32": checkStable(16777216'f32)
  test "float64": checkStable(9007199254740992'f64)
