## torchnim — núcleo tipo PyTorch em Nim puro.
##
## Fase 1: Tensor N-d genérico (float32/float64) com shape/strides/offset,
## views que compartilham storage (transpose, permute, reshape, slice,
## select, squeeze/unsqueeze, expand), broadcasting geral nas ops
## elementwise, reduções, softmax, cat, matmul 2D e em lote (batch com
## broadcasting), autograd reverse-mode, Linear e SGD.
## Sem Python, sem libtorch, sem dependência nenhuma além da stdlib.
##
## A API imita o PyTorch onde isso ajuda quem vem de lá:
##   let loss = mseLoss(model.forward(x), y)
##   zeroGrad(params); loss.backward(); sgdStep(params, lr)
##
## Limitações conhecidas desta fase: só CPU, só float32/float64, sem ops
## in-place com autograd (mutar um tensor que já entrou no grafo não é
## rastreado), grad de cada nó é sempre contíguo na ordem lógica dele.

import std/[math, random, sets, strformat, strutils]

type
  Storage[T] = ref object
    data: seq[T]

  Tensor*[T: float32 | float64] = ref object
    id: int
    shape*: seq[int]
    strides*: seq[int]
    offset*: int
    storage: Storage[T]
    grad*: seq[T]          ## sempre contíguo, na ordem lógica do tensor
    requiresGrad*: bool
    parents: seq[Tensor[T]]
    backwardFn: proc () {.closure.}

  Linear*[T: float32 | float64] = object
    weight*: Tensor[T]     ## [inFeatures, outFeatures]
    bias*: Tensor[T]       ## [outFeatures]

var nextId = 0

# ------------------------------------------------------------ shape utils

proc numel*(shape: openArray[int]): int =
  result = 1
  for d in shape: result *= d

proc contiguousStrides(shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  var acc = 1
  for i in countdown(shape.high, 0):
    result[i] = acc
    acc *= shape[i]

proc unravel(flat: int, shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  var rest = flat
  for i in countdown(shape.high, 0):
    result[i] = rest mod shape[i]
    rest = rest div shape[i]

proc ravel(idx: openArray[int], shape: openArray[int]): int =
  for i in 0 ..< shape.len:
    result = result * shape[i] + idx[i]

proc normalizeDim(dim, ndim: int): int =
  result = if dim < 0: dim + ndim else: dim
  doAssert result >= 0 and result < ndim, &"dim {dim} fora de {ndim} dims"

proc broadcastShape*(a, b: openArray[int]): seq[int] =
  ## Regras do NumPy/PyTorch: alinha pela direita, dim 1 estica,
  ## dim ausente conta como 1.
  let n = max(a.len, b.len)
  result = newSeq[int](n)
  for i in 0 ..< n:
    let da = if i < n - a.len: 1 else: a[i - (n - a.len)]
    let db = if i < n - b.len: 1 else: b[i - (n - b.len)]
    doAssert da == db or da == 1 or db == 1,
      &"shapes {a} e {b} não fazem broadcast"
    result[i] = max(da, db)

proc broadcastFlat(flat: int, outShape, inShape: openArray[int]): int =
  ## Posição lógica plana no tensor de entrada que alimenta a posição
  ## `flat` da saída broadcast.
  if inShape.len == 0: return 0
  let outIdx = unravel(flat, outShape)
  let shift = outShape.len - inShape.len
  var inIdx = newSeq[int](inShape.len)
  for i in 0 ..< inShape.len:
    inIdx[i] = if inShape[i] == 1: 0 else: outIdx[shift + i]
  ravel(inIdx, inShape)

# --------------------------------------------------------------- criação

proc newTensor[T](shape: seq[int], storage: Storage[T], strides: seq[int],
                  offset: int, requiresGrad: bool): Tensor[T] =
  inc nextId
  Tensor[T](id: nextId, shape: shape, strides: strides, offset: offset,
            storage: storage, grad: newSeq[T](numel(shape)),
            requiresGrad: requiresGrad)

proc fromData[T](shape: seq[int], data: seq[T],
                 requiresGrad = false): Tensor[T] =
  doAssert data.len == numel(shape)
  newTensor(shape, Storage[T](data: data), contiguousStrides(shape), 0,
            requiresGrad)

proc tensor*[T](data: openArray[T], shape: openArray[int],
                requiresGrad = false): Tensor[T] =
  fromData(@shape, @data, requiresGrad)

proc tensor*[T](data: seq[T], requiresGrad = false): Tensor[T] =
  ## Vetor 1D.
  fromData(@[data.len], data, requiresGrad)

proc tensor*[T](data: seq[seq[T]], requiresGrad = false): Tensor[T] =
  ## Matriz 2D a partir de linhas, como `torch.tensor([[..], [..]])`.
  doAssert data.len > 0 and data[0].len > 0
  let cols = data[0].len
  var flat = newSeqOfCap[T](data.len * cols)
  for row in data:
    doAssert row.len == cols, "linhas com tamanhos diferentes"
    flat.add row
  fromData(@[data.len, cols], flat, requiresGrad)

proc scalar*[T](x: T, requiresGrad = false): Tensor[T] =
  fromData(newSeq[int](), @[x], requiresGrad)

proc zeros*[T](shape: openArray[int], requiresGrad = false): Tensor[T] =
  fromData(@shape, newSeq[T](numel(shape)), requiresGrad)

proc zeros*(rows, cols: int, requiresGrad = false): Tensor[float64] =
  zeros[float64](@[rows, cols], requiresGrad)

proc ones*[T](shape: openArray[int], requiresGrad = false): Tensor[T] =
  var data = newSeq[T](numel(shape))
  for i in 0 ..< data.len: data[i] = T(1)
  fromData(@shape, data, requiresGrad)

proc randn*[T](shape: openArray[int], rng: var Rand, scale = 1.0,
               requiresGrad = false): Tensor[T] =
  var data = newSeq[T](numel(shape))
  for i in 0 ..< data.len:
    data[i] = T(rng.gauss(mu = 0.0, sigma = scale))
  fromData(@shape, data, requiresGrad)

proc randn*(rows, cols: int, rng: var Rand, scale = 1.0,
            requiresGrad = false): Tensor[float64] =
  randn[float64](@[rows, cols], rng, scale, requiresGrad)

# --------------------------------------------------------------- acesso

proc ndim*[T](t: Tensor[T]): int = t.shape.len
proc numel*[T](t: Tensor[T]): int = numel(t.shape)
proc rows*[T](t: Tensor[T]): int =
  doAssert t.ndim == 2; t.shape[0]
proc cols*[T](t: Tensor[T]): int =
  doAssert t.ndim == 2; t.shape[1]

proc isContiguous*[T](t: Tensor[T]): bool =
  var expected = 1
  for i in countdown(t.shape.high, 0):
    if t.shape[i] != 1 and t.strides[i] != expected:
      return false
    expected *= t.shape[i]
  true

proc storageIndex[T](t: Tensor[T], idx: openArray[int]): int =
  result = t.offset
  for i in 0 ..< idx.len:
    result += idx[i] * t.strides[i]

proc `[]`*[T](t: Tensor[T], idx: varargs[int]): T =
  doAssert idx.len == t.ndim
  t.storage.data[t.storageIndex(idx)]

proc getFlat*[T](t: Tensor[T], flat: int): T =
  ## Elemento pela posição lógica plana (ordem row-major do shape).
  if t.isContiguous:
    t.storage.data[t.offset + flat]
  else:
    t.storage.data[t.storageIndex(unravel(flat, t.shape))]

proc setFlat*[T](t: Tensor[T], flat: int, v: T) =
  if t.isContiguous:
    t.storage.data[t.offset + flat] = v
  else:
    t.storage.data[t.storageIndex(unravel(flat, t.shape))] = v

proc data*[T](t: Tensor[T]): seq[T] =
  ## Cópia dos elementos na ordem lógica.
  result = newSeq[T](t.numel)
  for i in 0 ..< result.len:
    result[i] = t.getFlat(i)

proc item*[T](t: Tensor[T]): T =
  doAssert t.numel == 1
  t.getFlat(0)

proc `$`*[T](t: Tensor[T]): string =
  proc fmt(dim: int, prefix: seq[int]): string =
    if dim == t.ndim:
      return &"{t[prefix]:.4f}"
    var parts: seq[string]
    for i in 0 ..< t.shape[dim]:
      parts.add fmt(dim + 1, prefix & @[i])
    "[" & parts.join(", ") & "]"
  "tensor(" & fmt(0, @[]) & ")"

# ---------------------------------------------------------------- autograd

proc backward*[T](loss: Tensor[T]) =
  ## Reverse-mode: ordena o grafo topologicamente e propaga a partir
  ## de dLoss/dLoss = 1. Como no PyTorch, grad acumula até zeroGrad.
  var topo: seq[Tensor[T]]
  var seen = initHashSet[int]()
  proc visit(t: Tensor[T]) =
    if t.id in seen: return
    seen.incl t.id
    for p in t.parents: visit(p)
    topo.add t
  visit(loss)
  for i in 0 ..< loss.grad.len:
    loss.grad[i] += T(1)
  for i in countdown(topo.high, 0):
    if topo[i].backwardFn != nil:
      topo[i].backwardFn()

proc zeroGrad*[T](params: openArray[Tensor[T]]) =
  for p in params:
    for i in 0 ..< p.grad.len:
      p.grad[i] = T(0)

proc sgdStep*[T](params: openArray[Tensor[T]], lr: float64) =
  for p in params:
    for i in 0 ..< p.numel:
      p.setFlat(i, p.getFlat(i) - T(lr) * p.grad[i])

# ------------------------------------------------------------------ views
# Uma view compartilha o storage do pai. O backward dela usa um mapa
# explícito posição-da-view -> posição-lógica-do-pai, o que cobre
# transpose/permute/slice/reshape/expand com a mesma mecânica.

proc view[T](parent: Tensor[T], shape, strides: seq[int], offset: int,
             indexMap: seq[int]): Tensor[T] =
  result = newTensor(shape, parent.storage, strides, offset,
                     parent.requiresGrad)
  result.parents = @[parent]
  let outT = result
  result.backwardFn = proc () =
    for i in 0 ..< outT.grad.len:
      parent.grad[indexMap[i]] += outT.grad[i]

proc identityMap(n: int): seq[int] =
  result = newSeq[int](n)
  for i in 0 ..< n: result[i] = i

proc permute*[T](t: Tensor[T], dims: openArray[int]): Tensor[T] =
  doAssert dims.len == t.ndim
  var shape = newSeq[int](t.ndim)
  var strides = newSeq[int](t.ndim)
  var seen = initHashSet[int]()
  for i, d in dims:
    let nd = normalizeDim(d, t.ndim)
    doAssert nd notin seen, "dim repetida no permute"
    seen.incl nd
    shape[i] = t.shape[nd]
    strides[i] = t.strides[nd]
  var indexMap = newSeq[int](numel(shape))
  for flat in 0 ..< indexMap.len:
    let outIdx = unravel(flat, shape)
    var inIdx = newSeq[int](t.ndim)
    for i, d in dims:
      inIdx[normalizeDim(d, t.ndim)] = outIdx[i]
    indexMap[flat] = ravel(inIdx, t.shape)
  view(t, shape, strides, t.offset, indexMap)

proc transpose*[T](t: Tensor[T], dim0, dim1: int): Tensor[T] =
  var dims = identityMap(t.ndim)
  let a = normalizeDim(dim0, t.ndim)
  let b = normalizeDim(dim1, t.ndim)
  swap(dims[a], dims[b])
  permute(t, dims)

proc t*[T](t: Tensor[T]): Tensor[T] =
  ## Transposta 2D, como `tensor.t()` do PyTorch.
  doAssert t.ndim == 2
  transpose(t, 0, 1)

proc contiguous*[T](t: Tensor[T]): Tensor[T] =
  if t.isContiguous:
    return t
  result = fromData(t.shape, t.data, t.requiresGrad)
  result.parents = @[t]
  let outT = result
  result.backwardFn = proc () =
    for i in 0 ..< outT.grad.len:
      t.grad[i] += outT.grad[i]

proc reshape*[T](t: Tensor[T], shape: openArray[int]): Tensor[T] =
  ## Aceita um `-1` inferido, como no PyTorch. View se o tensor for
  ## contíguo; senão copia via `contiguous` primeiro (o grafo acompanha).
  var newShape = @shape
  var inferAt = -1
  var known = 1
  for i, d in newShape:
    if d == -1:
      doAssert inferAt == -1, "só um -1 no reshape"
      inferAt = i
    else:
      doAssert d > 0
      known *= d
  if inferAt >= 0:
    doAssert t.numel mod known == 0
    newShape[inferAt] = t.numel div known
  doAssert numel(newShape) == t.numel,
    &"reshape de {t.shape} para {newShape} muda o numel"
  let base = if t.isContiguous: t else: contiguous(t)
  view(base, newShape, contiguousStrides(newShape), base.offset,
       identityMap(t.numel))

proc squeeze*[T](t: Tensor[T], dim = -999): Tensor[T] =
  var newShape: seq[int]
  if dim == -999:
    for d in t.shape:
      if d != 1: newShape.add d
  else:
    let nd = normalizeDim(dim, t.ndim)
    doAssert t.shape[nd] == 1
    for i, d in t.shape:
      if i != nd: newShape.add d
  reshape(t, newShape)

proc unsqueeze*[T](t: Tensor[T], dim: int): Tensor[T] =
  let nd = if dim < 0: dim + t.ndim + 1 else: dim
  doAssert nd >= 0 and nd <= t.ndim
  var newShape = t.shape
  newShape.insert(1, nd)
  reshape(t, newShape)

proc slice*[T](t: Tensor[T], dim, start, stop: int, step = 1): Tensor[T] =
  ## Fatia `[start, stop)` numa dim, com passo. View de verdade.
  let nd = normalizeDim(dim, t.ndim)
  doAssert step > 0 and start >= 0 and stop >= start and stop <= t.shape[nd]
  var shape = t.shape
  shape[nd] = (stop - start + step - 1) div step
  var strides = t.strides
  strides[nd] *= step
  var indexMap = newSeq[int](numel(shape))
  for flat in 0 ..< indexMap.len:
    var inIdx = unravel(flat, shape)
    inIdx[nd] = start + inIdx[nd] * step
    indexMap[flat] = ravel(inIdx, t.shape)
  view(t, shape, strides, t.offset + start * t.strides[nd], indexMap)

proc select*[T](t: Tensor[T], dim, index: int): Tensor[T] =
  ## Pega um índice numa dim e remove a dim, como `t.select(dim, i)`.
  let nd = normalizeDim(dim, t.ndim)
  doAssert index >= 0 and index < t.shape[nd]
  var shape: seq[int]
  var strides: seq[int]
  for i in 0 ..< t.ndim:
    if i != nd:
      shape.add t.shape[i]
      strides.add t.strides[i]
  var indexMap = newSeq[int](numel(shape))
  for flat in 0 ..< indexMap.len:
    let outIdx = unravel(flat, shape)
    var inIdx = newSeq[int](t.ndim)
    var j = 0
    for i in 0 ..< t.ndim:
      if i == nd:
        inIdx[i] = index
      else:
        inIdx[i] = outIdx[j]; inc j
    indexMap[flat] = ravel(inIdx, t.shape)
  view(t, shape, strides, t.offset + index * t.strides[nd], indexMap)

proc expand*[T](t: Tensor[T], shape: openArray[int]): Tensor[T] =
  ## Estica dims de tamanho 1 (ou ausentes) sem copiar, como `expand`.
  doAssert shape.len >= t.ndim
  let shift = shape.len - t.ndim
  var strides = newSeq[int](shape.len)
  for i in 0 ..< shape.len:
    if i < shift:
      strides[i] = 0
    else:
      let d = t.shape[i - shift]
      doAssert d == shape[i] or d == 1
      strides[i] = if d == 1: 0 else: t.strides[i - shift]
  var indexMap = newSeq[int](numel(shape))
  for flat in 0 ..< indexMap.len:
    indexMap[flat] = broadcastFlat(flat, shape, t.shape)
  view(t, @shape, strides, t.offset, indexMap)

# ------------------------------------------------------------- elementwise

proc unary[T](a: Tensor[T], f, df: proc (x: T): T): Tensor[T] =
  var data = newSeq[T](a.numel)
  for i in 0 ..< data.len:
    data[i] = f(a.getFlat(i))
  result = fromData(a.shape, data, a.requiresGrad)
  result.parents = @[a]
  let outT = result
  result.backwardFn = proc () =
    for i in 0 ..< outT.grad.len:
      a.grad[i] += outT.grad[i] * df(a.getFlat(i))

proc relu*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = max(x, T(0)),
           proc (x: T): T = (if x > T(0): T(1) else: T(0)))

proc tanh*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = T(math.tanh(float64(x))),
           proc (x: T): T =
             let t = math.tanh(float64(x)); T(1.0 - t * t))

proc sigmoid*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = T(1.0 / (1.0 + exp(-float64(x)))),
           proc (x: T): T =
             let s = 1.0 / (1.0 + exp(-float64(x))); T(s * (1.0 - s)))

proc exp*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = T(math.exp(float64(x))),
           proc (x: T): T = T(math.exp(float64(x))))

proc log*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = T(math.ln(float64(x))),
           proc (x: T): T = T(1) / x)

proc sqrt*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = T(math.sqrt(float64(x))),
           proc (x: T): T = T(0.5 / math.sqrt(float64(x))))

proc abs*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = abs(x),
           proc (x: T): T = (if x > T(0): T(1) elif x < T(0): T(-1)
                             else: T(0)))

proc neg*[T](a: Tensor[T]): Tensor[T] =
  unary(a, proc (x: T): T = -x, proc (x: T): T = T(-1))

proc `-`*[T](a: Tensor[T]): Tensor[T] = neg(a)

proc pow*[T](a: Tensor[T], exponent: float64): Tensor[T] =
  unary(a, proc (x: T): T = T(math.pow(float64(x), exponent)),
           proc (x: T): T =
             T(exponent * math.pow(float64(x), exponent - 1.0)))

proc clamp*[T](a: Tensor[T], lo, hi: float64): Tensor[T] =
  unary(a, proc (x: T): T = min(max(x, T(lo)), T(hi)),
           proc (x: T): T =
             (if x > T(lo) and x < T(hi): T(1) else: T(0)))

proc binary[T](a, b: Tensor[T], f, da, db: proc (x, y: T): T): Tensor[T] =
  let outShape = broadcastShape(a.shape, b.shape)
  var data = newSeq[T](numel(outShape))
  let sameShape = a.shape == b.shape
  # caminho rápido do bias: um lado é a última dim do outro ([n] ou [1,n])
  let lastDim = if outShape.len > 0: outShape[^1] else: 1
  let bIsRow = a.shape == outShape and b.numel == lastDim and
               (b.ndim == 1 or b.shape == @[1, lastDim])
  let aIsRow = b.shape == outShape and a.numel == lastDim and
               (a.ndim == 1 or a.shape == @[1, lastDim])
  proc aIndex(flat: int): int =
    if sameShape or bIsRow: flat
    elif aIsRow: flat mod lastDim
    else: broadcastFlat(flat, outShape, a.shape)
  proc bIndex(flat: int): int =
    if sameShape or aIsRow: flat
    elif bIsRow: flat mod lastDim
    else: broadcastFlat(flat, outShape, b.shape)
  for flat in 0 ..< data.len:
    data[flat] = f(a.getFlat(aIndex(flat)), b.getFlat(bIndex(flat)))
  result = fromData(outShape, data, a.requiresGrad or b.requiresGrad)
  result.parents = @[a, b]
  let outT = result
  result.backwardFn = proc () =
    for flat in 0 ..< outT.grad.len:
      let g = outT.grad[flat]
      if g == T(0): continue
      let ai = aIndex(flat)
      let bi = bIndex(flat)
      a.grad[ai] += g * da(a.getFlat(ai), b.getFlat(bi))
      b.grad[bi] += g * db(a.getFlat(ai), b.getFlat(bi))

proc `+`*[T](a, b: Tensor[T]): Tensor[T] =
  binary(a, b, proc (x, y: T): T = x + y,
               proc (x, y: T): T = T(1),
               proc (x, y: T): T = T(1))

proc `-`*[T](a, b: Tensor[T]): Tensor[T] =
  binary(a, b, proc (x, y: T): T = x - y,
               proc (x, y: T): T = T(1),
               proc (x, y: T): T = T(-1))

proc `*`*[T](a, b: Tensor[T]): Tensor[T] =
  ## Elementwise, como no PyTorch (matmul é `matmul`).
  binary(a, b, proc (x, y: T): T = x * y,
               proc (x, y: T): T = y,
               proc (x, y: T): T = x)

proc `/`*[T](a, b: Tensor[T]): Tensor[T] =
  binary(a, b, proc (x, y: T): T = x / y,
               proc (x, y: T): T = T(1) / y,
               proc (x, y: T): T = -x / (y * y))

# ops com escalar
proc `+`*[T](a: Tensor[T], s: float64): Tensor[T] =
  unary(a, proc (x: T): T = x + T(s), proc (x: T): T = T(1))
proc `+`*[T](s: float64, a: Tensor[T]): Tensor[T] = a + s
proc `-`*[T](a: Tensor[T], s: float64): Tensor[T] = a + (-s)
proc `*`*[T](a: Tensor[T], s: float64): Tensor[T] =
  unary(a, proc (x: T): T = x * T(s), proc (x: T): T = T(s))
proc `*`*[T](s: float64, a: Tensor[T]): Tensor[T] = a * s
proc `/`*[T](a: Tensor[T], s: float64): Tensor[T] = a * (1.0 / s)

# --------------------------------------------------------------- reduções

proc reduce[T](a: Tensor[T], dim: int, keepdim: bool,
               scale: float64): Tensor[T] =
  ## Soma (scale=1) ou média (scale=1/n) em `dim`; dim=-999 reduz tudo.
  var outShape: seq[int]
  var n = 1
  if dim == -999:
    n = a.numel
    if keepdim:
      for _ in a.shape: outShape.add 1
  else:
    let nd = normalizeDim(dim, a.ndim)
    n = a.shape[nd]
    for i, d in a.shape:
      if i == nd:
        if keepdim: outShape.add 1
      else:
        outShape.add d
  var data = newSeq[T](numel(outShape))
  # mapa entrada -> saída, reusado no forward e no backward
  var indexMap = newSeq[int](a.numel)
  for flat in 0 ..< a.numel:
    if dim == -999:
      indexMap[flat] = 0
    else:
      let nd = normalizeDim(dim, a.ndim)
      var idx = unravel(flat, a.shape)
      if keepdim:
        idx[nd] = 0
        indexMap[flat] = ravel(idx, outShape)
      else:
        idx.delete(nd)
        indexMap[flat] = ravel(idx, outShape)
    data[indexMap[flat]] += a.getFlat(flat) * T(scale)
  result = fromData(outShape, data, a.requiresGrad)
  result.parents = @[a]
  let outT = result
  result.backwardFn = proc () =
    for flat in 0 ..< a.numel:
      a.grad[flat] += outT.grad[indexMap[flat]] * T(scale)

proc sum*[T](a: Tensor[T], dim = -999, keepdim = false): Tensor[T] =
  reduce(a, dim, keepdim, 1.0)

proc mean*[T](a: Tensor[T], dim = -999, keepdim = false): Tensor[T] =
  let n = if dim == -999: a.numel
          else: a.shape[normalizeDim(dim, a.ndim)]
  reduce(a, dim, keepdim, 1.0 / n.float64)

proc max*[T](a: Tensor[T], dim: int, keepdim = false): Tensor[T] =
  let nd = normalizeDim(dim, a.ndim)
  var outShape: seq[int]
  for i, d in a.shape:
    if i == nd:
      if keepdim: outShape.add 1
    else:
      outShape.add d
  var data = newSeq[T](numel(outShape))
  var argmaxFlat = newSeq[int](numel(outShape))
  for i in 0 ..< data.len: data[i] = T(-Inf)
  for flat in 0 ..< a.numel:
    var idx = unravel(flat, a.shape)
    let outFlat = if keepdim:
                    idx[nd] = 0; ravel(idx, outShape)
                  else:
                    idx.delete(nd); ravel(idx, outShape)
    let v = a.getFlat(flat)
    if v > data[outFlat]:
      data[outFlat] = v
      argmaxFlat[outFlat] = flat
  result = fromData(outShape, data, a.requiresGrad)
  result.parents = @[a]
  let outT = result
  result.backwardFn = proc () =
    for i in 0 ..< outT.grad.len:
      a.grad[argmaxFlat[i]] += outT.grad[i]

proc argmax*[T](a: Tensor[T], dim: int): seq[int] =
  ## Sem gradiente, como no PyTorch.
  let nd = normalizeDim(dim, a.ndim)
  var outShape: seq[int]
  for i, d in a.shape:
    if i != nd: outShape.add d
  result = newSeq[int](numel(outShape))
  var best = newSeq[T](numel(outShape))
  for i in 0 ..< best.len: best[i] = T(-Inf)
  for flat in 0 ..< a.numel:
    var idx = unravel(flat, a.shape)
    let along = idx[nd]
    idx.delete(nd)
    let outFlat = ravel(idx, outShape)
    let v = a.getFlat(flat)
    if v > best[outFlat]:
      best[outFlat] = v
      result[outFlat] = along

proc softmax*[T](a: Tensor[T], dim = -1): Tensor[T] =
  let nd = normalizeDim(dim, a.ndim)
  var data = newSeq[T](a.numel)
  # para cada "linha" ao longo de nd: max, soma dos exp, normaliza
  for flat in 0 ..< a.numel:
    var idx = unravel(flat, a.shape)
    if idx[nd] != 0: continue
    var mx = T(-Inf)
    for k in 0 ..< a.shape[nd]:
      idx[nd] = k
      mx = max(mx, a.getFlat(ravel(idx, a.shape)))
    var total = 0.0
    for k in 0 ..< a.shape[nd]:
      idx[nd] = k
      let e = math.exp(float64(a.getFlat(ravel(idx, a.shape)) - mx))
      data[ravel(idx, a.shape)] = T(e)
      total += e
    for k in 0 ..< a.shape[nd]:
      idx[nd] = k
      let f = ravel(idx, a.shape)
      data[f] = T(float64(data[f]) / total)
  result = fromData(a.shape, data, a.requiresGrad)
  result.parents = @[a]
  let outT = result
  result.backwardFn = proc () =
    # dx_i = y_i * (g_i - sum_j g_j * y_j)
    for flat in 0 ..< a.numel:
      var idx = unravel(flat, a.shape)
      if idx[nd] != 0: continue
      var dot = T(0)
      for k in 0 ..< a.shape[nd]:
        idx[nd] = k
        let f = ravel(idx, a.shape)
        dot += outT.grad[f] * outT.getFlat(f)
      for k in 0 ..< a.shape[nd]:
        idx[nd] = k
        let f = ravel(idx, a.shape)
        a.grad[f] += outT.getFlat(f) * (outT.grad[f] - dot)

proc cat*[T](tensors: openArray[Tensor[T]], dim = 0): Tensor[T] =
  doAssert tensors.len > 0
  let nd = normalizeDim(dim, tensors[0].ndim)
  var outShape = tensors[0].shape
  var total = 0
  for t in tensors:
    doAssert t.ndim == tensors[0].ndim
    for i in 0 ..< t.ndim:
      if i != nd: doAssert t.shape[i] == outShape[i]
    total += t.shape[nd]
  outShape[nd] = total
  var data = newSeq[T](numel(outShape))
  var maps: seq[seq[int]]  # por tensor: posição dele -> posição na saída
  var offsetAlong = 0
  for t in tensors:
    var m = newSeq[int](t.numel)
    for flat in 0 ..< t.numel:
      var idx = unravel(flat, t.shape)
      idx[nd] += offsetAlong
      m[flat] = ravel(idx, outShape)
      data[m[flat]] = t.getFlat(flat)
    maps.add m
    offsetAlong += t.shape[nd]
  var anyGrad = false
  for t in tensors:
    if t.requiresGrad: anyGrad = true
  result = fromData(outShape, data, anyGrad)
  result.parents = @tensors
  let outT = result
  let parentsCopy = @tensors
  result.backwardFn = proc () =
    for ti, t in parentsCopy:
      for flat in 0 ..< t.numel:
        t.grad[flat] += outT.grad[maps[ti][flat]]

proc stack*[T](tensors: openArray[Tensor[T]], dim = 0): Tensor[T] =
  var expanded: seq[Tensor[T]]
  for t in tensors:
    expanded.add unsqueeze(t, dim)
  cat(expanded, dim)

# ----------------------------------------------------------------- matmul

proc batchOffset[T](t: Tensor[T], batchIdx: seq[int],
                    batchShape: seq[int]): int =
  ## Offset no storage do lote de `t` correspondente ao lote broadcast.
  let tBatchDims = t.ndim - 2
  let shift = batchShape.len - tBatchDims
  result = t.offset
  for i in 0 ..< tBatchDims:
    let idx = if t.shape[i] == 1: 0 else: batchIdx[shift + i]
    result += idx * t.strides[i]

proc batchGradBase[T](t: Tensor[T], batchIdx: seq[int],
                      batchShape: seq[int]): int =
  ## Posição plana lógica do início do lote de `t` (para o grad).
  let tBatchDims = t.ndim - 2
  let shift = batchShape.len - tBatchDims
  var fullIdx = newSeq[int](t.ndim)
  for i in 0 ..< tBatchDims:
    fullIdx[i] = if t.shape[i] == 1: 0 else: batchIdx[shift + i]
  ravel(fullIdx, t.shape)

proc matmul*[T](a, b: Tensor[T]): Tensor[T] =
  ## [..., m, k] @ [..., k, n] -> [..., m, n], com broadcast do lote.
  doAssert a.ndim >= 2 and b.ndim >= 2
  if a.ndim == 2 and b.ndim == 2 and a.isContiguous and b.isContiguous:
    # caminho rápido 2D contíguo: ponteiros crus, loop i,k,j
    let m = a.shape[0]
    let k = a.shape[1]
    doAssert b.shape[0] == k
    let n = b.shape[1]
    var data = newSeq[T](m * n)
    let ap = cast[ptr UncheckedArray[T]](addr a.storage.data[a.offset])
    let bp = cast[ptr UncheckedArray[T]](addr b.storage.data[b.offset])
    let op = cast[ptr UncheckedArray[T]](addr data[0])
    for i in 0 ..< m:
      for kk in 0 ..< k:
        let aik = ap[i * k + kk]
        if aik == T(0): continue
        for j in 0 ..< n:
          op[i * n + j] += aik * bp[kk * n + j]
    result = fromData(@[m, n], data, a.requiresGrad or b.requiresGrad)
    result.parents = @[a, b]
    let outT = result
    result.backwardFn = proc () =
      let gp = cast[ptr UncheckedArray[T]](addr outT.grad[0])
      let agp = cast[ptr UncheckedArray[T]](addr a.grad[0])
      let bgp = cast[ptr UncheckedArray[T]](addr b.grad[0])
      for i in 0 ..< m:            # dA = dOut @ B^T
        for kk in 0 ..< k:
          var s = T(0)
          for j in 0 ..< n:
            s += gp[i * n + j] * bp[kk * n + j]
          agp[i * k + kk] += s
      for kk in 0 ..< k:           # dB = A^T @ dOut
        for i in 0 ..< m:
          let aik = ap[i * k + kk]
          if aik == T(0): continue
          for j in 0 ..< n:
            bgp[kk * n + j] += aik * gp[i * n + j]
    return result
  let m = a.shape[^2]
  let k = a.shape[^1]
  doAssert b.shape[^2] == k,
    &"matmul: {a.shape} @ {b.shape} não fecha"
  let n = b.shape[^1]
  let batchShape = broadcastShape(a.shape[0 ..< a.ndim - 2],
                                  b.shape[0 ..< b.ndim - 2])
  let outShape = batchShape & @[m, n]
  var data = newSeq[T](numel(outShape))
  let batches = numel(batchShape)
  for batch in 0 ..< batches:
    let batchIdx = unravel(batch, batchShape)
    let aBase = batchOffset(a, batchIdx, batchShape)
    let bBase = batchOffset(b, batchIdx, batchShape)
    let oBase = batch * m * n
    for i in 0 ..< m:
      for kk in 0 ..< k:
        let aik = a.storage.data[aBase + i * a.strides[^2] +
                                 kk * a.strides[^1]]
        if aik == T(0): continue
        for j in 0 ..< n:
          data[oBase + i * n + j] += aik *
            b.storage.data[bBase + kk * b.strides[^2] + j * b.strides[^1]]
  result = fromData(outShape, data, a.requiresGrad or b.requiresGrad)
  result.parents = @[a, b]
  let outT = result
  result.backwardFn = proc () =
    for batch in 0 ..< batches:
      let batchIdx = unravel(batch, batchShape)
      let aBase = batchOffset(a, batchIdx, batchShape)
      let bBase = batchOffset(b, batchIdx, batchShape)
      let oBase = batch * m * n
      let aGradBase = batchGradBase(a, batchIdx, batchShape)
      let bGradBase = batchGradBase(b, batchIdx, batchShape)
      # dA = dOut @ B^T
      for i in 0 ..< m:
        for kk in 0 ..< k:
          var s = T(0)
          for j in 0 ..< n:
            s += outT.grad[oBase + i * n + j] *
              b.storage.data[bBase + kk * b.strides[^2] + j * b.strides[^1]]
          a.grad[aGradBase + i * k + kk] += s
      # dB = A^T @ dOut
      for kk in 0 ..< k:
        for i in 0 ..< m:
          let aik = a.storage.data[aBase + i * a.strides[^2] +
                                   kk * a.strides[^1]]
          if aik == T(0): continue
          for j in 0 ..< n:
            b.grad[bGradBase + kk * n + j] +=
              aik * outT.grad[oBase + i * n + j]

proc mseLoss*[T](pred, target: Tensor[T]): Tensor[T] =
  doAssert pred.shape == target.shape
  var s = 0.0
  for i in 0 ..< pred.numel:
    let d = float64(pred.getFlat(i) - target.getFlat(i))
    s += d * d
  result = fromData(newSeq[int](),
                    @[T(s / pred.numel.float64)], pred.requiresGrad)
  result.parents = @[pred]
  let outT = result
  result.backwardFn = proc () =
    let n = pred.numel.float64
    for i in 0 ..< pred.numel:
      pred.grad[i] += outT.grad[0] *
        T(2.0 * float64(pred.getFlat(i) - target.getFlat(i)) / n)

# --------------------------------------------------------------------- nn

proc initLinear*[T: float32 | float64](
    inFeatures, outFeatures: int, rng: var Rand): Linear[T] =
  ## Inicialização Xavier/Glorot, como o nn.Linear do PyTorch aproxima.
  let scale = sqrt(2.0 / (inFeatures + outFeatures).float64)
  Linear[T](weight: randn[T](@[inFeatures, outFeatures], rng, scale, true),
            bias: zeros[T](@[outFeatures], true))

proc linear*(inFeatures, outFeatures: int,
             rng: var Rand): Linear[float64] =
  ## Atalho float64 de `initLinear[float64]`.
  initLinear[float64](inFeatures, outFeatures, rng)

proc forward*[T](l: Linear[T], x: Tensor[T]): Tensor[T] =
  ## x: [..., inFeatures] -> [..., outFeatures]; bias faz broadcast.
  matmul(x, l.weight) + l.bias

proc parameters*[T](l: Linear[T]): seq[Tensor[T]] = @[l.weight, l.bias]
