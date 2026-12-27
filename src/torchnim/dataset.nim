## torchnim/dataset — DataLoader simples para classificação:
## X é um tensor [N, ...], y são os rótulos inteiros.
import std/random
import ./tensor

type
  Batch*[T: float32 | float64] = object
    x*: Tensor[T]
    y*: seq[int]

  DataLoader*[T: float32 | float64] = object
    x*: Tensor[T]
    y*: seq[int]
    batchSize*: int
    shuffle*: bool
    dropLast*: bool
    rng: Rand

proc initDataLoader*[T](x: Tensor[T], y: openArray[int], batchSize: int,
                        shuffle = true, seed = 42'i64,
                        dropLast = false): DataLoader[T] =
  doAssert x.shape[0] == y.len
  doAssert batchSize > 0
  DataLoader[T](x: x, y: @y, batchSize: batchSize, shuffle: shuffle,
                dropLast: dropLast, rng: initRand(seed))

proc len*[T](loader: DataLoader[T]): int =
  ## Número de batches por época.
  if loader.dropLast:
    loader.y.len div loader.batchSize
  else:
    (loader.y.len + loader.batchSize - 1) div loader.batchSize

iterator batches*[T](loader: var DataLoader[T]): Batch[T] =
  ## Uma época: embaralha (se shuffle) e entrega os batches.
  var indices = newSeq[int](loader.y.len)
  for i in 0 ..< indices.len: indices[i] = i
  if loader.shuffle:
    loader.rng.shuffle(indices)
  var start = 0
  while start < indices.len:
    let stop = min(start + loader.batchSize, indices.len)
    if loader.dropLast and stop - start < loader.batchSize:
      break
    let batchIdx = indices[start ..< stop]
    var batchY = newSeq[int](batchIdx.len)
    for i, idx in batchIdx:
      batchY[i] = loader.y[idx]
    yield Batch[T](x: indexSelect(loader.x, 0, batchIdx), y: batchY)
    start = stop
