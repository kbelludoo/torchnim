## MLP treinando na GPU (backend CUDA v1) + BitLinear 1,58-bit.
##
## Build (ex.: Colab com T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:mlp_cuda examples/mlp_cuda.nim
##   LD_LIBRARY_PATH=. ./mlp_cuda
import std/[math, random, strformat, times]
import torchnim

if not cudaAvailable():
  echo "CUDA não disponível nesta máquina; nada a fazer."
  quit(0)

var rng = initRand(42)
# dataset sintético: y = sin(x1) + x2^2 (regressão)
let n = 4096
var xData = newSeq[float32](n * 2)
var yData = newSeq[float32](n)
for i in 0 ..< n:
  let x1 = rng.rand(6.28) - 3.14
  let x2 = rng.rand(2.0) - 1.0
  xData[i * 2] = float32(x1)
  xData[i * 2 + 1] = float32(x2)
  yData[i] = float32(sin(x1) + x2 * x2)
let x = tensor(xData, @[n, 2]).cuda()
let y = tensor(yData, @[n, 1]).cuda()

proc train(bit: bool, steps: int): float32 =
  var r = initRand(42)
  var f1 = initLinear[float32](2, 128, r)
  var f2 = initLinear[float32](128, 128, r)
  var f3 = initLinear[float32](128, 1, r)
  var b1 = initBitLinear[float32](2, 128, r)
  var b2 = initBitLinear[float32](128, 128, r)
  var b3 = initBitLinear[float32](128, 1, r)
  for l in [addr f1, addr f2, addr f3]:
    l.weight = l.weight.cuda(); l.bias = l.bias.cuda()
  for l in [addr b1, addr b2, addr b3]:
    l.weight = l.weight.cuda(); l.bias = l.bias.cuda()
  var loss: Tensor[float32]
  let t0 = cpuTime()
  for step in 0 ..< steps:
    if bit:
      loss = mseLoss(forward(b3, gelu(forward(b2, gelu(forward(b1, x))))), y)
      let ps = parameters(b1) & parameters(b2) & parameters(b3)
      zeroGrad(ps); loss.backward(); sgdStep(ps, 0.05)
    else:
      loss = mseLoss(forward(f3, gelu(forward(f2, gelu(forward(f1, x))))), y)
      let ps = parameters(f1) & parameters(f2) & parameters(f3)
      zeroGrad(ps); loss.backward(); sgdStep(ps, 0.05)
    if step mod 50 == 0:
      echo &"  step {step}: loss {loss.item:.5f}"
  echo &"  tempo: {cpuTime() - t0:.2f}s"
  if bit:
    let p = packWeights(b2)
    echo &"  camada 128x128 empacotada: {packedBytes(p)}B vs " &
         &"{floatBytes(p)}B float32"
  loss.item

echo "MLP float32 na GPU:"
let lf = train(false, 200)
echo &"loss final float32: {lf:.5f}"
echo "MLP BitLinear 1,58-bit na GPU (STE):"
let lb = train(true, 200)
echo &"loss final bitlinear: {lb:.5f}"
