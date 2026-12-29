## Exporta um MLP pequeno para ONNX (MatMul+Add e Gemm) e confere a
## ida-e-volta importando de volta. O arquivo gerado roda em qualquer
## runtime ONNX (validado contra o onnxruntime oficial no Kaggle).
import std/[os, random, strformat]
import torchnim

var rng = initRand(42)
let l1 = initLinear[float32](16, 32, rng)
let l2 = initLinear[float32](32, 8, rng)
let layers = @[onnxLayer(l1, actRelu), onnxLayer(l2, actNone)]

let dir = getTempDir()
exportOnnx(dir / "torchnim_mlp.onnx", layers)
exportOnnx(dir / "torchnim_mlp_gemm.onnx", layers, useGemm = true)
echo &"exportado: {dir / \"torchnim_mlp.onnx\"} e variante Gemm"

var xdata = newSeq[float32](4 * 16)
for i in 0 ..< xdata.len:
  xdata[i] = float32(i mod 7) / 3.0'f32 - 1.0'f32
let x = tensor(xdata, @[4, 16])
let esperado = matmul(relu(matmul(x, l1.weight) + l1.bias),
                      l2.weight) + l2.bias
let importado = importOnnx(dir / "torchnim_mlp.onnx")
let y = importado.forward(x)
var maxErr = 0.0'f32
for i in 0 ..< y.numel:
  maxErr = max(maxErr, abs(y.getFlat(i) - esperado.getFlat(i)))
echo &"ida-e-volta: erro máximo {maxErr}"
doAssert maxErr < 1e-6
