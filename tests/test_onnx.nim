## Testes ONNX (fatia MLP): ida-e-volta MatMul+Add e Gemm,
## ativações, batch dinâmico, modelo "externo" montado à mão
## (Gemm transB/alpha/beta, float_data, initializer em graph.input,
## Add com bias invertido) e erros claros p/ op/dtype/lixo.
import std/[os, strutils, unittest]
import ../src/torchnim/tensor
import ../src/torchnim/onnx

let dir = getTempDir() / "torchnim_onnx_test"
createDir(dir)

proc makeLinear(inF, outF, seed: int): Linear[float32] =
  var w = newSeq[float32](inF * outF)
  for i in 0 ..< w.len:
    w[i] = float32(((i * 37 + seed * 11) mod 23) - 11) / 17.0'f32
  var b = newSeq[float32](outF)
  for i in 0 ..< b.len:
    b[i] = float32(((i * 13 + seed * 7) mod 9) - 4) / 10.0'f32
  Linear[float32](weight: tensor(w, @[inF, outF], true),
                  bias: tensor(b, @[outF], true))

proc makeInput(batch, features, seed: int): Tensor[float32] =
  var data = newSeq[float32](batch * features)
  for i in 0 ..< data.len:
    data[i] = float32(((i * 29 + seed * 5) mod 19) - 9) / 7.0'f32
  tensor(data, @[batch, features])

proc manualForward(layers: openArray[OnnxLayer],
                   x: Tensor[float32]): Tensor[float32] =
  ## Referência calculada direto nas camadas, sem passar pelo
  ## forward do OnnxMlp importado.
  result = x
  for layer in layers:
    result = matmul(result, layer.linear.weight) + layer.linear.bias
    case layer.activation
    of actNone: discard
    of actRelu: result = relu(result)
    of actTanh: result = tanh(result)
    of actSigmoid: result = sigmoid(result)

proc maxErr(a, b: Tensor[float32]): float32 =
  doAssert a.shape == b.shape
  for i in 0 ..< a.numel:
    result = max(result, abs(a.getFlat(i) - b.getFlat(i)))

# --- montador protobuf mínimo p/ simular arquivo de outro exportador
proc pbVarint(v: uint64): string =
  var x = v
  while true:
    let b = byte(x and 0x7f'u64)
    x = x shr 7
    if x == 0:
      result.add char(b)
      break
    result.add char(b or 0x80'u8)

proc pbTag(field, wire: int): string =
  pbVarint(uint64((field shl 3) or wire))

proc pbLen(field: int, payload: string): string =
  pbTag(field, 2) & pbVarint(uint64(payload.len)) & payload

proc pbStr(field: int, s: string): string = pbLen(field, s)
proc pbVar(field: int, v: int64): string =
  pbTag(field, 0) & pbVarint(cast[uint64](v))

proc pbAttrF(name: string, v: float32): string =
  result = pbStr(1, name) & pbTag(3, 5)
  let bits = cast[uint32](v)
  for shift in 0 ..< 4:
    result.add char((bits shr (8 * shift)) and 0xff'u32)

proc pbAttrI(name: string, v: int64): string =
  pbStr(1, name) & pbVar(4, v)

proc pbTensorFloatData(name: string, dims: openArray[int],
                       data: openArray[float32]): string =
  ## dims como varint solto (não packed) + float_data packed.
  for d in dims:
    result.add pbVar(1, int64(d))
  result.add pbVar(2, 1)
  var packed = ""
  for v in data:
    let bits = cast[uint32](v)
    for shift in 0 ..< 4:
      packed.add char((bits shr (8 * shift)) and 0xff'u32)
  result.add pbLen(4, packed)
  result.add pbStr(8, name)

proc pbNode(op: string, inputs, outputs: openArray[string],
            attrs: openArray[string] = []): string =
  for s in inputs:
    result.add pbStr(1, s)
  for s in outputs:
    result.add pbStr(2, s)
  result.add pbStr(4, op)
  for a in attrs:
    result.add pbLen(5, a)

proc pbModel(graph: string): string =
  pbVar(1, 7) & pbLen(2, pbVar(2, 13)) & pbLen(7, graph)

suite "onnx mlp":
  test "ida-e-volta MatMul+Add, 3 camadas, erro <= 1e-6":
    let layers = @[
      onnxLayer(makeLinear(4, 8, 1), actRelu),
      onnxLayer(makeLinear(8, 6, 2), actTanh),
      onnxLayer(makeLinear(6, 3, 3), actSigmoid)]
    let model = onnxMlp(layers)
    let path = dir / "mlp.onnx"
    exportOnnx(path, model)
    let bytes = readFile(path)
    check bytes.len > 0
    check "torchnim" in bytes
    check "MatMul" in bytes and "Add" in bytes
    check "Relu" in bytes and "Tanh" in bytes and "Sigmoid" in bytes
    let imported = importOnnx(path)
    check imported.layers.len == 3
    check imported.inputName == "input"
    check imported.outputName == "output"
    check imported.opsetVersion == 13
    check imported.layers[0].activation == actRelu
    check imported.layers[1].activation == actTanh
    check imported.layers[2].activation == actSigmoid
    for i in 0 ..< 3:
      check imported.layers[i].linear.weight.shape ==
        layers[i].linear.weight.shape
      check imported.layers[i].linear.weight.data ==
        layers[i].linear.weight.data
      check imported.layers[i].linear.bias.data ==
        layers[i].linear.bias.data
    for batch in [1, 5, 13]:
      let x = makeInput(batch, 4, batch)
      let expected = manualForward(layers, x)
      let got = imported.forward(x)
      let err = maxErr(expected, got)
      echo "  batch ", batch, " erro max: ", err
      check err <= 1e-6'f32

  test "ida-e-volta Gemm e reexportação do importado":
    let layers = @[
      onnxLayer(makeLinear(16, 32, 4), actRelu),
      onnxLayer(makeLinear(32, 16, 5), actTanh),
      onnxLayer(makeLinear(16, 4, 6))]
    let bytes = exportOnnxBytes(onnxMlp(layers, "entrada", "saida"),
                                useGemm = true)
    check "Gemm" in bytes
    check "MatMul" notin bytes
    let imported = importOnnxBytes(bytes)
    check imported.inputName == "entrada"
    check imported.outputName == "saida"
    check imported.layers[2].activation == actNone
    let x = makeInput(7, 16, 3)
    let err = maxErr(manualForward(layers, x), imported.forward(x))
    echo "  gemm erro max: ", err
    check err <= 1e-6'f32
    # importado -> exporta (MatMul+Add) -> importa de novo
    let again = importOnnxBytes(exportOnnxBytes(imported))
    check maxErr(imported.forward(x), again.forward(x)) <= 1e-6'f32

  test "camada única sem ativação e peso não contíguo":
    let wt = tensor(@[1.0'f32, 2, 3, 4, 5, 6], @[3, 2], true).t
    check wt.shape == @[2, 3]
    let layer = onnxLayer(Linear[float32](
      weight: wt, bias: tensor(@[0.5'f32, -0.5, 1.5], @[3], true)))
    let imported = importOnnxBytes(exportOnnxBytes(onnxMlp(@[layer])))
    check imported.layers[0].linear.weight.data == wt.data
    let x = makeInput(4, 2, 9)
    check maxErr(manualForward(@[layer], x),
                 imported.forward(x)) <= 1e-6'f32

  test "forward com prefixo 3D [batch, seq, features]":
    let layers = @[onnxLayer(makeLinear(4, 6, 1), actRelu),
                   onnxLayer(makeLinear(6, 3, 2))]
    let imported = importOnnxBytes(exportOnnxBytes(onnxMlp(layers)))
    let x3 = makeInput(6, 4, 2)  # 6 linhas = [2, 3, 4] achatado
    let y3 = imported.forward(reshape(x3, @[2, 3, 4]))
    check y3.shape == @[2, 3, 3]
    check maxErr(manualForward(layers, x3),
                 reshape(y3, @[6, 3])) <= 1e-6'f32

  test "externo: Gemm transB/alpha/beta + Relu, float_data":
    # W guardado [out=2, in=3], alpha=2, C [1,2]=[4,-2], beta=0.5
    # => W efetivo [[2,1],[0,4],[-2,0]], bias [2,-1]
    # x=[1,2,3] -> [-2, 8] -> Relu -> [0, 8]
    let graph =
      pbLen(1, pbNode("Gemm", ["x", "W", "C"], ["h"],
                      [pbAttrI("transB", 1), pbAttrF("alpha", 2.0'f32),
                       pbAttrF("beta", 0.5'f32)])) &
      pbLen(1, pbNode("Relu", ["h"], ["y"])) &
      pbStr(2, "externo") &
      pbLen(5, pbTensorFloatData("W", [2, 3],
                                 [1.0'f32, 0, -1, 0.5, 2, 0])) &
      pbLen(5, pbTensorFloatData("C", [1, 2], [4.0'f32, -2])) &
      pbLen(11, pbStr(1, "x")) &
      pbLen(11, pbStr(1, "W")) &  # initializer em graph.input (antigo)
      pbLen(11, pbStr(1, "C")) &
      pbLen(12, pbStr(1, "y"))
    let imported = importOnnxBytes(pbModel(graph))
    check imported.layers.len == 1
    check imported.layers[0].activation == actRelu
    check imported.layers[0].linear.weight.shape == @[3, 2]
    let y = imported.forward(tensor(@[1.0'f32, 2, 3], @[1, 3]))
    check y.data == @[0.0'f32, 8.0]

  test "externo: MatMul + Add com bias na 1ª posição":
    let graph =
      pbLen(1, pbNode("MatMul", ["x", "W"], ["h"])) &
      pbLen(1, pbNode("Add", ["b", "h"], ["y"])) &
      pbLen(5, pbTensorFloatData("W", [2, 2], [1.0'f32, 2, 3, 4])) &
      pbLen(5, pbTensorFloatData("b", [2], [10.0'f32, 20])) &
      pbLen(11, pbStr(1, "x")) &
      pbLen(12, pbStr(1, "y"))
    let imported = importOnnxBytes(pbModel(graph))
    let y = imported.forward(tensor(@[1.0'f32, 1], @[1, 2]))
    check y.data == @[14.0'f32, 26.0]  # [1+3+10, 2+4+20]

  test "residual: ida-e-volta e externo sem bias":
    let layers = @[onnxLayer(makeLinear(4, 8, 1), actRelu),
                   onnxLayer(makeLinear(8, 4, 2))]
    let model = onnxMlp(layers, residual = true)
    let imported = importOnnxBytes(exportOnnxBytes(model))
    check imported.residual
    let x = makeInput(3, 4, 4)
    check maxErr(manualForward(layers, x) + x,
                 imported.forward(x)) <= 1e-6'f32
    # externo estilo bloco transformer: Y = X + MatMul(Relu(MatMul))
    let graph =
      pbLen(1, pbNode("MatMul", ["X", "W1"], ["H1"])) &
      pbLen(1, pbNode("Relu", ["H1"], ["H2"])) &
      pbLen(1, pbNode("MatMul", ["H2", "W2"], ["H3"])) &
      pbLen(1, pbNode("Add", ["X", "H3"], ["Y"])) &
      pbLen(5, pbTensorFloatData("W1", [2, 2], [1.0'f32, 0, 0, 1])) &
      pbLen(5, pbTensorFloatData("W2", [2, 2], [2.0'f32, 0, 0, 2])) &
      pbLen(11, pbStr(1, "X")) &
      pbLen(12, pbStr(1, "Y"))
    let ext = importOnnxBytes(pbModel(graph))
    check ext.residual
    check ext.layers.len == 2
    let y = ext.forward(tensor(@[1.0'f32, -1], @[1, 2]))
    check y.data == @[3.0'f32, -1.0]  # [1,-1] + 2*Relu([1,-1])

  test "op não suportada falha com erro claro":
    let graph =
      pbLen(1, pbNode("Conv", ["x", "W"], ["y"])) &
      pbLen(5, pbTensorFloatData("W", [1, 1, 1, 1], [1.0'f32])) &
      pbLen(11, pbStr(1, "x")) &
      pbLen(12, pbStr(1, "y"))
    expect AssertionDefect:
      discard importOnnxBytes(pbModel(graph))

  test "dtype não suportado falha com erro claro":
    let wInt64 = pbVar(1, 2) & pbVar(1, 2) & pbVar(2, 7) &
                 pbStr(8, "W")
    let graph =
      pbLen(1, pbNode("MatMul", ["x", "W"], ["y"])) &
      pbLen(5, wInt64) &
      pbLen(11, pbStr(1, "x")) &
      pbLen(12, pbStr(1, "y"))
    expect AssertionDefect:
      discard importOnnxBytes(pbModel(graph))

  test "arquivo inválido/truncado falha com erro claro":
    expect AssertionDefect:
      discard importOnnxBytes("")
    expect AssertionDefect:
      discard importOnnxBytes("isto não é ONNX de verdade")
    let bytes = exportOnnxBytes(onnxMlp(
      @[onnxLayer(makeLinear(4, 4, 1), actRelu)]))
    expect AssertionDefect:
      discard importOnnxBytes(bytes[0 ..< bytes.len div 2])

  test "modelo inválido não exporta":
    expect AssertionDefect:
      discard onnxMlp(newSeq[OnnxLayer]())
    expect AssertionDefect:
      discard onnxMlp(@[onnxLayer(makeLinear(4, 8, 1)),
                        onnxLayer(makeLinear(5, 2, 2))])  # 8 != 5
    expect AssertionDefect:
      discard onnxMlp(@[onnxLayer(makeLinear(4, 4, 1))],
                      inputName = "igual", outputName = "igual")
