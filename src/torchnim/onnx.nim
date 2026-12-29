## torchnim/onnx — exportar/importar ONNX básico (MLP) em Nim puro,
## sem dependência externa: o protobuf do ONNX é escrito e lido à mão
## aqui (varint, length-delimited, fixed32/64), sem protoc nem lib.
##
## Escopo (subconjunto declarado, o resto falha com erro claro):
##   - modelo = pilha de camadas Linear + ativação opcional
##     (Relu/Tanh/Sigmoid), pesos float32; exporta entrada/saída
##     declaradas 2D [batch, features], importa também grafo com
##     entrada [..., features] (MLP sobre a última dim, ex.
##     [batch, seq, features]) e o forward aceita qualquer prefixo;
##   - exporta com ir_version 7 / opset ai.onnx 13 (MatMul + Add, ou
##     Gemm com `useGemm`), initializers em raw_data little-endian;
##   - importa esse subconjunto e variações comuns de outros
##     exportadores: Gemm (transB/alpha/beta, bias escalar ou
##     [1, out]), MatMul sem bias, Add com bias dos dois lados,
##     Identity no caminho, Constant como peso, initializers também
##     listados em graph.input (estilo antigo), float_data/double_data
##     além de raw_data, pesos float64 convertidos para float32 e
##     residual final Add(entrada, pilha) estilo bloco transformer;
##   - NÃO importa grafo arbitrário: outra op (Conv, Transpose no
##     peso, branch...), peso dinâmico, external data ou
##     dtype que não seja FLOAT/DOUBLE falha nomeando a op/tensor,
##     em vez de importar lixo.
import std/[strformat, tables]
import ./tensor

const
  OnnxIrVersion* = 7
  OnnxOpsetVersion* = 13

type
  OnnxActivation* = enum
    actNone = "none"
    actRelu = "Relu"
    actTanh = "Tanh"
    actSigmoid = "Sigmoid"

  OnnxLayer* = object
    linear*: Linear[float32]   ## weight [inFeatures, outFeatures]
    activation*: OnnxActivation

  OnnxMlp* = object
    layers*: seq[OnnxLayer]
    inputName*: string
    outputName*: string
    graphName*: string
    opsetVersion*: int  ## do arquivo importado; exportação usa 13
    residual*: bool     ## saída = entrada + pilha (in == out)

proc onnxLayer*(linear: Linear[float32],
                activation = actNone): OnnxLayer =
  OnnxLayer(linear: linear, activation: activation)

proc inFeatures*(l: OnnxLayer): int = l.linear.weight.shape[0]
proc outFeatures*(l: OnnxLayer): int = l.linear.weight.shape[1]

proc validateMlp(m: OnnxMlp) =
  doAssert m.layers.len > 0, "ONNX: modelo sem camada nenhuma"
  doAssert m.inputName.len > 0 and m.outputName.len > 0,
    "ONNX: nome de entrada/saída vazio"
  doAssert m.inputName != m.outputName,
    &"ONNX: entrada e saída com o mesmo nome '{m.inputName}'"
  for i, layer in m.layers:
    let w = layer.linear.weight
    let b = layer.linear.bias
    doAssert w.ndim == 2,
      &"ONNX: camada {i}: weight shape {w.shape}, esperado 2D [in, out]"
    doAssert w.shape[0] > 0 and w.shape[1] > 0,
      &"ONNX: camada {i}: weight shape {w.shape} com dim zero"
    doAssert b.shape == @[w.shape[1]],
      &"ONNX: camada {i}: bias shape {b.shape}, esperado [{w.shape[1]}]"
    if i > 0:
      doAssert w.shape[0] == m.layers[i - 1].outFeatures,
        &"ONNX: camada {i} espera {w.shape[0]} entradas, camada " &
        &"{i - 1} entrega {m.layers[i - 1].outFeatures}"
  if m.residual:
    doAssert m.layers[0].inFeatures == m.layers[^1].outFeatures,
      &"ONNX: residual exige in == out, modelo é " &
      &"{m.layers[0].inFeatures} -> {m.layers[^1].outFeatures}"

proc onnxMlp*(layers: openArray[OnnxLayer], inputName = "input",
              outputName = "output", graphName = "torchnim-mlp",
              residual = false): OnnxMlp =
  result = OnnxMlp(layers: @layers, inputName: inputName,
                   outputName: outputName, graphName: graphName,
                   opsetVersion: OnnxOpsetVersion, residual: residual)
  validateMlp(result)

proc forward*(m: OnnxMlp, x: Tensor[float32]): Tensor[float32] =
  ## x: [..., inFeatures] -> [..., outFeatures] (prefixo qualquer,
  ## ex. [batch, features] ou [batch, seq, features]).
  doAssert m.layers.len > 0, "ONNX: modelo sem camada nenhuma"
  doAssert x.ndim >= 2,
    &"ONNX: entrada shape {x.shape}, esperado [..., features]"
  doAssert x.shape[^1] == m.layers[0].inFeatures,
    &"ONNX: entrada com {x.shape[^1]} features, modelo espera " &
    &"{m.layers[0].inFeatures}"
  let prefix = x.shape[0 ..< x.ndim - 1]
  result = reshape(x, @[x.numel div x.shape[^1], x.shape[^1]])
  for layer in m.layers:
    result = layer.linear.forward(result)
    case layer.activation
    of actNone: discard
    of actRelu: result = relu(result)
    of actTanh: result = tanh(result)
    of actSigmoid: result = sigmoid(result)
  result = reshape(result, prefix & @[m.layers[^1].outFeatures])
  if m.residual:
    doAssert result.shape == x.shape,
      &"ONNX: residual com entrada {x.shape} e pilha {result.shape}"
    result = result + x

# ------------------------------------------------------- protobuf: escrita

proc addVarint(buf: var string, v: uint64) =
  var x = v
  while true:
    let b = byte(x and 0x7f'u64)
    x = x shr 7
    if x == 0:
      buf.add char(b)
      break
    buf.add char(b or 0x80'u8)

proc addTag(buf: var string, field, wire: int) =
  buf.addVarint(uint64((field shl 3) or wire))

proc varintField(field: int, v: int64): string =
  result.addTag(field, 0)
  result.addVarint(cast[uint64](v))

proc bytesField(field: int, payload: string): string =
  result.addTag(field, 2)
  result.addVarint(uint64(payload.len))
  result.add payload

proc stringField(field: int, s: string): string = bytesField(field, s)

proc packedInt64Field(field: int, vals: openArray[int64]): string =
  var payload = ""
  for v in vals:
    payload.addVarint(cast[uint64](v))
  bytesField(field, payload)

proc float32Raw(data: openArray[float32]): string =
  ## raw_data little-endian, byte a byte (independe do host).
  result = newString(data.len * 4)
  for i, v in data:
    let bits = cast[uint32](v)
    for shift in 0 ..< 4:
      result[i * 4 + shift] = char((bits shr (8 * shift)) and 0xff'u32)

proc tensorProto(name: string, shape: openArray[int],
                 data: openArray[float32]): string =
  ## TensorProto: 1 dims (packed), 2 data_type=1 FLOAT, 8 name,
  ## 9 raw_data.
  var dims = newSeq[int64](shape.len)
  for i, d in shape:
    dims[i] = int64(d)
  result.add packedInt64Field(1, dims)
  result.add varintField(2, 1)
  result.add stringField(8, name)
  result.add bytesField(9, float32Raw(data))

proc nodeProto(op: string, inputs, outputs: openArray[string],
               name: string): string =
  ## NodeProto: 1 input, 2 output, 3 name, 4 op_type.
  for s in inputs:
    result.add stringField(1, s)
  for s in outputs:
    result.add stringField(2, s)
  result.add stringField(3, name)
  result.add stringField(4, op)

proc valueInfoProto(name: string, features: int): string =
  ## ValueInfoProto: 1 name, 2 type; TypeProto: 1 tensor_type;
  ## Tensor: 1 elem_type=1 FLOAT, 2 shape; Shape: 1 dim (repetido);
  ## Dimension: 1 dim_value, 2 dim_param.
  var dimBatch = stringField(2, "batch")
  var dimFeat = varintField(1, int64(features))
  var shape = bytesField(1, dimBatch) & bytesField(1, dimFeat)
  var tensorType = varintField(1, 1) & bytesField(2, shape)
  var typ = bytesField(1, tensorType)
  stringField(1, name) & bytesField(2, typ)

proc exportOnnxBytes*(m: OnnxMlp, useGemm = false): string =
  ## Serializa o MLP como ModelProto ONNX (ir 7, opset 13).
  ## `useGemm`: uma op Gemm(x, W, b) por camada em vez de
  ## MatMul + Add (equivalente; alguns runtimes preferem).
  validateMlp(m)
  var nodes = ""
  var initializers = ""
  var current = m.inputName
  for i, layer in m.layers:
    let wName = &"layer{i}.weight"
    let bName = &"layer{i}.bias"
    initializers.add bytesField(5, tensorProto(
      wName, layer.linear.weight.shape, layer.linear.weight.data))
    initializers.add bytesField(5, tensorProto(
      bName, layer.linear.bias.shape, layer.linear.bias.data))
    let last = i == m.layers.high
    let chainFinal = if m.residual: "residual_in" else: m.outputName
    let linearOut =
      if last and layer.activation == actNone: chainFinal
      else: &"layer{i}.linear_out"
    if useGemm:
      nodes.add bytesField(1, nodeProto(
        "Gemm", [current, wName, bName], [linearOut], &"layer{i}_gemm"))
    else:
      let matmulOut = &"layer{i}.matmul_out"
      nodes.add bytesField(1, nodeProto(
        "MatMul", [current, wName], [matmulOut], &"layer{i}_matmul"))
      nodes.add bytesField(1, nodeProto(
        "Add", [matmulOut, bName], [linearOut], &"layer{i}_add"))
    current = linearOut
    if layer.activation != actNone:
      let actOut = if last: chainFinal else: &"layer{i}.act_out"
      nodes.add bytesField(1, nodeProto(
        $layer.activation, [current], [actOut],
        &"layer{i}_{$layer.activation}"))
      current = actOut
  if m.residual:
    nodes.add bytesField(1, nodeProto(
      "Add", [m.inputName, current], [m.outputName], "residual_add"))
  # GraphProto: 1 node, 2 name, 5 initializer, 11 input, 12 output.
  var graph = nodes
  graph.add stringField(2, m.graphName)
  graph.add initializers
  graph.add bytesField(11, valueInfoProto(
    m.inputName, m.layers[0].inFeatures))
  graph.add bytesField(12, valueInfoProto(
    m.outputName, m.layers[^1].outFeatures))
  # OperatorSetIdProto: 1 domain ("" = ai.onnx, omitido), 2 version.
  let opset = varintField(2, int64(OnnxOpsetVersion))
  # ModelProto: 1 ir_version, 2 producer_name, 7 graph, 8 opset_import.
  # (campo 2 como opset era recusado pelo onnxruntime oficial:
  # "Missing opset in the model" — achado validando no Kaggle)
  result.add varintField(1, int64(OnnxIrVersion))
  result.add stringField(2, "torchnim")
  result.add bytesField(8, opset)
  result.add bytesField(7, graph)

proc exportOnnx*(path: string, m: OnnxMlp, useGemm = false) =
  writeFile(path, exportOnnxBytes(m, useGemm))

proc exportOnnx*(path: string, layers: openArray[OnnxLayer],
                 inputName = "input", outputName = "output",
                 useGemm = false) =
  exportOnnx(path, onnxMlp(layers, inputName, outputName), useGemm)

# ------------------------------------------------------- protobuf: leitura

type
  PbField = object
    num: int
    wire: int
    varint: uint64  ## wire 0
    bytes: string   ## wire 1 (8B), 2 (payload), 5 (4B)

proc readVarint(buf: string, pos: var int, ctx: string): uint64 =
  var shift = 0
  while true:
    doAssert pos < buf.len, &"ONNX: protobuf truncado em {ctx}"
    let b = uint64(ord(buf[pos]))
    inc pos
    if shift < 64:
      result = result or ((b and 0x7f'u64) shl shift)
    shift += 7
    if (b and 0x80'u64) == 0:
      break
    doAssert shift <= 70, &"ONNX: varint longo demais em {ctx}"

proc parseFields(buf: string, ctx: string): seq[PbField] =
  var pos = 0
  while pos < buf.len:
    let tag = readVarint(buf, pos, ctx)
    let num = int(tag shr 3)
    let wire = int(tag and 7'u64)
    doAssert num > 0, &"ONNX: campo protobuf 0 em {ctx}"
    var f = PbField(num: num, wire: wire)
    case wire
    of 0:
      f.varint = readVarint(buf, pos, ctx)
    of 1, 5:
      let n = if wire == 1: 8 else: 4
      doAssert pos + n <= buf.len, &"ONNX: protobuf truncado em {ctx}"
      f.bytes = buf[pos ..< pos + n]
      pos += n
    of 2:
      let n = readVarint(buf, pos, ctx)
      doAssert n <= uint64(buf.len - pos),
        &"ONNX: campo {num} de {n} bytes não cabe em {ctx} " &
        &"({buf.len - pos} restantes)"
      f.bytes = buf[pos ..< pos + int(n)]
      pos += int(n)
    else:
      doAssert false,
        &"ONNX: wire type {wire} não suportado em {ctx} " &
        "(groups/inválido; arquivo não é ONNX válido?)"
    result.add f

proc packedInt64s(payload: string, ctx: string): seq[int64] =
  var pos = 0
  while pos < payload.len:
    result.add cast[int64](readVarint(payload, pos, ctx))

proc leFloat32(bytes: string, offset: int): float32 =
  var bits = 0'u32
  for shift in 0 ..< 4:
    bits = bits or (uint32(ord(bytes[offset + shift])) shl (8 * shift))
  cast[float32](bits)

proc leFloat64(bytes: string, offset: int): float64 =
  var bits = 0'u64
  for shift in 0 ..< 8:
    bits = bits or (uint64(ord(bytes[offset + shift])) shl (8 * shift))
  cast[float64](bits)

type
  RawTensor = object
    name: string
    dims: seq[int]
    data: seq[float32]

proc parseTensorProto(buf: string): RawTensor =
  ## TensorProto: 1 dims, 2 data_type, 4 float_data, 8 name,
  ## 9 raw_data, 10 double_data, 13 data_location, 14 external_data.
  var dataType = 0'i64
  var raw = ""
  var floats: seq[float32]
  var doubles: seq[float64]
  for f in parseFields(buf, "TensorProto"):
    case f.num
    of 1:
      if f.wire == 2:
        for d in packedInt64s(f.bytes, "TensorProto.dims"):
          result.dims.add int(d)
      elif f.wire == 0:
        result.dims.add int(cast[int64](f.varint))
      else:
        doAssert false, "ONNX: TensorProto.dims com wire type errado"
    of 2:
      doAssert f.wire == 0, "ONNX: TensorProto.data_type inválido"
      dataType = cast[int64](f.varint)
    of 4:
      if f.wire == 2:
        doAssert f.bytes.len mod 4 == 0,
          "ONNX: float_data packed com tamanho não múltiplo de 4"
        for off in countup(0, f.bytes.len - 4, 4):
          floats.add leFloat32(f.bytes, off)
      elif f.wire == 5:
        floats.add leFloat32(f.bytes, 0)
      else:
        doAssert false, "ONNX: float_data com wire type errado"
    of 8:
      doAssert f.wire == 2, "ONNX: TensorProto.name inválido"
      result.name = f.bytes
    of 9:
      doAssert f.wire == 2, "ONNX: raw_data inválido"
      raw = f.bytes
    of 10:
      if f.wire == 2:
        doAssert f.bytes.len mod 8 == 0,
          "ONNX: double_data packed com tamanho não múltiplo de 8"
        for off in countup(0, f.bytes.len - 8, 8):
          doubles.add leFloat64(f.bytes, off)
      elif f.wire == 1:
        doubles.add leFloat64(f.bytes, 0)
      else:
        doAssert false, "ONNX: double_data com wire type errado"
    of 13:
      doAssert f.wire != 0 or f.varint == 0,
        &"ONNX: tensor '{result.name}' com external data " &
        "(data_location=EXTERNAL) não suportado"
    of 14:
      doAssert false,
        &"ONNX: tensor '{result.name}' com external data não suportado"
    else:
      discard  # segment/quantização/etc: ignorado, dtype decide
  doAssert dataType == 1 or dataType == 11,
    &"ONNX: tensor '{result.name}': data_type {dataType} não " &
    "suportado (só 1=FLOAT e 11=DOUBLE)"
  var expected = 1'i64
  for d in result.dims:
    doAssert d >= 0, &"ONNX: tensor '{result.name}': dim negativa {d}"
    expected *= int64(d)
    doAssert expected <= int64(high(int32)),
      &"ONNX: tensor '{result.name}': dims {result.dims} grandes demais"
  if raw.len > 0:
    let elemSize = if dataType == 1: 4 else: 8
    doAssert raw.len mod elemSize == 0 and
             int64(raw.len div elemSize) == expected,
      &"ONNX: tensor '{result.name}': raw_data de {raw.len} bytes " &
      &"para dims {result.dims} (esperado {expected} elementos)"
    result.data = newSeq[float32](int(expected))
    for i in 0 ..< int(expected):
      result.data[i] = if dataType == 1: leFloat32(raw, i * 4)
                       else: float32(leFloat64(raw, i * 8))
  elif dataType == 1 and floats.len > 0:
    doAssert int64(floats.len) == expected,
      &"ONNX: tensor '{result.name}': float_data com {floats.len} " &
      &"elementos para dims {result.dims} (esperado {expected})"
    result.data = floats
  elif dataType == 11 and doubles.len > 0:
    doAssert int64(doubles.len) == expected,
      &"ONNX: tensor '{result.name}': double_data com {doubles.len} " &
      &"elementos para dims {result.dims} (esperado {expected})"
    result.data = newSeq[float32](doubles.len)
    for i, v in doubles:
      result.data[i] = float32(v)
  else:
    doAssert expected == 0,
      &"ONNX: tensor '{result.name}': sem raw_data/float_data/" &
      &"double_data para dims {result.dims} (external data?)"
    result.data = @[]

type
  RawNode = object
    inputs: seq[string]
    outputs: seq[string]
    name: string
    op: string
    domain: string
    attrF: Table[string, float64]
    attrI: Table[string, int64]
    constTensor: RawTensor
    hasConst: bool

proc parseNodeProto(buf: string): RawNode =
  ## NodeProto: 1 input, 2 output, 3 name, 4 op_type, 5 attribute,
  ## 7 domain. AttributeProto: 1 name, 3 f, 4 i, 6 t.
  for f in parseFields(buf, "NodeProto"):
    case f.num
    of 1:
      doAssert f.wire == 2, "ONNX: NodeProto.input inválido"
      result.inputs.add f.bytes
    of 2:
      doAssert f.wire == 2, "ONNX: NodeProto.output inválido"
      result.outputs.add f.bytes
    of 3:
      result.name = f.bytes
    of 4:
      result.op = f.bytes
    of 5:
      var attrName = ""
      var attrF = 0.0
      var hasF = false
      var attrI = 0'i64
      var hasI = false
      for af in parseFields(f.bytes, "AttributeProto"):
        case af.num
        of 1: attrName = af.bytes
        of 3:
          doAssert af.wire == 5, "ONNX: AttributeProto.f inválido"
          attrF = float64(leFloat32(af.bytes, 0))
          hasF = true
        of 4:
          doAssert af.wire == 0, "ONNX: AttributeProto.i inválido"
          attrI = cast[int64](af.varint)
          hasI = true
        of 6:
          result.constTensor = parseTensorProto(af.bytes)
          result.hasConst = true
        else:
          discard
      if attrName.len > 0:
        if hasF: result.attrF[attrName] = attrF
        if hasI: result.attrI[attrName] = attrI
    of 7:
      result.domain = f.bytes
    else:
      discard

type
  RawValueInfo = object
    name: string
    elemType: int64  ## 0 = não declarado
    dims: seq[int]   ## -1 = dim_param/desconhecida; vazio = sem shape
    hasShape: bool

proc parseValueInfoProto(buf: string): RawValueInfo =
  ## ValueInfoProto: 1 name, 2 type. TypeProto: 1 tensor_type.
  ## Tensor: 1 elem_type, 2 shape. Shape: 1 dim. Dimension:
  ## 1 dim_value, 2 dim_param.
  for f in parseFields(buf, "ValueInfoProto"):
    case f.num
    of 1:
      result.name = f.bytes
    of 2:
      for tf in parseFields(f.bytes, "TypeProto"):
        if tf.num == 1:
          for ef in parseFields(tf.bytes, "TypeProto.Tensor"):
            case ef.num
            of 1:
              result.elemType = cast[int64](ef.varint)
            of 2:
              result.hasShape = true
              for df in parseFields(ef.bytes, "TensorShapeProto"):
                if df.num == 1:
                  var dim = -1
                  for vf in parseFields(df.bytes, "Dimension"):
                    if vf.num == 1:
                      dim = int(cast[int64](vf.varint))
                  result.dims.add dim
            else:
              discard
    else:
      discard

# ------------------------------------------------------------ importação

proc biasValues(t: RawTensor, outFeatures: int, ctx: string):
    seq[float32] =
  ## Bias aceito: escalar [], [out] ou [1, out] (broadcast do ONNX).
  if t.dims.len == 0:
    doAssert t.data.len == 1, &"ONNX: {ctx}: bias escalar sem valor"
    result = newSeq[float32](outFeatures)
    for i in 0 ..< outFeatures:
      result[i] = t.data[0]
  elif t.dims == @[outFeatures] or t.dims == @[1, outFeatures]:
    result = t.data
  else:
    doAssert false,
      &"ONNX: {ctx}: bias '{t.name}' shape {t.dims}, esperado " &
      &"[{outFeatures}] ou [1, {outFeatures}]"

proc importOnnxBytes*(data: string): OnnxMlp =
  ## Importa o subconjunto MLP declarado no topo do módulo.
  doAssert data.len > 0, "ONNX: arquivo vazio"
  var graphBuf = ""
  var opsetVersion = 0
  for f in parseFields(data, "ModelProto"):
    case f.num
    of 8, 2:  # opset_import (8 oficial; 2 = export antigo do torchnim,
              # mas 2 também é producer_name: só é opset se o payload
              # começa com tag de campo 2 varint, não com texto)
      if f.num == 2 and (f.bytes.len == 0 or f.bytes[0] != '\x10'):
        continue
      var domain = ""
      var version = 0'i64
      for of2 in parseFields(f.bytes, "OperatorSetIdProto"):
        case of2.num
        of 1: domain = of2.bytes
        of 2: version = cast[int64](of2.varint)
        else: discard
      if domain == "" or domain == "ai.onnx":
        opsetVersion = int(version)
    of 7:  # graph
      doAssert graphBuf.len == 0, "ONNX: ModelProto com dois grafos"
      graphBuf = f.bytes
    else:
      discard  # ir_version/producer/metadata/functions: ignorados
  doAssert graphBuf.len > 0,
    "ONNX: ModelProto sem grafo (arquivo não é ONNX?)"

  var nodes: seq[RawNode]
  var graphName = "torchnim-mlp"
  var initializers = initTable[string, RawTensor]()
  var graphInputs: seq[RawValueInfo]
  var graphOutputs: seq[RawValueInfo]
  for f in parseFields(graphBuf, "GraphProto"):
    case f.num
    of 1:
      nodes.add parseNodeProto(f.bytes)
    of 2:
      graphName = f.bytes
    of 5:
      let t = parseTensorProto(f.bytes)
      doAssert t.name.len > 0, "ONNX: initializer sem nome"
      doAssert t.name notin initializers,
        &"ONNX: initializer duplicado '{t.name}'"
      initializers[t.name] = t
    of 11:
      graphInputs.add parseValueInfoProto(f.bytes)
    of 12:
      graphOutputs.add parseValueInfoProto(f.bytes)
    else:
      discard  # value_info/doc_string/etc
  doAssert graphOutputs.len == 1,
    &"ONNX: grafo com {graphOutputs.len} saídas, esperado 1 (MLP)"
  let outputName = graphOutputs[0].name

  # Constant vira initializer; produtor de cada nome p/ erro claro.
  var consumed = newSeq[bool](nodes.len)
  var producer = initTable[string, int]()
  for i, node in nodes:
    for outName in node.outputs:
      doAssert outName notin producer,
        &"ONNX: nome '{outName}' produzido por dois nós"
      producer[outName] = i
    if node.op == "Constant" and node.domain == "":
      doAssert node.hasConst and node.outputs.len == 1,
        &"ONNX: nó Constant '{node.name}' sem atributo tensor válido"
      var t = node.constTensor
      t.name = node.outputs[0]
      doAssert t.name notin initializers,
        &"ONNX: Constant '{t.name}' colide com initializer"
      initializers[t.name] = t
      consumed[i] = true

  var realInputs: seq[RawValueInfo]
  for vi in graphInputs:
    if vi.name notin initializers:
      realInputs.add vi
  doAssert realInputs.len == 1,
    &"ONNX: grafo com {realInputs.len} entradas reais, esperado 1 (MLP)"
  let inputInfo = realInputs[0]
  let inputName = inputInfo.name
  for vi in [inputInfo, graphOutputs[0]]:
    doAssert vi.elemType == 0 or vi.elemType == 1 or vi.elemType == 11,
      &"ONNX: '{vi.name}': elem_type {vi.elemType} não suportado " &
      "(só FLOAT/DOUBLE)"
    doAssert not vi.hasShape or vi.dims.len >= 2,
      &"ONNX: '{vi.name}': shape {vi.dims}, esperado " &
      "[..., features] (MLP sobre a última dim)"

  proc initializerOf(name, ctx: string): RawTensor =
    if name in initializers:
      return initializers[name]
    if name in producer:
      let p = nodes[producer[name]]
      doAssert false,
        &"ONNX: {ctx}: '{name}' não é initializer, é saída da op " &
        &"'{p.op}' (nó '{p.name}') — peso dinâmico não suportado"
    doAssert false,
      &"ONNX: {ctx}: '{name}' não é initializer nem saída de nó"

  # Residual final: Add(entrada, fim-da-pilha) -> saída. Reservado
  # antes da caminhada, senão a entrada pareceria branch.
  var residualIdx = -1
  var residualFrom = ""
  for i, node in nodes:
    if node.op == "Add" and node.inputs.len == 2 and
       node.outputs == @[outputName] and inputName in node.inputs:
      let other = if node.inputs[0] == inputName: node.inputs[1]
                  else: node.inputs[0]
      if other != inputName and other notin initializers:
        doAssert residualIdx < 0,
          "ONNX: dois Add residuais disputando a saída"
        residualIdx = i
        residualFrom = other

  proc nextNode(current: string): int =
    ## Índice do único nó não consumido que lê `current`; -1 se nenhum.
    result = -1
    for i, node in nodes:
      if consumed[i] or i == residualIdx:
        continue
      if current in node.inputs:
        doAssert result < 0,
          &"ONNX: '{current}' alimenta dois nós ('{nodes[result].op}' " &
          &"e '{node.op}') — branch não suportado em MLP"
        result = i

  var layers: seq[OnnxLayer]
  var current = inputName
  var guard = 0
  while current != outputName:
    inc guard
    doAssert guard <= nodes.len + 1, "ONNX: ciclo no grafo"
    if residualIdx >= 0 and current == residualFrom:
      consumed[residualIdx] = true
      current = outputName
      break
    let idx = nextNode(current)
    doAssert idx >= 0,
      &"ONNX: '{current}' não alimenta nó nenhum e não é a saída " &
      &"'{outputName}' (grafo desconectado)"
    let node = nodes[idx]
    doAssert node.domain == "" or node.domain == "ai.onnx",
      &"ONNX: op '{node.op}' do domínio '{node.domain}' (nó " &
      &"'{node.name}') não suportada"
    doAssert node.outputs.len == 1,
      &"ONNX: op '{node.op}' (nó '{node.name}') com " &
      &"{node.outputs.len} saídas, esperado 1"
    case node.op
    of "Identity":
      doAssert node.inputs.len == 1,
        &"ONNX: Identity '{node.name}' com {node.inputs.len} entradas"
      consumed[idx] = true
      current = node.outputs[0]
    of "MatMul", "Gemm":
      doAssert node.inputs.len >= 2,
        &"ONNX: {node.op} '{node.name}' com {node.inputs.len} entradas"
      doAssert node.inputs[0] == current,
        &"ONNX: {node.op} '{node.name}': ativação não é a 1ª entrada " &
        "(layout W @ x não suportado)"
      let wRaw = initializerOf(node.inputs[1],
                               &"{node.op} '{node.name}' (peso)")
      doAssert wRaw.dims.len == 2,
        &"ONNX: peso '{wRaw.name}' shape {wRaw.dims}, esperado 2D"
      var inF = wRaw.dims[0]
      var outF = wRaw.dims[1]
      var weightData = wRaw.data
      var biasData = newSeq[float32](outF)
      if node.op == "Gemm":
        doAssert opsetVersion == 0 or opsetVersion >= 7,
          &"ONNX: Gemm de opset {opsetVersion} (< 7) tem broadcast " &
          "de bias diferente; reexporte com opset >= 7"
        doAssert node.inputs.len <= 3,
          &"ONNX: Gemm '{node.name}' com {node.inputs.len} entradas"
        doAssert node.attrI.getOrDefault("transA", 0) == 0,
          &"ONNX: Gemm '{node.name}' com transA=1 não suportado"
        if node.attrI.getOrDefault("transB", 0) != 0:
          # W guardado [out, in] -> transpor p/ [in, out] do Linear.
          swap(inF, outF)
          var transposed = newSeq[float32](weightData.len)
          for r in 0 ..< outF:
            for c in 0 ..< inF:
              transposed[c * outF + r] = weightData[r * inF + c]
          weightData = transposed
          biasData = newSeq[float32](outF)
        let alpha = float32(node.attrF.getOrDefault("alpha", 1.0))
        if alpha != 1.0'f32:
          for i in 0 ..< weightData.len:
            weightData[i] *= alpha
        if node.inputs.len == 3:
          let cRaw = initializerOf(node.inputs[2],
                                   &"Gemm '{node.name}' (bias)")
          biasData = biasValues(cRaw, outF, &"Gemm '{node.name}'")
          let beta = float32(node.attrF.getOrDefault("beta", 1.0))
          if beta != 1.0'f32:
            for i in 0 ..< biasData.len:
              biasData[i] *= beta
      else:
        doAssert node.inputs.len == 2,
          &"ONNX: MatMul '{node.name}' com {node.inputs.len} entradas"
      consumed[idx] = true
      current = node.outputs[0]
      # Add de bias logo depois (opcional), dos dois lados.
      var nxt = nextNode(current)
      if nxt >= 0 and nodes[nxt].op == "Add" and
         (nodes[nxt].domain == "" or nodes[nxt].domain == "ai.onnx"):
        let addNode = nodes[nxt]
        doAssert addNode.inputs.len == 2 and addNode.outputs.len == 1,
          &"ONNX: Add '{addNode.name}' inválido p/ bias"
        let other = if addNode.inputs[0] == current: addNode.inputs[1]
                    else: addNode.inputs[0]
        let bRaw = initializerOf(other, &"Add '{addNode.name}' (bias)")
        let extra = biasValues(bRaw, outF, &"Add '{addNode.name}'")
        for i in 0 ..< outF:
          biasData[i] += extra[i]
        consumed[nxt] = true
        current = addNode.outputs[0]
      # Ativação logo depois (opcional).
      var activation = actNone
      nxt = nextNode(current)
      if nxt >= 0 and nodes[nxt].op in ["Relu", "Tanh", "Sigmoid"] and
         (nodes[nxt].domain == "" or nodes[nxt].domain == "ai.onnx"):
        let actNode = nodes[nxt]
        doAssert actNode.inputs.len == 1 and actNode.outputs.len == 1,
          &"ONNX: {actNode.op} '{actNode.name}' inválido"
        activation = case actNode.op
                     of "Relu": actRelu
                     of "Tanh": actTanh
                     else: actSigmoid
        consumed[nxt] = true
        current = actNode.outputs[0]
      layers.add OnnxLayer(
        linear: Linear[float32](
          weight: tensor(weightData, @[inF, outF], true),
          bias: tensor(biasData, @[outF], true)),
        activation: activation)
    of "Relu", "Tanh", "Sigmoid":
      doAssert false,
        &"ONNX: ativação '{node.op}' (nó '{node.name}') sem Linear " &
        "antes — fora do subconjunto MLP"
    else:
      doAssert false,
        &"ONNX: op '{node.op}' (nó '{node.name}') não suportada; " &
        "subconjunto MLP: MatMul/Gemm + Add + Relu/Tanh/Sigmoid"
  for i, node in nodes:
    doAssert consumed[i],
      &"ONNX: nó '{node.name}' (op '{node.op}') fora do caminho " &
      "entrada->saída — grafo não é uma pilha MLP simples"
  result = OnnxMlp(layers: layers, inputName: inputName,
                   outputName: outputName, graphName: graphName,
                   opsetVersion: opsetVersion,
                   residual: residualIdx >= 0)
  validateMlp(result)
  if inputInfo.hasShape and inputInfo.dims[^1] > 0:
    doAssert inputInfo.dims[^1] == layers[0].inFeatures,
      &"ONNX: entrada declara {inputInfo.dims[^1]} features, 1ª " &
      &"camada espera {layers[0].inFeatures}"
  if graphOutputs[0].hasShape and graphOutputs[0].dims[^1] > 0:
    doAssert graphOutputs[0].dims[^1] == layers[^1].outFeatures,
      &"ONNX: saída declara {graphOutputs[0].dims[^1]} features, " &
      &"última camada entrega {layers[^1].outFeatures}"

proc importOnnx*(path: string): OnnxMlp =
  importOnnxBytes(readFile(path))
