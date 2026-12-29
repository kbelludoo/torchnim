## torchnim/safetensors — interop com o formato safetensors
## (Hugging Face): ler e escrever pesos que o PyTorch/safetensors
## lê, e vice-versa. Fase 5.
##
## Formato: u64 little-endian com o tamanho do header JSON, header
## JSON {nome: {dtype, shape, data_offsets:[inicio,fim]},
## "__metadata__": {...}}, depois os dados crus little-endian na
## ordem lógica (row-major). Dtypes suportados aqui: F32 e F64
## (os dois tipos do Tensor). Arquivo com outro dtype falha com
## erro claro nomeando o tensor, em vez de ler lixo.
import std/[json, strformat, tables]
import ./tensor

proc dtypeName[T](): string =
  when T is float32: "F32"
  else: "F64"

proc saveSafetensors*[T](path: string,
                         entries: openArray[(string, Tensor[T])],
                         metadata: openArray[(string, string)] = []) =
  ## Escreve os tensores em safetensors. Tensor não contíguo é
  ## gravado na ordem lógica (como o PyTorch faz com .contiguous()).
  var header = newJObject()
  if metadata.len > 0:
    var meta = newJObject()
    for (k, v) in metadata:
      meta[k] = %v
    header["__metadata__"] = meta
  var offset = 0
  var blobs: seq[string]
  for (name, t) in entries:
    doAssert name != "__metadata__",
      "'__metadata__' é reservado no safetensors"
    doAssert name notin header, &"tensor duplicado: '{name}'"
    let flat = t.data
    let nbytes = flat.len * sizeof(T)
    var shapeJson = newJArray()
    for d in t.shape:
      shapeJson.add %d
    header[name] = %*{"dtype": dtypeName[T](), "shape": shapeJson,
                      "data_offsets": [offset, offset + nbytes]}
    var blob = newString(nbytes)
    if nbytes > 0:
      copyMem(addr blob[0], addr flat[0], nbytes)
    blobs.add blob
    offset += nbytes
  let headerStr = $header
  var buf = newString(8 + headerStr.len + offset)
  let hlen = headerStr.len
  for shift in 0 ..< 8:
    buf[shift] = char((hlen shr (8 * shift)) and 0xff)
  copyMem(addr buf[8], addr headerStr[0], hlen)
  var pos = 8 + hlen
  for blob in blobs:
    if blob.len > 0:
      copyMem(addr buf[pos], addr blob[0], blob.len)
      pos += blob.len
  writeFile(path, buf)

proc parseSafetensors[T](path: string):
    seq[(string, seq[int], seq[T])] =
  let buf = readFile(path)
  doAssert buf.len >= 8, &"{path} não é safetensors (curto demais)"
  var hlen = 0
  for shift in 0 ..< 8:
    hlen = hlen or (ord(buf[shift]) shl (8 * shift))
  doAssert hlen > 0 and 8 + hlen <= buf.len,
    &"{path} não é safetensors (header de {hlen} bytes não cabe)"
  var header: JsonNode
  try:
    header = parseJson(buf[8 ..< 8 + hlen])
  except JsonParsingError as e:
    doAssert false, &"{path}: header safetensors inválido ({e.msg})"
  doAssert header.kind == JObject, &"{path}: header não é objeto JSON"
  let dataStart = 8 + hlen
  for name, info in header.pairs:
    if name == "__metadata__":
      continue
    doAssert info.kind == JObject and "dtype" in info and
             "shape" in info and "data_offsets" in info,
      &"tensor '{name}': entrada incompleta no header"
    let dtype = info["dtype"].getStr()
    let esperado = dtypeName[T]()
    doAssert dtype == esperado,
      &"tensor '{name}': dtype {dtype}, esperado {esperado} " &
      "(converta antes ou carregue no tipo certo)"
    var shape: seq[int]
    doAssert info["shape"].kind == JArray,
      &"tensor '{name}': shape não é lista"
    for d in info["shape"].elems:
      shape.add d.getInt()
    let offsets = info["data_offsets"]
    doAssert offsets.kind == JArray and offsets.len == 2,
      &"tensor '{name}': data_offsets inválido"
    let (start, stop) = (offsets[0].getInt(), offsets[1].getInt())
    let n = numel(shape)
    doAssert start >= 0 and stop >= start and
             dataStart + stop <= buf.len,
      &"tensor '{name}': offsets [{start}, {stop}] fora do arquivo"
    doAssert stop - start == n * sizeof(T),
      &"tensor '{name}': {stop - start} bytes para shape {shape} " &
      &"({dtype}), esperado {n * sizeof(T)}"
    var flat = newSeq[T](n)
    if n > 0:
      copyMem(addr flat[0], addr buf[dataStart + start],
              n * sizeof(T))
    result.add (name, shape, flat)

proc loadSafetensors*[T](path: string,
                         entries: openArray[(string, Tensor[T])]) =
  ## Carrega nos tensores existentes (valida nome e shape), como
  ## `loadStateDict`.
  let parsed = parseSafetensors[T](path)
  doAssert parsed.len == entries.len,
    &"arquivo tem {parsed.len} tensores, modelo tem {entries.len}"
  for (name, t) in entries:
    var found = false
    for (pname, shape, flat) in parsed:
      if pname == name:
        doAssert shape == t.shape,
          &"shape de '{name}': arquivo {shape}, modelo {t.shape}"
        for i in 0 ..< flat.len:
          t.setFlat(i, flat[i])
        found = true
    doAssert found, &"'{name}' não está no arquivo safetensors"

proc loadSafetensorsFile*[T](path: string):
    seq[(string, Tensor[T])] =
  ## Lê o arquivo criando tensores novos (requiresGrad = true).
  for (name, shape, flat) in parseSafetensors[T](path):
    result.add (name, tensor(flat, shape, true))
