## torchnim/serialize — salvar/carregar pesos (state dict) em formato
## binário próprio, simples e versionado. Não é safetensors (fase 5);
## é o suficiente para checkpoint do próprio torchnim.
##
## Formato: magic "TNIM1", u32 nº de tensores; por tensor: u32 tamanho
## do nome + nome, u8 tamanho do dtype (4 ou 8), u32 ndim, shape em
## u32s, dados crus little-endian na ordem lógica.
import std/strformat
import ./tensor

const Magic = "TNIM1"

proc appendU32(buf: var string, v: int) =
  for shift in [0, 8, 16, 24]:
    buf.add char((v shr shift) and 0xff)

proc readU32(buf: string, pos: var int): int =
  doAssert pos + 4 <= buf.len, "arquivo de pesos truncado"
  for shift in [0, 8, 16, 24]:
    result = result or (ord(buf[pos]) shl shift)
    inc pos

proc saveStateDict*[T](path: string,
                       entries: openArray[(string, Tensor[T])]) =
  var buf = Magic
  buf.appendU32(entries.len)
  for (name, t) in entries:
    buf.appendU32(name.len)
    buf.add name
    buf.add char(sizeof(T))
    buf.appendU32(t.ndim)
    for d in t.shape:
      buf.appendU32(d)
    let flat = t.data
    let start = buf.len
    buf.setLen(start + flat.len * sizeof(T))
    if flat.len > 0:
      copyMem(addr buf[start], addr flat[0], flat.len * sizeof(T))
  writeFile(path, buf)

proc parseStateDict[T](path: string): seq[(string, seq[int], seq[T])] =
  let buf = readFile(path)
  doAssert buf.len >= Magic.len + 4 and buf[0 ..< Magic.len] == Magic,
    &"{path} não é um arquivo de pesos torchnim"
  var pos = Magic.len
  let count = readU32(buf, pos)
  for _ in 0 ..< count:
    let nameLen = readU32(buf, pos)
    doAssert pos + nameLen <= buf.len
    let name = buf[pos ..< pos + nameLen]
    pos += nameLen
    doAssert pos < buf.len
    let dtypeSize = ord(buf[pos]); inc pos
    doAssert dtypeSize == sizeof(T),
      &"dtype de '{name}' é {dtypeSize} bytes, esperado {sizeof(T)}"
    let ndim = readU32(buf, pos)
    var shape = newSeq[int](ndim)
    for i in 0 ..< ndim:
      shape[i] = readU32(buf, pos)
    let n = numel(shape)
    doAssert pos + n * sizeof(T) <= buf.len, "arquivo de pesos truncado"
    var flat = newSeq[T](n)
    if n > 0:
      copyMem(addr flat[0], addr buf[pos], n * sizeof(T))
    pos += n * sizeof(T)
    result.add (name, shape, flat)

proc loadStateDict*[T](path: string,
                       entries: openArray[(string, Tensor[T])]) =
  ## Carrega os pesos nos tensores existentes (valida nome e shape).
  let parsed = parseStateDict[T](path)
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
    doAssert found, &"'{name}' não está no arquivo de pesos"

proc loadStateDictFile*[T](path: string): seq[(string, Tensor[T])] =
  ## Lê o arquivo criando tensores novos (requiresGrad = true).
  for (name, shape, flat) in parseStateDict[T](path):
    result.add (name, tensor(flat, shape, true))
