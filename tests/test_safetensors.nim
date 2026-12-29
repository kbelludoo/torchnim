## Testes safetensors (fase 5): ida-e-volta float32/float64,
## metadata, tensor não contíguo, arquivo inválido e dtype errado.
import std/[os, unittest]
import ../src/torchnim

let dir = getTempDir() / "torchnim_safetensors_test"
createDir(dir)

suite "safetensors":
  test "ida-e-volta float32 com metadata":
    let w = tensor(@[1.5'f32, -2.25, 3.0, 4.75, 5.5, -6.0], @[2, 3], true)
    let b = tensor(@[0.1'f32, 0.2], @[2], true)
    let path = dir / "modelo.safetensors"
    saveSafetensors(path, [("peso", w), ("bias", b)],
                    [("origem", "torchnim-teste")])
    let loaded = loadSafetensorsFile[float32](path)
    check loaded.len == 2
    check loaded[0][0] == "peso"
    check loaded[0][1].shape == @[2, 3]
    check loaded[0][1].data == w.data
    check loaded[1][1].data == b.data
    # carregar nos tensores existentes
    let w2 = zeros[float32](@[2, 3], true)
    let b2 = zeros[float32](@[2], true)
    loadSafetensors(path, [("peso", w2), ("bias", b2)])
    check w2.data == w.data
    check b2.data == b.data

  test "ida-e-volta float64 e escalar":
    let w = tensor(@[1.5, -2.25, 3.125], @[3], true)
    let s = tensor(@[42.5], @[1], true)
    let path = dir / "f64.safetensors"
    saveSafetensors(path, [("w", w), ("s", s)])
    let loaded = loadSafetensorsFile[float64](path)
    check loaded[0][1].data == w.data
    check loaded[1][1].data == s.data

  test "tensor não contíguo grava na ordem lógica":
    let w = tensor(@[1.0'f32, 2, 3, 4, 5, 6], @[2, 3], true)
    let wt = w.t  # [3,2] view transposta
    let path = dir / "transposto.safetensors"
    saveSafetensors(path, [("wt", wt)])
    let loaded = loadSafetensorsFile[float32](path)
    check loaded[0][1].shape == @[3, 2]
    check loaded[0][1].data == wt.data

  test "dtype errado falha com erro claro":
    let w = tensor(@[1.0'f32, 2], @[2], true)
    let path = dir / "f32.safetensors"
    saveSafetensors(path, [("w", w)])
    expect AssertionDefect:
      discard loadSafetensorsFile[float64](path)

  test "arquivo inválido falha com erro claro":
    let path = dir / "lixo.safetensors"
    writeFile(path, "isto não é safetensors de verdade")
    expect AssertionDefect:
      discard loadSafetensorsFile[float32](path)
    writeFile(path, "")
    expect AssertionDefect:
      discard loadSafetensorsFile[float32](path)

  test "shape divergente no load falha":
    let w = tensor(@[1.0'f32, 2, 3, 4], @[2, 2], true)
    let path = dir / "shape.safetensors"
    saveSafetensors(path, [("w", w)])
    let errado = zeros[float32](@[4], true)
    expect AssertionDefect:
      loadSafetensors(path, [("w", errado)])
