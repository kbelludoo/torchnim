import std/[os, json, strutils, tempfiles]
import ../src/torchnim

proc main() =
  let tmp = createTempDir("torchnim-observation-", "")
  defer: removeDir(tmp)
  let path = tmp / "events.jsonl"
  let weights = tmp / "weights.log"
  putEnv("TORCHNIM_MINI_IA_OBSERVATIONS", path)
  putEnv("TORCHNIM_MINI_IA_WEIGHTS", weights)
  var checks = 0
  template check(cond: bool) =
    doAssert cond
    inc checks
  let a = tensor(@[1.0'f32, 2, 3, 4], @[2, 2], requiresGrad = true)
  let b = tensor(@[2.0'f32, 0, 0, 2], @[2, 2], requiresGrad = true)
  let c = matmul(a, b)
  check c.data == @[2.0'f32, 4, 6, 8]
  sum(c).backward()
  check a.grad == @[2.0'f32, 2, 2, 2]
  let batch = tensor(@[1.0'f64, 2, 3, 4], @[2, 1, 2])
  let w = tensor(@[1.0'f64, 2, 3, 4], @[2, 2])
  check matmul(batch, w).data == @[7.0'f64, 10, 15, 22]
  let at = a.transpose(0, 1)
  check matmul(at, b).data == @[2.0'f32, 6, 4, 8]

  when defined(torchnimMiniIa):
    check fileExists(path)
    let raw = readFile(path)
    let rows = raw.strip().splitLines()
    check rows.len == 3
    let first = parseJson(rows[0])
    check first["event"].getStr() == "cpu_matmul_completed"
    check first["m"].getInt() == 2 and first["k"].getInt() == 2 and first["n"].getInt() == 2
    check first["batch"].getInt() == 1 and first["element_bytes"].getInt() == 4
    check first["elapsed_ns"].getBiggestInt() >= 0
    check first["actual_path"].getStr() == "contiguous_2d"
    check not first["suggestion_applied"].getBool() and not first["trained"].getBool()
    let second = parseJson(rows[1])
    check second["batch"].getInt() == 2 and second["element_bytes"].getInt() == 8
    check second["actual_path"].getStr() == "contiguous_batch"
    check parseJson(rows[2])["actual_path"].getStr() == "strided"
    check not parseJson(rows[2])["contiguous"].getBool()
    check not fileExists(weights)
    putEnv("TORCHNIM_MINI_IA_OBSERVATIONS", tmp / "absent" / "log")
    check matmul(a, b).data == c.data
    putEnv("TORCHNIM_MINI_IA_OBSERVATIONS", "")
    check matmul(a, b).data == c.data
    check readFile(path) == raw
    putEnv("TORCHNIM_MINI_IA_OBSERVATIONS", path)
    writeFile(path, repeat('x', 16 * 1024 * 1024))
    discard matmul(a, b)
    check getFileSize(path) == 16 * 1024 * 1024
  else:
    check not fileExists(path)
    check not fileExists(weights)
  echo "OK ", checks, " matmul observer checks"

main()
