## Local opt-in observations from completed CPU matmul calls.
## No tensor values, no training or kernel selection changes.
import std/[monotimes, times, os, osproc, json, locks]
import ./mini_ia

var mini {.threadvar.}: MiniIaTorchnim
var initialized {.threadvar.}: bool
var logLock: Lock
initLock(logLock)

proc startMatmulObservation*(): MonoTime =
  getMonoTime()

proc recordMatmulObservation*(started: MonoTime, m, k, n, batches: int,
                              contiguous: bool, bytesPerElement: int,
                              actualPath: string) =
  let elapsed = (getMonoTime() - started).inNanoseconds
  try:
    let path = getEnv("TORCHNIM_MINI_IA_OBSERVATIONS", "mini_ia.observations.jsonl")
    if path.len == 0: return
    if not initialized:
      mini = miniIaComLog(getEnv("TORCHNIM_MINI_IA_WEIGHTS", "mini_ia.log"))
      initialized = true
    let cores = max(1, countProcessors())
    let shape = FormaMatmul(m: m, k: min(k, high(int) div max(1, bytesPerElement)),
      n: n, lote: batches, contiguo: contiguous,
      bytesElemento: bytesPerElement, nucleos: cores)
    let suggestion = mini.ajustar(shape)
    let line = $(%*{
      "schema": 1, "event": "cpu_matmul_completed",
      "m": m, "k": k, "n": n, "batch": batches,
      "contiguous": contiguous, "element_bytes": bytesPerElement,
      "logical_cpu_count": cores, "elapsed_ns": max(0'i64, elapsed),
      "actual_path": actualPath, "suggested_path": $suggestion.caminho,
      "suggested_threads": suggestion.threads,
      "suggestion_applied": false, "trained": false
    }) & "\n"
    withLock logLock:
      const MaxLogBytes = 16 * 1024 * 1024
      if fileExists(path) and getFileSize(path) > MaxLogBytes - line.len:
        return
      var f: File
      if open(f, path, fmAppend):
        try: f.write(line)
        finally: f.close()
  except CatchableError:
    discard
