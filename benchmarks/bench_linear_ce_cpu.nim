## Bench linear+CrossEntropy CPU: caminho atual (matmul com
## contiguous(w.t) + CE, como a cabeça do GPT) contra o fundido
## (linearCrossEntropyLoss), fwd+bwd, cpu-time + wall, API pública.
## Também mede o step do GPT brinquedo (loss fwd+bwd, sem AdamW):
## antes/depois recompilando o mesmo bench.
import std/[algorithm, os, random, strformat]
import ../src/torchnim
import ../src/torchnim/tensor as tnst
import ../src/torchnim/nn
import ../src/torchnim/transformer

type Timespec = object
  tv_sec: clong
  tv_nsec: clong
proc clock_gettime(clk: cint, ts: ptr Timespec): cint
  {.importc, header: "<time.h>".}
proc now(clk: cint): float64 =
  var ts: Timespec
  discard clock_gettime(clk, addr ts)
  float64(ts.tv_sec) + float64(ts.tv_nsec) * 1e-9

proc benchHead(n, c, v, reps: int) =
  var rng = initRand(42)
  let h = randn[float32](@[n, c], rng, 1.0, true)
  let w = randn[float32](@[v, c], rng, 0.1, true)
  var targets = newSeq[int](n)
  for i in 0 ..< n: targets[i] = (i * 7) mod v
  proc stepAtual(): float64 =
    tnst.zeroGrad([h, w])
    let l = crossEntropyLoss(matmul(h, contiguous(w.t)), targets)
    l.backward()
    float64(l.getFlat(0)) + float64(h.grad[5]) + float64(w.grad[3])
  var cs = 0.0
  for _ in 1 .. 2: cs = stepAtual()
  var cpuA, wallA: seq[float64]
  for _ in 1 .. reps:
    let c0 = now(2); let w0 = now(1)
    cs = stepAtual()
    cpuA.add (now(2) - c0) * 1e3
    wallA.add (now(1) - w0) * 1e3
  cpuA.sort(); wallA.sort()
  echo &"head_atual   N={n} C={c} V={v} reps={reps} " &
       &"wall_ms={wallA[reps div 2]:.3f} cpu_ms={cpuA[reps div 2]:.3f} " &
       &"checksum={cs:.6f}"
  when declared(linearCrossEntropyLoss):
    proc stepFundido(): float64 =
      tnst.zeroGrad([h, w])
      let l = linearCrossEntropyLoss(h, w, targets)
      l.backward()
      float64(l.getFlat(0)) + float64(h.grad[5]) + float64(w.grad[3])
    for _ in 1 .. 2: cs = stepFundido()
    var cpuF, wallF: seq[float64]
    for _ in 1 .. reps:
      let c0 = now(2); let w0 = now(1)
      cs = stepFundido()
      cpuF.add (now(2) - c0) * 1e3
      wallF.add (now(1) - w0) * 1e3
    cpuF.sort(); wallF.sort()
    echo &"head_fundido N={n} C={c} V={v} reps={reps} " &
         &"wall_ms={wallF[reps div 2]:.3f} cpu_ms={cpuF[reps div 2]:.3f} " &
         &"checksum={cs:.6f}"

proc benchGpt(reps: int) =
  # GPT brinquedo do examples/gpt.nim: B32 T128 C128 L4 H4, V~96
  var rng = initRand(42)
  var model = initGPT[float32](96, 128, nLayer = 4, nHead = 4,
                               nEmbd = 128, rng)
  var idx, targets: seq[seq[int]]
  for b in 0 ..< 32:
    var row, trow: seq[int]
    for t in 0 ..< 128:
      row.add (b * 131 + t * 7) mod 96
      trow.add (b * 131 + t * 7 + 1) mod 96
    idx.add row; targets.add trow
  proc step(): float64 =
    tnst.zeroGrad(model.parameters)
    let l = model.loss(idx, targets, rng)
    l.backward()
    float64(l.getFlat(0))
  var cs = 0.0
  for _ in 1 .. 2: cs = step()
  var cpuS, wallS: seq[float64]
  for _ in 1 .. reps:
    let c0 = now(2); let w0 = now(1)
    cs = step()
    cpuS.add (now(2) - c0) * 1e3
    wallS.add (now(1) - w0) * 1e3
  cpuS.sort(); wallS.sort()
  echo &"gpt_step B32 T128 C128 L4 H4 V96 reps={reps} " &
       &"wall_ms={wallS[reps div 2]:.3f} cpu_ms={cpuS[reps div 2]:.3f} " &
       &"loss={cs:.6f}"

benchHead(4096, 128, 96, 15)
benchHead(4096, 128, 1024, 15)
benchHead(4096, 256, 1024, 9)
if paramCount() == 0 or paramStr(1) != "head":
  benchGpt(9)
